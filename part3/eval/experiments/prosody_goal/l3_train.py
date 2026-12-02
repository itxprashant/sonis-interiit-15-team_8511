"""L3: a removable LoRA adapter and five pause tokens on the served OmniVoice checkpoint (README "L3 pause tokens").

    python -m eval.experiments.prosody_goal.l3_train --tts $R/models/omnivoice --data .../shards/data_config.json \
        --out $W/prosody_goal/l3/runs/pilot --steps 500

Two halves. The first (``PauseEmbedding`` ... ``load``) is the adapter itself and has no OmniVoice in it, so it is tested
on a tiny module (``test_l3.py``); ``l3_eval.py`` uses the same functions to put the adapter on and take it off.
The second (``train``) is the scaffold's loop (``t1_omnivoice_lora/src/train.py``) without its adversary: upstream's
loader, processor and loss; only LoRA and the five new rows receive gradients.

What "removable" rests on:
- the base text table is never resized, copied or given a gradient. The five new ids (base vocabulary size + 0..4) are
  read from a separate 5 x hidden parameter by ``PauseEmbedding``, which wraps the base table; taking the adapter off
  puts the very same table object back;
- LoRA is injected by peft into ``model.llm`` and taken out with ``unload()``; nothing here ever calls a merge;
- what is saved is the LoRA weights, the five rows and a manifest with the base checkpoint's digest. No base weight.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import json
import math
import os
import time
from pathlib import Path

import torch
from torch import nn

from eval.experiments.prosody_goal.l3_data import TOKENS, strip_tags, tags_in

LORA = {"r": 32, "alpha": 32, "dropout": 0.05,
            "targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]}     # every linear map of the Qwen3 blocks
INIT_FROM = {3: ",", 4: "."}                      # bnd_3 / bnd_4 start as the marks the base already pauses at; the rest at the table's mean
SERVED_VOCAB = 151676                             # rows of the served text table (Qwen3's vocabulary + upstream's 7 tokens)
ROWS_FILE, MANIFEST_FILE, LORA_DIR = "bnd_embeddings.safetensors", "l3_manifest.json", "adapter"


# ------------------------------------------------------------------------------------------------------------ hashes
def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def tensor_sha256(t: torch.Tensor) -> str:
    t = t.detach().to("cpu").contiguous()
    h = hashlib.sha256(f"{t.dtype}|{tuple(t.shape)}|".encode())
    h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes() if t.numel() else b"")
    return h.hexdigest()


def state_sha256(module: nn.Module) -> str:
    """One digest over every parameter and buffer: names, types, shapes and bytes."""
    h = hashlib.sha256()
    for name, t in sorted(module.state_dict().items()):
        h.update(name.encode() + b"\0" + tensor_sha256(t).encode())
    return h.hexdigest()


def checkpoint_table(weights_file) -> torch.Tensor:
    """The text table as the checkpoint file holds it (the one tensor whose name ends in ``embed_tokens.weight``),
    read without loading anything else."""
    from safetensors import safe_open
    with safe_open(str(weights_file), framework="pt") as f:
        names = [k for k in f if k.endswith("embed_tokens.weight")]
        if len(names) != 1:
            raise ValueError(f"expected one text table in {weights_file}, found {names}")
        return f.get_tensor(names[0])


def check_base_table(table: nn.Embedding, weights_file, rows: int) -> str:
    """Before anything is attached: the loaded text table has ``rows`` rows and is, bit for bit, the checkpoint's.
    -> its digest."""
    if not isinstance(table, nn.Embedding) or table.num_embeddings != rows:
        raise ValueError(f"the text table has {getattr(table, 'num_embeddings', None)} rows, the served checkpoint has {rows}")
    stored = checkpoint_table(weights_file)
    if stored.dtype != table.weight.dtype:
        raise ValueError(f"the text table was loaded as {table.weight.dtype}, the checkpoint stores {stored.dtype}")
    digest = tensor_sha256(table.weight)
    if digest != tensor_sha256(stored):
        raise ValueError("the loaded text table is not the checkpoint's")
    return digest


def existing_checkpoints(out) -> list:
    return sorted(p.name for p in Path(out).glob("checkpoint-*"))


# --------------------------------------------------------------------------------------------------------- tokenizer
def extend_tokenizer(tokenizer):
    """(a copy of the tokenizer with the five tokens, their ids). The ids are the base size + 0..4. ``lstrip`` makes the
    token swallow the space before it, so ``word <|bnd_k|> word`` gives the untagged ids with one id put in."""
    from tokenizers import AddedToken
    ext, base = copy.deepcopy(tokenizer), len(tokenizer)
    ext.add_tokens([AddedToken(t, lstrip=True, rstrip=False, normalized=False, special=True) for t in TOKENS], special_tokens=True)
    ids = [int(i) for i in ext.convert_tokens_to_ids(list(TOKENS))]
    if ids != list(range(base, base + len(TOKENS))) or len(ext) != base + len(TOKENS):
        raise ValueError(f"the pause tokens did not land on ids {base}..{base + len(TOKENS) - 1}: {ids}")
    return ext, ids


def check_tokenizer(base, ext, ids, texts) -> dict:
    """The properties everything else relies on, on tagged ``texts``: an untagged text has the base ids under the
    extended tokenizer; a tagged text is its untagged ids with exactly one id per tag, in order."""
    ids, checked = list(ids), 0
    for text in texts:
        plain = strip_tags(text)
        wrap = lambda s: f"<|text_start|>{s}<|text_end|>"
        want = base(wrap(plain)).input_ids
        if ext(wrap(plain)).input_ids != want:
            raise ValueError(f"the extended tokenizer changes an untagged text: {plain!r}")
        got = ext(wrap(text)).input_ids
        if [i for i in got if i not in ids] != want or [ids.index(i) for i in got if i in ids] != tags_in(text):
            raise ValueError(f"a tagged text is not its untagged ids plus one id per tag: {text!r}")
        if any(i in ids for i in base(wrap(text)).input_ids):
            raise ValueError("the base tokenizer already knows a pause token")
        checked += 1
    return {"texts": checked, "ids": ids}


# --------------------------------------------------------------------------------------------------------- embedding
class PauseEmbedding(nn.Module):
    """The base text table plus ``rows`` for the ids after its last one. The base table is a frozen submodule that is
    only read; an input with no new id goes through the base table alone, bit for bit."""

    def __init__(self, base: nn.Embedding, rows: torch.Tensor):
        super().__init__()
        if rows.dim() != 2 or rows.size(1) != base.embedding_dim:
            raise ValueError(f"rows of shape {tuple(rows.shape)} do not fit a table of width {base.embedding_dim}")
        self.base = base
        self.extra = nn.Parameter(rows.detach().clone())

    @property
    def n_base(self) -> int:
        return self.base.num_embeddings

    @property
    def weight(self):                             # code that asks the "embedding" for its table gets the base table
        return self.base.weight

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        new = ids >= self.n_base
        if not bool(new.any()):
            return self.base(ids)
        out = self.base(ids.masked_fill(new, 0))
        return torch.where(new.unsqueeze(-1), self.extra.to(out.dtype)[(ids - self.n_base).clamp(min=0)], out)


def swap_module(root: nn.Module, old: nn.Module, new: nn.Module) -> None:
    """Replace the one place ``old`` is registered under ``root`` (found by identity, so a peft wrapper is no obstacle)."""
    places = [(parent, name) for parent in root.modules() for name, child in parent.named_children() if child is old]
    if len(places) != 1:
        raise ValueError(f"expected the module in exactly one place, found {len(places)}")
    setattr(places[0][0], places[0][1], new)


def init_rows(table: torch.Tensor, tokenizer=None, how: str = "punct") -> torch.Tensor:
    """Start values of the five rows (float32): the mean of the base table, and for bnd_3 / bnd_4 the rows of ``,`` and
    ``.`` when ``how == "punct"`` and each is a single id."""
    table = table.detach().float()
    rows = table.mean(dim=0, keepdim=True).repeat(len(TOKENS), 1).cpu()
    if how == "punct" and tokenizer is not None:
        for k, mark in INIT_FROM.items():
            got = tokenizer(mark, add_special_tokens=False).input_ids
            if len(got) == 1:
                rows[k] = table[got[0]].cpu()
    return rows


# ------------------------------------------------------------------------------------------------------ on and off
@dataclasses.dataclass
class Handle:
    model: nn.Module                 # has ``.llm``; ``.text_tokenizer`` when it is the inference object
    base_embedding: nn.Embedding
    embedding: PauseEmbedding
    base_tokenizer: object
    tokenizer: object
    ids: list
    lora: bool
    base_table_sha256: str

    @property
    def rows(self) -> torch.Tensor:
        return self.embedding.extra


def attach(model, tokenizer, rows=None, lora=None, lora_dir=None, trainable=False, init="punct") -> Handle:
    """Put the adapter on ``model`` (in place). ``lora``: a dict like ``LORA`` for a fresh adapter; ``lora_dir``: a saved
    one; neither: the rows only. The base weights are frozen and stay untouched."""
    table = model.llm.get_input_embeddings()
    if not isinstance(table, nn.Embedding):
        raise ValueError("the text table is not a plain embedding (is an adapter already attached?)")  # noqa: TRY004 - kept ValueError
    if table.num_embeddings != len(tokenizer):
        raise ValueError(f"the text table has {table.num_embeddings} rows, the tokenizer {len(tokenizer)}")
    digest = tensor_sha256(table.weight)
    ext, ids = extend_tokenizer(tokenizer)
    rows = init_rows(table.weight, tokenizer, init) if rows is None else rows
    table.weight.requires_grad_(False)
    if lora is not None or lora_dir is not None:
        import peft
        if lora_dir is not None:
            model.llm = peft.PeftModel.from_pretrained(model.llm, str(lora_dir), is_trainable=trainable)
        else:
            model.llm = peft.get_peft_model(model.llm, peft.LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
                                                                         target_modules=list(lora["targets"]), bias="none"))
    wrapper = PauseEmbedding(table, rows.to(device=table.weight.device, dtype=torch.float32 if trainable else table.weight.dtype))
    wrapper.extra.requires_grad_(bool(trainable))
    swap_module(model.llm, table, wrapper)
    if model.llm.get_input_embeddings() is not wrapper:
        raise ValueError("the model does not read its text embeddings through get_input_embeddings()")
    if getattr(model, "text_tokenizer", None) is not None:
        model.text_tokenizer = ext
    return Handle(model, table, wrapper, tokenizer, ext, ids, lora is not None or lora_dir is not None, digest)


def detach(handle: Handle) -> None:
    """Take the adapter off: the same base table object back in its place, LoRA layers removed (never merged), the
    base tokenizer back. Raises when the table is not what it was at ``attach``."""
    model = handle.model
    swap_module(model.llm, handle.embedding, handle.base_embedding)
    if handle.lora:
        model.llm = model.llm.unload()
    if getattr(model, "text_tokenizer", None) is not None:
        model.text_tokenizer = handle.base_tokenizer
    left = [n for n, _ in model.named_parameters() if "lora_" in n]
    if left or model.llm.get_input_embeddings() is not handle.base_embedding:
        raise RuntimeError(f"the adapter is still in the model: {left[:3]}")
    if tensor_sha256(handle.base_embedding.weight) != handle.base_table_sha256:
        raise RuntimeError("the base text table changed while the adapter was attached")


def save(out, handle: Handle, base: dict, extra: dict | None = None) -> dict:
    """Write the adapter: ``adapter/`` (LoRA only), the five rows, and a manifest. ``base``: what identifies the
    checkpoint it was trained on (path, sha256 of its weights file)."""
    from safetensors.torch import save_file
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if handle.lora:
        handle.model.llm.save_pretrained(str(out / LORA_DIR), save_embedding_layers=False)
    save_file({"bnd_embeddings": handle.rows.detach().float().cpu().contiguous()}, str(out / ROWS_FILE))
    files = {str(p.relative_to(out)): file_sha256(p) for p in sorted(out.rglob("*")) if p.is_file() and p.name != MANIFEST_FILE and p.suffix != ".pt"}
    manifest = dict(tokens=list(TOKENS), token_ids=handle.ids, base_vocab=handle.embedding.n_base, hidden=handle.embedding.base.embedding_dim,
                    base=dict(base, text_table_sha256=handle.base_table_sha256, text_table_dtype=str(handle.base_embedding.weight.dtype)),
                    lora=handle.lora, merged=False, files=files, **(extra or {}))
    (out / MANIFEST_FILE).write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    return manifest


def load(model, tokenizer, folder, base_sha256: str | None = None, trainable: bool = False) -> tuple[Handle, dict]:
    """Attach a saved adapter. Refuses a checkpoint other than the one it was trained on (``base_sha256`` = the digest
    of the weights file now being served), files that changed since ``save``, or a tokenizer of another size."""
    from safetensors.torch import load_file
    folder = Path(folder)
    manifest = json.loads((folder / MANIFEST_FILE).read_text(encoding="utf-8"))
    if base_sha256 is not None and manifest["base"].get("sha256") != base_sha256:
        raise ValueError("this adapter was trained on another base checkpoint")
    for name, digest in manifest["files"].items():
        if file_sha256(folder / name) != digest:
            raise ValueError(f"{name} changed since the adapter was saved")
    if manifest["base_vocab"] != len(tokenizer) or manifest["tokens"] != list(TOKENS):
        raise ValueError("the adapter's tokens do not fit this tokenizer")
    rows = load_file(str(folder / ROWS_FILE))["bnd_embeddings"]
    handle = attach(model, tokenizer, rows=rows, lora_dir=folder / LORA_DIR if manifest["lora"] else None, trainable=trainable)
    if handle.ids != manifest["token_ids"]:
        raise ValueError("the pause tokens have other ids than at training")
    same_type = str(handle.base_embedding.weight.dtype) == manifest["base"]["text_table_dtype"]
    if same_type and handle.base_table_sha256 != manifest["base"]["text_table_sha256"]:
        raise ValueError("the base text table differs from the one the adapter was trained on")
    return handle, manifest


def trainable_parameters(handle: Handle) -> tuple[list, list]:
    """(LoRA parameters, [the five rows]); nothing else in the model may ask for a gradient."""
    lora = [p for n, p in handle.model.named_parameters() if p.requires_grad and "lora_" in n]
    other = [n for n, p in handle.model.named_parameters() if p.requires_grad and "lora_" not in n and p is not handle.rows]
    if other:
        raise RuntimeError(f"parameters outside the adapter are trainable: {other[:5]}")
    return lora, [handle.rows]


# ------------------------------------------------------------------------------------------------------------ train
SETTINGS = {"learning_rate": 5e-5, "weight_decay": 0.01, "warmup_steps": 200, "max_grad_norm": 1.0, "batch_tokens": 8192, "num_workers": 3,
                "attn_implementation": "flex_attention", "drop_cond_ratio": 0.1, "prompt_ratio_range": [0.0, 0.3], "mask_ratio_range": [0.0, 1.0],
                "language_ratio": 0.8, "use_pinyin_ratio": 0.0,
                "instruct_ratio": 0.0}        # no sample has an instruction; at upstream's 1.0 half of them would lose their prompt


def train(a):
    import random

    from omnivoice.training import builder
    from omnivoice.training.config import TrainingConfig
    from transformers import get_cosine_schedule_with_warmup
    if not os.environ.get("JOB_ID"):
        raise SystemExit("runs only inside a batch job")
    out = Path(a.out)
    if existing_checkpoints(out) and not a.resume:
        raise SystemExit(f"{out} already holds {existing_checkpoints(out)}: use a new run folder, or --resume one of them")
    if a.resume and Path(a.resume).resolve().parent != out.resolve():
        raise SystemExit("--resume must be a checkpoint of this run folder")
    out.mkdir(parents=True, exist_ok=True)
    settings = dict(SETTINGS, steps=a.steps, emb_lr_mult=a.emb_lr_mult, init=a.init, seed=4, lora=LORA, data_config=str(a.data), warmup_steps=min(SETTINGS["warmup_steps"], a.steps // 5))
    cfg = TrainingConfig(output_dir=str(out), data_config=str(a.data), init_from_checkpoint=str(a.tts), steps=a.steps, seed=4,
                         **{k: (tuple(v) if isinstance(v, list) else v) for k, v in SETTINGS.items() if k in TrainingConfig.__annotations__})
    torch.manual_seed(4)
    random.seed(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    model, tokenizer = builder.build_model_and_tokenizer(cfg)                 # float32, the checkpoint's own tokenizer: no resize
    if len(tokenizer) != model.llm.get_input_embeddings().num_embeddings:
        raise SystemExit("the loader resized the text table; this script expects the checkpoint's own vocabulary")
    base = {"path": str(a.tts), "sha256": file_sha256(Path(a.tts) / "model.safetensors")}
    if base["sha256"] != a.base_sha256:
        raise SystemExit(f"the checkpoint is not the served one: {base['sha256']} (expected {a.base_sha256})")
    base["text_table_checked"] = check_base_table(model.llm.get_input_embeddings(), Path(a.tts) / "model.safetensors", a.vocab)
    model.requires_grad_(False)
    start, state = 0, None
    if a.resume:
        handle, _saved = load(model, tokenizer, a.resume, base["sha256"], trainable=True)
        state = torch.load(Path(a.resume) / "trainer_state.pt")
        start = state["step"]
    else:
        handle = attach(model, tokenizer, lora=LORA, trainable=True, init=a.init)
    labels = [json.loads(l)["text"] for l in open(next(iter(sorted(Path(a.data).parent.glob("labels_*.jsonl")))), encoding="utf-8")][:200]  # noqa: SIM115 - handle lifetime kept as written
    print(json.dumps({"tokenizer": check_tokenizer(tokenizer, handle.tokenizer, handle.ids, labels), "tagged": sum(bool(tags_in(t)) for t in labels)}), flush=True)
    loader, _ = builder.build_dataloaders(cfg, handle.tokenizer)              # upstream's processor, with the extended tokenizer
    model.to("cuda").train()
    lora, rows = trainable_parameters(handle)
    print(json.dumps({"trainable_lora": sum(p.numel() for p in lora), "trainable_rows": sum(p.numel() for p in rows), "base": base, "start": start}), flush=True)
    optimizer = torch.optim.AdamW([{"params": lora, "lr": cfg.learning_rate, "weight_decay": cfg.weight_decay},
                                   {"params": rows, "lr": cfg.learning_rate * a.emb_lr_mult, "weight_decay": 0.0}])
    scheduler = get_cosine_schedule_with_warmup(optimizer, settings["warmup_steps"], a.steps)
    if state:
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])

    def checkpoint(step):
        if tensor_sha256(handle.base_embedding.weight) != handle.base_table_sha256:
            raise RuntimeError("the base text table moved during training")
        folder = out / f"checkpoint-{step}"
        save(folder, handle, base, {"step": step, "settings": settings, "job_id": os.environ.get("JOB_ID"), "git_sha": a.git_sha})
        torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "step": step}, folder / "trainer_state.pt")
        print(f"saved {folder}", flush=True)

    log = open(out / "train_log.jsonl", "a", encoding="utf-8")  # noqa: SIM115 - handle lifetime kept as written
    acc, epoch, step, t0 = {"loss": 0.0, "n": 0, "tagged": 0}, 0, start, time.time()
    stream = {"it": iter(loader)}

    def next_batch():
        nonlocal epoch
        try:
            return next(stream["it"])
        except StopIteration:
            epoch += 1
            loader.dataset.set_epoch(epoch)
            stream["it"] = iter(loader)
            return next(stream["it"])

    # A resumed run continues the data stream: the batches the earlier chunks consumed are drawn again and dropped
    # (same seeds, same shard order per epoch). Exact as far as the loader is: the interleaving of its worker processes
    # and the masks drawn inside the batches are not replayed, so the order is the same up to that.
    for _ in range(start):
        next_batch()
    if start:
        print(json.dumps({"resumed_at": start, "batches_skipped": start, "epoch": epoch, "skip_seconds": round(time.time() - t0, 1)}), flush=True)
    t_log, ids = time.time(), torch.tensor(handle.ids, device="cuda")
    while step < a.steps:
        batch = next_batch()
        batch = {k: v.to("cuda", non_blocking=True) for k, v in batch.items()}
        if a.check_init and step == 0:                      # LoRA starts as a no-op: the same batch with and without it
            with torch.no_grad():
                on = model(**batch).logits.float()
                with model.llm.disable_adapter():
                    off = model(**batch).logits.float()
            diff = float((on - off).abs().max())
            print(json.dumps({"check_init_max_abs": diff}), flush=True)
            if diff > 1e-4:
                raise SystemExit("LoRA is not a no-op at its start")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(**batch).loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(lora + rows, cfg.max_grad_norm))
        optimizer.step()
        scheduler.step()
        step += 1
        acc["loss"] += float(loss)
        acc["n"] += 1
        acc["tagged"] += int(torch.isin(batch["input_ids"][:, 0, :], ids).sum())
        if step % a.log_every == 0 or step == start + 1:
            row = {"step": step, "epoch": epoch, "loss": acc["loss"] / acc["n"], "pause_tokens_per_step": acc["tagged"] / acc["n"], "grad_norm": norm,
                       "lr": scheduler.get_last_lr()[0], "steps_per_s": acc["n"] / (time.time() - t_log), "rows_norm": [round(float(x), 4) for x in handle.rows.norm(dim=1)],
                       "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9, "elapsed_h": (time.time() - t0) / 3600}
            print(json.dumps(row), flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()
            if not math.isfinite(row["loss"]):
                raise RuntimeError(f"the loss diverged at step {step}")
            acc, t_log = {"loss": 0.0, "n": 0, "tagged": 0}, time.time()
        late = a.max_minutes and time.time() - t0 > a.max_minutes * 60
        if step % a.save_every == 0 or step == a.steps or late:
            checkpoint(step)
        if late and step < a.steps:
            print(f"time budget reached at step {step}: resume with --resume {out}/checkpoint-{step}", flush=True)
            break
    log.close()
    with open(out / "run_info.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"resumed_from": str(a.resume) if a.resume else None, "end_step": step, "wall_h": (time.time() - t0) / 3600,
                                "gpu": torch.cuda.get_device_name(0), "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
                                "job_id": os.environ.get("JOB_ID")}) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tts", type=Path, required=True, help="the served OmniVoice checkpoint folder")
    p.add_argument("--data", type=Path, required=True, help="data_config.json written by l3_data pack")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=5000, help="500 = the pilot")
    p.add_argument("--emb-lr-mult", type=float, default=10.0, help="learning rate of the five rows over LoRA's 5e-5")
    p.add_argument("--init", default="punct", choices=("punct", "mean"))
    p.add_argument("--base-sha256", required=True, help="sha256 of the served model.safetensors; any other file is refused")
    p.add_argument("--vocab", type=int, default=SERVED_VOCAB, help="rows of the served text table")
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--max-minutes", type=float, default=0.0)
    p.add_argument("--check-init", action="store_true")
    p.add_argument("--git-sha", default=None)
    train(p.parse_args())


if __name__ == "__main__":
    main()
