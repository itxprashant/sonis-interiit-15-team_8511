"""Per-language deep soft prompts for OmniVoice 0.2.1 (training and inference).

Each language owns K virtual tokens, inserted right after <|lang_end|> in the style block:
    <|denoise|><|lang_start|>hi<|lang_end|> [K x <|vision_pad|>] <|instruct_start|>None<|instruct_end|> <text> <audio>
The placeholder's token id says which language it belongs to (hi <|vision_pad|>, ta <|image_pad|>,
en <|video_pad|>, bho reserved <|box_start|>), so packed batches need no extra tensors and the packed attention
mask (one block per sample) covers the prompt like any other token. OmniVoice's tokenizer has these tokens and
OmniVoice never uses them.

Learned parameters P[lang, layer, k, hidden]:
  layer 0      replaces the input embedding of virtual token k
  layer l >= 1 is added to the hidden state of virtual token k at the input of decoder layer l (deep prompt;
               initialised at 0, so at step 0 the prompt is K plain embedding vectors)
The prompt is inserted only when a language tag is present (conditional and LCG-contrast passes). CFG's
unconditional pass has no style block, so it never sees a prompt and guidance amplifies it.

Usage
  prompts = LanguagePrompts.create(model, langs=["hi","ta","en","bho"], n_tokens=32)   # or .load(dir, model)
  install(model, prompts)                    # hooks; the inference input builder inserts the placeholders
  make_processor_class(OmniVoiceSampleProcessor)   # training: same insertion on upstream's samples
"""
import json
import types
from importlib.metadata import version
from pathlib import Path

import torch
from torch import nn

from include.config import OMNIVOICE_VERSION
LANG_TOKEN = {"hi": "<|vision_pad|>", "ta": "<|image_pad|>", "en": "<|video_pad|>", "bho": "<|box_start|>"}
LANG_END = "<|lang_end|>"
LANG_START = "<|lang_start|>"


class LanguagePrompts(nn.Module):
    def __init__(self, langs, n_tokens, n_layers, hidden, token_ids):
        super().__init__()
        self.langs, self.n_tokens, self.n_layers, self.hidden = list(langs), n_tokens, n_layers, hidden
        self.register_buffer("token_ids", torch.tensor(token_ids, dtype=torch.long), persistent=False)
        self.P = nn.Parameter(torch.zeros(len(langs), n_layers, n_tokens, hidden))
        self.enabled = True

    @classmethod
    def create(cls, model, langs, n_tokens, seed=0):
        tok = model.text_tokenizer
        ids = [tok.convert_tokens_to_ids(LANG_TOKEN[lang]) for lang in langs]
        cfg = model.config.llm_config
        p = cls(langs, n_tokens, cfg.num_hidden_layers, cfg.hidden_size, ids)
        emb = model.get_input_embeddings().weight.detach().float().cpu()
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for i, lang in enumerate(langs):
                # layer 0 starts at the embedding of the language code's own tokens (+ small noise), so the
                # virtual tokens begin as "more of the language tag"
                code = tok(lang, add_special_tokens=False).input_ids
                base = emb[code].mean(0)
                noise = torch.randn(n_tokens, cfg.hidden_size, generator=g) * emb.std() * 0.1
                p.P[i, 0] = base + noise
        return p

    def lang_index(self, token_id):
        return int((self.token_ids == token_id).nonzero()[0, 0])

    def placeholder_ids(self, lang):
        return [int(self.token_ids[self.langs.index(lang)])] * self.n_tokens

    def save(self, d):
        d = Path(d)
        d.mkdir(parents=True, exist_ok=True)
        torch.save({"P": self.P.detach().cpu()}, d / "prompts.pt")
        (d / "prompts.json").write_text(json.dumps({"langs": self.langs, "n_tokens": self.n_tokens,
                                                    "tokens": {lang: LANG_TOKEN[lang] for lang in self.langs}}))

    @classmethod
    def load(cls, d, model):
        meta = json.loads((Path(d) / "prompts.json").read_text())
        p = cls.create(model, meta["langs"], meta["n_tokens"])
        p.P.data.copy_(torch.load(Path(d) / "prompts.pt", map_location="cpu")["P"])
        return p

    # ---- positions -------------------------------------------------------------------------------------
    def locate(self, input_ids, audio_mask):
        """[(lang_idx, mask [B, L], k [B, L])] for every language present; k = index within its K-token run."""
        ids = input_ids[:, 0, :]
        out = []
        for i in range(len(self.langs)):
            m = (ids == self.token_ids[i]) & ~audio_mask
            if m.any():
                k = (m.long().cumsum(-1) - 1) % self.n_tokens
                out.append((i, m, k))
        return out


def _insert_after_lang_end(input_ids, audio_mask, labels, lang_end_id, ins_ids):
    """Insert ins_ids (list) after the first <|lang_end|> of a single sample ([C, L] tensors)."""
    pos = (input_ids[0] == lang_end_id).nonzero()
    if len(pos) == 0:
        return input_ids, audio_mask, labels
    p = int(pos[0, 0]) + 1
    C = input_ids.shape[0]
    ins = torch.tensor(ins_ids, dtype=input_ids.dtype, device=input_ids.device).repeat(C, 1)
    input_ids = torch.cat([input_ids[:, :p], ins, input_ids[:, p:]], dim=1)
    audio_mask = torch.cat([audio_mask[:p], torch.zeros(len(ins_ids), dtype=audio_mask.dtype,
                                                        device=audio_mask.device), audio_mask[p:]])
    if labels is not None:
        labels = torch.cat([labels[:, :p], torch.full_like(ins, -100), labels[:, p:]], dim=1)
    return input_ids, audio_mask, labels


def _lang_between(input_ids, tok):
    """The language string between <|lang_start|> and <|lang_end|> of a [C, L] sample, or None."""
    row = input_ids[0].tolist()
    s, e = tok.convert_tokens_to_ids(LANG_START), tok.convert_tokens_to_ids(LANG_END)
    if s not in row or e not in row:
        return None
    return tok.decode(row[row.index(s) + 1: row.index(e)]).strip()


def make_processor_class(base_cls):
    """Subclass of upstream's sample processor that inserts the language prompt after the style's language tag."""

    class PromptProcessor(base_cls):
        # plain python data only ({lang: [token id] * K}): data-loader workers are forked and must never touch
        # the (CUDA) prompt module
        placeholders = None

        def __call__(self, sample):
            out = super().__call__(sample)
            ph = type(self).placeholders
            if not ph:
                return out
            lang = _lang_between(out["input_ids"], self.text_tokenizer)
            if lang not in ph:
                return out
            e = self.text_tokenizer.convert_tokens_to_ids(LANG_END)
            ids, am, lab = _insert_after_lang_end(out["input_ids"], out["audio_mask"], out["labels"], e, ph[lang])
            out.update(input_ids=ids, audio_mask=am, labels=lab, length=ids.shape[1])
            return out

    return PromptProcessor


def install(model, prompts):
    """Hooks for training and inference. prompts.enabled = False turns them off (base behaviour)."""
    if version("omnivoice") != OMNIVOICE_VERSION:
        raise RuntimeError(f"prompts.py targets omnivoice {OMNIVOICE_VERSION}; found {version('omnivoice')}")
    object.__setattr__(model, "lang_prompts", prompts)   # not a submodule: moved explicitly, never saved with it
    prompts.to(next(model.parameters()).device)
    ctx = {}
    orig_embed = model._prepare_embed_inputs.__func__ if hasattr(model._prepare_embed_inputs, "__func__") \
        else type(model)._prepare_embed_inputs

    def _prepare_embed_inputs(self, input_ids, audio_mask):
        emb = orig_embed(self, input_ids, audio_mask)
        ctx.clear()
        if not prompts.enabled:
            return emb
        found = prompts.locate(input_ids, audio_mask)
        if found:
            emb = emb.clone()
            for i, m, k in found:
                emb[m] = prompts.P[i, 0][k[m]].to(emb.dtype)
            ctx["found"] = found
        return emb

    model._prepare_embed_inputs = types.MethodType(_prepare_embed_inputs, model)

    layers = [m for _, m in model.llm.named_modules() if type(m).__name__.endswith("DecoderLayer")]
    assert len(layers) == prompts.n_layers, (len(layers), prompts.n_layers)

    def make_hook(li):
        def hook(module, args, kwargs):
            found = ctx.get("found")
            if not found or li == 0:
                return None
            if args:
                h = args[0]
            else:
                h = kwargs["hidden_states"]
            h = h.clone()
            for i, m, k in found:
                h[m] = h[m] + prompts.P[i, li][k[m]].to(h.dtype)
            if args:
                return (h,) + tuple(args[1:]), kwargs
            kwargs["hidden_states"] = h
            return args, kwargs
        return hook

    model._lang_prompt_hooks = [layer.register_forward_pre_hook(make_hook(li), with_kwargs=True)
                                for li, layer in enumerate(layers)]

    orig_prep = type(model)._prepare_inference_inputs
    e = model.text_tokenizer.convert_tokens_to_ids(LANG_END)

    def _prepare_inference_inputs(self, text, num_target_tokens, ref_text=None, ref_audio_tokens=None, lang=None,
                                  instruct=None, denoise=True):
        out = orig_prep(self, text, num_target_tokens, ref_text, ref_audio_tokens, lang, instruct, denoise)
        if not prompts.enabled or lang not in prompts.langs:
            return out
        ids, am, _ = _insert_after_lang_end(out["input_ids"][0], out["audio_mask"][0], None, e,
                                            prompts.placeholder_ids(lang))
        return {"input_ids": ids.unsqueeze(0), "audio_mask": am.unsqueeze(0)}

    model._prepare_inference_inputs = types.MethodType(_prepare_inference_inputs, model)
    return model
