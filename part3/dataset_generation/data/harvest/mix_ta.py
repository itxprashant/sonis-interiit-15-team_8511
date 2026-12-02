"""Tamil → mixed Tamil-script + Latin English via NLLB island mix.

Open weights: facebook/nllb-200-distilled-600M. Greedy decode. Island
choice is seed 4 through rng_for. Does not use the process-global random.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from dataset_generation.data.harvest.const import (
    LICENCE,
    MIX_DONORS,
    MIX_MODEL,
    MIX_N,
    MIX_SRC_LANG,
    MIX_TGT_LANG,
    PARSED,
)
from dataset_generation.data.harvest.text import (
    collapse_ws,
    nfc,
    script_of,
    unicode_ok,
    word_count_ok,
)
from shared.rng import rng_for, seeded_take

_EN_STOP = frozenset(
    ["the", "a", "an", "is", "are", "was", "were", "be", "been", "being", "and", "or", "but", "if", "then", "so", "to", "of", "in", "on", "for", "with", "at", "by", "from", "as", "into", "over", "after", "before", "between", "this", "that", "these", "those", "it", "its", "i", "you", "he", "she", "we", "they", "my", "your", "our", "their", "not", "no", "yes"]
)
_WORD = re.compile(r"[A-Za-z]+")
_LATIN = re.compile(r"[A-Za-z]")
_TAMIL = re.compile(r"[\u0B80-\u0BFF]")


def _content(tok: str) -> bool:
    w = tok.strip(".,!?;:\"'()[]").lower()
    return bool(_WORD.fullmatch(w or "")) and w not in _EN_STOP and len(w) >= 3


def plan_island(en: str, rng) -> tuple[int, int] | None:
    """Half-open token span in the English sentence. 1–3 content words."""
    toks = en.split()
    idx = [i for i, w in enumerate(toks) if _content(w)]
    if not idx:
        return None
    start = rng.choice(idx)
    span = rng.choice((1, 1, 2, 2, 3))
    end = min(start + span, len(toks))
    while end > start + 1 and not _content(toks[end - 1]):
        end -= 1
    if not _content(toks[start]):
        return None
    return start, end


def stitch(left_ta: str, island: str, right_ta: str) -> str:
    return collapse_ws(" ".join(p for p in (left_ta, island, right_ta) if collapse_ws(p)))


def mixed_ok(text: str) -> bool:
    t = collapse_ws(nfc(text or ""))
    if not t or not word_count_ok(t) or not unicode_ok(t):
        return False
    if script_of(t) != "mixed-tamil-latin":
        return False
    return not (not _TAMIL.search(t) or not _LATIN.search(t))


def _load_jsonl(path: Path) -> list[dict]:
    if not path.is_file() or path.stat().st_size == 0:
        return []
    rows: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def donors(*, n: int = MIX_N) -> list[dict]:
    rows: list[dict] = []
    for src in MIX_DONORS:
        for r in _load_jsonl(PARSED / f"{src}.jsonl"):
            if r.get("script") != "tamil" or r.get("slice") != "ta":
                continue
            rows.append(r)
    digit = [r for r in rows if any(ch.isdigit() for ch in r.get("text") or "")]
    rest = [r for r in rows if r["id"] not in {x["id"] for x in digit}]
    take = seeded_take(digit, n, rng_for("ta_mix", "donors", "digit"))
    if len(take) < n:
        take.extend(seeded_take(rest, n - len(take), rng_for("ta_mix", "donors", "fill")))
    return sorted(take[:n], key=lambda r: r["id"])


def mix_pairs(
    rows: list[dict],
    en_sents: list[str],
    left_ta: list[str],
    right_ta: list[str],
    islands: list[str],
) -> list[dict]:
    from dataset_generation.data.harvest.coarse import coarse_tag
    from dataset_generation.data.harvest.text import langs_for, text_hash

    out: list[dict] = []
    for row, en, left, right, island in zip(rows, en_sents, left_ta, right_ta, islands):
        if not island.strip() or not en.strip():
            continue
        text = stitch(left, island, right)
        if not mixed_ok(text):
            continue
        tagged = coarse_tag(text, matrix_hint="ta", slice_hint="ta-en")
        rec = {
            "id": f"ta_mix/{row['id']}",
            "text": text,
            "source": "ta_mix",
            "licence": LICENCE["ta_mix"],
            "matrix_lang": "ta",
            "sub": "nllb-island",
            "has_inject": False,
            "parent_id": row["id"],
            "en": collapse_ws(en),
            "island": island,
        }
        rec.update(tagged)
        rec["slice"] = "ta-en"
        rec["langs"] = list(langs_for("ta-en"))
        rec["text_sha256"] = text_hash(text)
        out.append(rec)
    return out


class Nllb:
    """Greedy NLLB. local_dir wins so a packed snapshot works offline."""

    def __init__(
        self,
        model_id: str = MIX_MODEL,
        *,
        local_dir: Path | None = None,
        batch_size: int = 8,
    ) -> None:
        try:
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        except ImportError as exc:
            raise SystemExit(
                "Tamil mix needs transformers + torch. "
                "pip install transformers sentencepiece and a CPU/GPU torch wheel."
            ) from exc
        src = str(local_dir) if local_dir and Path(local_dir).is_dir() else model_id
        self.tok = AutoTokenizer.from_pretrained(src)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(src)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.model.eval()
        self.batch_size = batch_size
        self.torch = torch

    def translate(self, texts: list[str], *, src: str, tgt: str) -> list[str]:
        out: list[str] = [""] * len(texts)
        idx = [i for i, t in enumerate(texts) if collapse_ws(t)]
        if not idx:
            return out
        self.tok.src_lang = src
        bos = None
        if hasattr(self.tok, "lang_code_to_id") and tgt in self.tok.lang_code_to_id:
            bos = self.tok.lang_code_to_id[tgt]
        else:
            bos = self.tok.convert_tokens_to_ids(tgt)
            if bos == getattr(self.tok, "unk_token_id", None):
                bos = self.tok.convert_tokens_to_ids(f"__{tgt}__")
        with self.torch.no_grad():
            for start in range(0, len(idx), self.batch_size):
                chunk = idx[start : start + self.batch_size]
                batch = [texts[i] for i in chunk]
                enc = self.tok(
                    batch,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=128,
                )
                enc = {k: v.to(self.device) for k, v in enc.items()}
                gen = self.model.generate(
                    **enc,
                    forced_bos_token_id=bos,
                    max_new_tokens=64,
                    num_beams=1,
                    do_sample=False,
                )
                dec = self.tok.batch_decode(gen, skip_special_tokens=True)
                for i, s in zip(chunk, dec):
                    out[i] = collapse_ws(s)
        return out


def mix(
    *,
    n: int = MIX_N,
    model_id: str = MIX_MODEL,
    local_dir: Path | None = None,
    batch_size: int = 8,
) -> list[dict]:
    rows = donors(n=n)
    if not rows:
        print("ta_mix: no Tamil donors in parsed jsonl")
        return []
    nllb = Nllb(model_id, local_dir=local_dir, batch_size=batch_size)
    ta = [r["text"] for r in rows]
    en = nllb.translate(ta, src=MIX_SRC_LANG, tgt=MIX_TGT_LANG)
    left_en: list[str] = []
    right_en: list[str] = []
    islands: list[str] = []
    for row, sent in zip(rows, en):
        plan = plan_island(sent, rng_for("ta_mix", "island", row["id"]))
        toks = sent.split()
        if plan is None or not toks:
            left_en.append("")
            right_en.append("")
            islands.append("")
            continue
        a, b = plan
        left_en.append(" ".join(toks[:a]))
        islands.append(" ".join(toks[a:b]))
        right_en.append(" ".join(toks[b:]))
    left_ta = nllb.translate(left_en, src=MIX_TGT_LANG, tgt=MIX_SRC_LANG)
    right_ta = nllb.translate(right_en, src=MIX_TGT_LANG, tgt=MIX_SRC_LANG)
    mixed = mix_pairs(rows, en, left_ta, right_ta, islands)
    dest = PARSED / "ta_mix.jsonl"
    dest.parent.mkdir(parents=True, exist_ok=True)
    from dataset_generation.data.harvest.assemble import _write_jsonl

    _write_jsonl(dest, mixed)
    print(f"ta_mix {len(mixed)}/{len(rows)} → {dest}")
    return mixed
