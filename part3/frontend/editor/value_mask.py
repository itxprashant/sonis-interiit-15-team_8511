"""Mask the numerical literal for encoding, retain original source pointers."""
from __future__ import annotations

from .facts import atoms


class NumberMaskTokenizer:
    """Fast-tokenizer wrapper whose returned offsets refer to the raw source.

    The existing lattice/executor still receives the complete original source.
    Only source/language enter this transform; no operation or evidence targets.
    """
    def __init__(self, tokenizer):
        if (not tokenizer.is_fast or not tokenizer.mask_token
                or tokenizer.mask_token_id is None):
            raise ValueError("number masking requires an existing fast-tokenizer mask token")
        self.tokenizer = tokenizer

    def __getattr__(self, name):
        return getattr(self.tokenizer, name)

    def __call__(self, lang, text, **kwargs):
        if kwargs.get("return_offsets_mapping") is not True or kwargs.get("truncation") is not False:
            raise ValueError("untruncated source offsets are required for number masking")
        numerals = [r for r in atoms(text) if r["kind"] == "number"]
        if len(numerals) != 1:
            raise ValueError("number masking retains the one-anchor editor scope")
        number = numerals[0]
        start, end = number["start"], number["end"]
        placeholder = self.tokenizer.mask_token
        masked_end = start+len(placeholder)
        encoded = self.tokenizer(lang, text[:start]+placeholder+text[end:], **kwargs)
        sequence, offsets = encoded.sequence_ids(), encoded["offset_mapping"]
        covering = [i for i, ((a, b), seq) in enumerate(zip(offsets, sequence))
                    if seq == 1 and b > start and a < masked_end]
        if (len(covering) != 1 or encoded["input_ids"][covering[0]] != self.tokenizer.mask_token_id
                or tuple(offsets[covering[0]]) != (start, masked_end)):
            raise ValueError("the inserted mask must be one exactly aligned source token")
        restored = []
        for (a, b), seq in zip(offsets, sequence):
            if seq != 1 or b <= a or b <= start:
                restored.append((a, b))
            elif a >= masked_end:
                restored.append((a+end-masked_end, b+end-masked_end))
            elif (a, b) == (start, masked_end):
                restored.append((start, end))
            else:
                raise ValueError("a token crosses the numerical mask boundary")
        encoded["offset_mapping"] = restored
        return encoded


def mask_coder(coder):
    if isinstance(coder.tokenizer, NumberMaskTokenizer):
        raise ValueError("refusing to apply numerical masking twice")  # noqa: TRY004 - the exception type stays ValueError
    coder.tokenizer = NumberMaskTokenizer(coder.tokenizer)
    return coder
