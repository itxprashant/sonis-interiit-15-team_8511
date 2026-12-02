"""One frozen encoder in memory, many learned components on it (2 Dec 2026).

The tagger adapter, the short-form meaning adapters and the spelling adapter can all sit on one public MuRIL-large. Each component
gets its own *view*: a new module tree whose weight tensors are the base's own (nothing is copied), so its adapters, LayerNorms and
biases change only that view. Views are independent objects: components batch and run in parallel exactly as with their own
encoder, and the large matrices exist once per device.

    from shared import encoder_base
    enc = encoder_base.view("models/encoders/muril-large-cased", "cuda")   # shares the cached base's parameters
    encoder_base.own(enc, ["encoder.layer.0.output.LayerNorm.weight"])    # this view gets its own copy of these tensors
    encoder_base.view_of(tagger.net.enc)                                   # a view of any module (a fine-tuned encoder)
    encoder_base.loaded()                                                  # [(path, device)] of the bases in memory

The base is cached by (real path, device); a symlink to the same folder shares it. ``RIME_SHARED_ENCODER`` (a folder) replaces
every caller's path, so all components meet on one base even when their manifests name different copies of it.
"""
from __future__ import annotations

import copy
import os
import threading
from pathlib import Path

_CACHE: dict[tuple[str, str], object] = {}
_LOCK = threading.Lock()


def _key(path, device, override: bool = True) -> tuple[str, str]:
    p = (os.environ.get("RIME_SHARED_ENCODER") if override else None) or str(path)
    resolved = str(Path(p).resolve()) if Path(p).exists() else p
    return resolved, str(device or "cpu")


def base(path, device=None, override: bool = True):
    """the cached frozen encoder (``AutoModel``, eval mode, no gradients) of ``path`` on ``device``; ``override=False``: the path
    given even when ``RIME_SHARED_ENCODER`` is set (a component trained on another base, e.g. L12 on MuRIL-base). Local files only:
    the compute nodes are offline, and a missing folder must not turn into a hub id."""
    key = _key(path, device, override)
    with _LOCK:
        if key not in _CACHE:
            from transformers import AutoModel
            m = AutoModel.from_pretrained(key[0], local_files_only=True).eval().to(key[1])
            for p in m.parameters(): p.requires_grad_(False)
            _CACHE[key] = m
        return _CACHE[key]


def view(path, device=None, override: bool = True):
    """a new module tree over the base's parameters and buffers (no tensor is copied)"""
    m = base(path, device, override)
    memo = {id(t): t for t in list(m.parameters()) + list(m.buffers())}
    return copy.deepcopy(m, memo)


def view_of(module):
    """a new module tree over any module's parameters and buffers (a view of a fine-tuned tagger's own encoder)"""
    memo = {id(t): t for t in list(module.parameters()) + list(module.buffers())}
    return copy.deepcopy(module, memo)


def own(module, names) -> int:
    """give ``module`` its own copy of the named parameters (dotted names relative to it), so loading an adapter's LayerNorms or
    biases into this view leaves the shared base and every other view as they are; -> number replaced"""
    import torch
    n = 0
    for name in names:
        *path, attr = name.split(".")
        mod = module
        for part in path: mod = getattr(mod, part)
        old = getattr(mod, attr)
        setattr(mod, attr, torch.nn.Parameter(old.detach().clone(), requires_grad=False)); n += 1
    return n


def shares(a, b) -> bool:
    """do two modules hold the same tensor for at least one parameter (are they views of one base)?"""
    ids = {p.data_ptr() for p in a.parameters()}
    return any(p.data_ptr() in ids for p in b.parameters())


def loaded() -> list[tuple[str, str]]:
    return sorted(_CACHE)


def clear():
    with _LOCK:
        _CACHE.clear()
