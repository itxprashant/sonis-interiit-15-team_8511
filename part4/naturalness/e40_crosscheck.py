"""E40 port cross-checks (called by exp_e40_aasist verify; no extra downloads).

1. Back end: the repo's own model.py (pinned commit 4acaa61dcef5f7610f43aa4d0b29c4559b970cd2, kept at
   data/cache/e40_sslaasist/ref/model.py) is executed with `import fairseq` served by a stub whose
   checkpoint loader returns a wrapper around our transformers front end; the repo's Model then runs its
   own AASIST code on the same front-end features as our re-implementation. Its back-end weights are the
   ones loaded into our port, so any output difference comes from the re-implemented back end.
2. Front end: an independent forward pass written directly on the checkpoint's fairseq-named tensors,
   following fairseq's wav2vec2 definitions (conv feature extractor with per-layer LayerNorm + GELU,
   feature LayerNorm, post_extract_proj, weight-normed positional conv + SamePad + GELU, 24 pre-LN
   transformer layers, final encoder LayerNorm), compared with transformers' last_hidden_state.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

REF = Path("data/cache/e40_sslaasist/ref/model.py")


class _FairseqStandIn(nn.Module):
    """What fairseq.checkpoint_utils.load_model_ensemble_and_task would return inside the repo's SSLModel."""

    def __init__(self, front):
        super().__init__()
        self.front = front

    def forward(self, x, mask=False, features_only=True):
        assert features_only and not mask
        return {"x": self.front(x).last_hidden_state}


def repo_model(front, back_state: dict, ref: Path = REF):
    stub = types.ModuleType("fairseq")
    stub.checkpoint_utils = types.SimpleNamespace(load_model_ensemble_and_task=lambda paths: ([_FairseqStandIn(front)], None, None))
    saved = sys.modules.get("fairseq")
    sys.modules["fairseq"] = stub
    try:
        ns = {"__name__": "ssl_antispoofing_model_reference"}
        exec(compile(ref.read_text(encoding="utf-8"), str(ref), "exec"), ns)
        m = ns["Model"](None, "cpu")
    finally:
        if saved is None:
            sys.modules.pop("fairseq", None)
        else:
            sys.modules["fairseq"] = saved
    missing, unexpected = m.load_state_dict(back_state, strict=False)
    assert all(k.startswith("ssl_model.") for k in missing) and not unexpected, (missing[:5], unexpected[:5])
    return m.eval()


@torch.inference_mode()
def fairseq_reference_features(sd: dict, x: torch.Tensor) -> torch.Tensor:
    """sd: fairseq wav2vec2 tensors (keys without the ssl_model.model. prefix). x (B, samples) -> (B, frames, 1024)."""
    h = x.unsqueeze(1)
    for i, (k, s) in enumerate([(10, 5), (3, 2), (3, 2), (3, 2), (3, 2), (2, 2), (2, 2)]):
        p = f"feature_extractor.conv_layers.{i}."
        h = F.conv1d(h, sd[p + "0.weight"], sd[p + "0.bias"], stride=s)
        h = F.layer_norm(h.transpose(1, 2), (h.size(1),), sd[p + "2.1.weight"], sd[p + "2.1.bias"], 1e-5).transpose(1, 2)
        h = F.gelu(h)
    h = F.layer_norm(h.transpose(1, 2), (512,), sd["layer_norm.weight"], sd["layer_norm.bias"], 1e-5)
    h = F.linear(h, sd["post_extract_proj.weight"], sd["post_extract_proj.bias"])
    g, v = sd["encoder.pos_conv.0.weight_g"], sd["encoder.pos_conv.0.weight_v"]
    w = v * (g / v.norm(dim=(0, 1), keepdim=True))  # weight_norm(dim=2)
    pc = F.conv1d(h.transpose(1, 2), w, sd["encoder.pos_conv.0.bias"], padding=64, groups=16)[:, :, :-1]  # SamePad(128)
    h = h + F.gelu(pc).transpose(1, 2)
    B, T, D = h.shape
    for i in range(24):
        p = f"encoder.layers.{i}."
        y = F.layer_norm(h, (D,), sd[p + "self_attn_layer_norm.weight"], sd[p + "self_attn_layer_norm.bias"], 1e-5)
        q, k_, v_ = (F.linear(y, sd[p + f"self_attn.{n}_proj.weight"], sd[p + f"self_attn.{n}_proj.bias"]).view(B, T, 16, 64).transpose(1, 2)
                     for n in ("q", "k", "v"))
        a = torch.softmax((q * 64 ** -0.5) @ k_.transpose(-1, -2), dim=-1) @ v_
        h = h + F.linear(a.transpose(1, 2).reshape(B, T, D), sd[p + "self_attn.out_proj.weight"], sd[p + "self_attn.out_proj.bias"])
        y = F.layer_norm(h, (D,), sd[p + "final_layer_norm.weight"], sd[p + "final_layer_norm.bias"], 1e-5)
        h = h + F.linear(F.gelu(F.linear(y, sd[p + "fc1.weight"], sd[p + "fc1.bias"])), sd[p + "fc2.weight"], sd[p + "fc2.bias"])
    return F.layer_norm(h, (D,), sd["encoder.layer_norm.weight"], sd["encoder.layer_norm.bias"], 1e-5)


def run(model, ckpt_path, wins) -> dict:
    """model: e40_sslaasist.SslAasist; wins (n, CUT) float32. -> max abs differences."""
    from naturalness.e40_sslaasist import PREFIX

    x = torch.from_numpy(wins)
    ours = model(x)
    with torch.inference_mode():
        theirs = repo_model(model.front, model.back.state_dict())(x)
        feats = model.front(x).last_hidden_state
    sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=True, mmap=True)
    sd = {(k[len("module."):] if k.startswith("module.") else k): v for k, v in sd.items()}
    ref = fairseq_reference_features({k[len(PREFIX):]: v for k, v in sd.items() if k.startswith(PREFIX)}, x)
    return {"backend_vs_repo_logit_maxdiff": float((ours - theirs).abs().max()),
            "front_vs_fairseq_ref_maxdiff": float((feats - ref).abs().max()),
            "front_feature_absmax": float(feats.abs().max())}
