"""SSL-AASIST anti-spoofing countermeasure, ported to run without fairseq (used by exp_e40_aasist).

Model: Tak et al., "Automatic speaker verification spoofing and deepfake detection using wav2vec 2.0 and
data augmentation", Odyssey 2022. Code: github.com/TakHemlata/SSL_Anti-spoofing (MIT); released checkpoints
(Google Drive folder linked from that README): LA_model.pth (ASVspoof 2021 LA track) and
Best_LA_model_for_DF.pth (DF track). Both were trained on ASVspoof 2019 LA train with RawBoost.

Port:
  front end  wav2vec 2.0 XLS-R 300M (fine-tuned jointly with the back end; all of its weights are in the
             checkpoint). The original builds it with fairseq and calls
             model(x, mask=False, features_only=True)['x'] -- the last transformer layer after the final
             encoder LayerNorm (layer_norm_first architecture). Here: transformers Wav2Vec2Model built from
             the facebook/wav2vec2-xls-r-300m architecture config, last_hidden_state (identical graph:
             conv feature extractor with LayerNorm, feature LayerNorm + projection, weight-normed
             positional conv, 24 pre-LN transformer layers, final LayerNorm). fairseq keys are renamed
             with the same table as transformers' fairseq->HF wav2vec2 conversion script.
             Contrastive-pretraining heads in the checkpoint (quantizer, project_q, final_proj) are not
             used by a features_only forward and are left out (reported by load()).
  back end   AASIST graph back end re-implemented in plain PyTorch from the repo's model.py, with the same
             parameter names so the checkpoint loads strictly. Quirk kept on purpose: in the repo's
             Residual_block.forward, conv1 is applied to the block input x, so the bn1 + SELU result is
             discarded (bn1 weights exist in the checkpoint but have no effect).
  input      raw 16 kHz waveform, no normalisation (the repo feeds librosa output straight to the model).
             Original eval: first 64,600 samples (~4.04 s); shorter clips are tiled (repeated) to 64,600.
  score      logit of class 1 (bona fide), as written by the repo's produce_evaluation_file: higher = more
             likely bona fide (real) speech.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CUT = 64600  # samples per window, as in the repo's eval dataset (~4.04 s at 16 kHz)
XLSR_REPO, XLSR_REV = "facebook/wav2vec2-xls-r-300m", "1a640f32ac3e39899438a2931f9924c02f080a54"
PREFIX = "ssl_model.model."
PRETRAIN_ONLY = ("quantizer.", "project_q.", "final_proj.")


# ------------------------------------------------------------------ input
def pad(x: np.ndarray, max_len: int = CUT) -> np.ndarray:
    """The repo's data_utils_SSL.pad: crop to max_len, or tile (repeat) a shorter clip up to max_len."""
    if len(x) >= max_len:
        return x[:max_len]
    reps = int(max_len / len(x)) + 1
    return np.tile(x, reps)[:max_len]


def windows(x: np.ndarray) -> np.ndarray:
    """(n, CUT) windows covering the clip: consecutive non-overlapping CUT-sample windows from the start;
    a tail of at least CUT/2 samples gets one extra end-aligned window (the last CUT samples); a clip of at
    most CUT samples gives the single original-protocol window pad(x). Window 0 is always the original
    eval input (first CUT samples)."""
    x = np.asarray(x, np.float32)
    if len(x) <= CUT:
        return pad(x)[None]
    n = len(x) // CUT
    w = [x[i * CUT:(i + 1) * CUT] for i in range(n)]
    if len(x) - n * CUT >= CUT // 2:
        w.append(x[len(x) - CUT:])
    return np.stack(w)


# ------------------------------------------------------------------ AASIST back end (repo model.py)
class GraphAttentionLayer(nn.Module):
    def __init__(self, in_dim, out_dim, temperature=1.0):
        super().__init__()
        self.att_proj = nn.Linear(in_dim, out_dim)
        self.att_weight = nn.Parameter(torch.empty(out_dim, 1))
        self.proj_with_att = nn.Linear(in_dim, out_dim)
        self.proj_without_att = nn.Linear(in_dim, out_dim)
        self.bn = nn.BatchNorm1d(out_dim)
        self.temp = temperature

    def forward(self, x):  # x (B, N, D); input dropout is the identity at inference
        att = torch.tanh(self.att_proj(x.unsqueeze(2) * x.unsqueeze(1)))  # pairwise node products
        att = F.softmax(torch.matmul(att, self.att_weight) / self.temp, dim=-2)  # (B, N, N, 1)
        x = self.proj_with_att(torch.matmul(att.squeeze(-1), x)) + self.proj_without_att(x)
        x = self.bn(x.reshape(-1, x.size(-1))).reshape(x.shape)
        return F.selu(x)


class HtrgGraphAttentionLayer(nn.Module):
    def __init__(self, in_dim, out_dim, temperature=1.0):
        super().__init__()
        self.proj_type1 = nn.Linear(in_dim, in_dim)
        self.proj_type2 = nn.Linear(in_dim, in_dim)
        self.att_proj = nn.Linear(in_dim, out_dim)
        self.att_projM = nn.Linear(in_dim, out_dim)
        self.att_weight11 = nn.Parameter(torch.empty(out_dim, 1))
        self.att_weight22 = nn.Parameter(torch.empty(out_dim, 1))
        self.att_weight12 = nn.Parameter(torch.empty(out_dim, 1))
        self.att_weightM = nn.Parameter(torch.empty(out_dim, 1))
        self.proj_with_att = nn.Linear(in_dim, out_dim)
        self.proj_without_att = nn.Linear(in_dim, out_dim)
        self.proj_with_attM = nn.Linear(in_dim, out_dim)
        self.proj_without_attM = nn.Linear(in_dim, out_dim)
        self.bn = nn.BatchNorm1d(out_dim)
        self.temp = temperature

    def forward(self, x1, x2, master=None):
        n1, n2 = x1.size(1), x2.size(1)
        x = torch.cat([self.proj_type1(x1), self.proj_type2(x2)], dim=1)
        if master is None:
            master = torch.mean(x, dim=1, keepdim=True)
        # attention map over all node pairs, one weight vector per block (type1-type1, type2-type2, cross)
        att = torch.tanh(self.att_proj(x.unsqueeze(2) * x.unsqueeze(1)))  # (B, N, N, D')
        board = torch.zeros_like(att[:, :, :, 0]).unsqueeze(-1)
        board[:, :n1, :n1, :] = torch.matmul(att[:, :n1, :n1, :], self.att_weight11)
        board[:, n1:, n1:, :] = torch.matmul(att[:, n1:, n1:, :], self.att_weight22)
        board[:, :n1, n1:, :] = torch.matmul(att[:, :n1, n1:, :], self.att_weight12)
        board[:, n1:, :n1, :] = torch.matmul(att[:, n1:, :n1, :], self.att_weight12)
        att = F.softmax(board / self.temp, dim=-2)
        # master node update (directional edges node -> master)
        am = torch.matmul(torch.tanh(self.att_projM(x * master)), self.att_weightM)
        am = F.softmax(am / self.temp, dim=-2)  # (B, N, 1)
        master = self.proj_with_attM(torch.matmul(am.squeeze(-1).unsqueeze(1), x)) + self.proj_without_attM(master)
        # node projection
        x = self.proj_with_att(torch.matmul(att.squeeze(-1), x)) + self.proj_without_att(x)
        x = F.selu(self.bn(x.reshape(-1, x.size(-1))).reshape(x.shape))
        return x.narrow(1, 0, n1), x.narrow(1, n1, n2), master


class GraphPool(nn.Module):
    def __init__(self, k: float, in_dim: int):
        super().__init__()
        self.k = k
        self.proj = nn.Linear(in_dim, 1)

    def forward(self, h):  # dropout before proj is the identity at inference
        scores = torch.sigmoid(self.proj(h))  # (B, N, 1)
        n = max(int(h.size(1) * self.k), 1)
        _, idx = torch.topk(scores, n, dim=1)  # sorted, descending (torch default, as in the repo)
        return torch.gather(h * scores, 1, idx.expand(-1, -1, h.size(2)))


class ResidualBlock(nn.Module):
    def __init__(self, nb_filts, first=False):
        super().__init__()
        self.first = first
        if not first:
            self.bn1 = nn.BatchNorm2d(nb_filts[0])
        self.conv1 = nn.Conv2d(nb_filts[0], nb_filts[1], kernel_size=(2, 3), padding=(1, 1), stride=1)
        self.bn2 = nn.BatchNorm2d(nb_filts[1])
        self.conv2 = nn.Conv2d(nb_filts[1], nb_filts[1], kernel_size=(2, 3), padding=(0, 1), stride=1)
        self.downsample = nb_filts[0] != nb_filts[1]
        if self.downsample:
            self.conv_downsample = nn.Conv2d(nb_filts[0], nb_filts[1], padding=(0, 1), kernel_size=(1, 3), stride=1)

    def forward(self, x):
        out = self.conv1(x)  # repo quirk: conv1 sees x, not selu(bn1(x)) (that result is discarded there)
        out = self.conv2(F.selu(self.bn2(out)))
        return out + (self.conv_downsample(x) if self.downsample else x)


class AasistBackend(nn.Module):
    """Everything in the repo's Model except ssl_model; same attribute names as the checkpoint."""

    def __init__(self):
        super().__init__()
        filts = [128, [1, 32], [32, 32], [32, 64], [64, 64]]
        gat_dims, pool_ratios, temps = [64, 32], [0.5, 0.5, 0.5, 0.5], [2.0, 2.0, 100.0, 100.0]
        self.LL = nn.Linear(1024, 128)
        self.first_bn = nn.BatchNorm2d(1)
        self.first_bn1 = nn.BatchNorm2d(64)
        self.encoder = nn.Sequential(
            nn.Sequential(ResidualBlock(filts[1], first=True)), nn.Sequential(ResidualBlock(filts[2])),
            nn.Sequential(ResidualBlock(filts[3])), nn.Sequential(ResidualBlock(filts[4])),
            nn.Sequential(ResidualBlock(filts[4])), nn.Sequential(ResidualBlock(filts[4])))
        self.attention = nn.Sequential(nn.Conv2d(64, 128, kernel_size=(1, 1)), nn.SELU(), nn.BatchNorm2d(128),
                                       nn.Conv2d(128, 64, kernel_size=(1, 1)))
        self.pos_S = nn.Parameter(torch.empty(1, 42, filts[-1][-1]))
        self.master1 = nn.Parameter(torch.empty(1, 1, gat_dims[0]))
        self.master2 = nn.Parameter(torch.empty(1, 1, gat_dims[0]))
        self.GAT_layer_S = GraphAttentionLayer(filts[-1][-1], gat_dims[0], temps[0])
        self.GAT_layer_T = GraphAttentionLayer(filts[-1][-1], gat_dims[0], temps[1])
        self.HtrgGAT_layer_ST11 = HtrgGraphAttentionLayer(gat_dims[0], gat_dims[1], temps[2])
        self.HtrgGAT_layer_ST12 = HtrgGraphAttentionLayer(gat_dims[1], gat_dims[1], temps[2])
        self.HtrgGAT_layer_ST21 = HtrgGraphAttentionLayer(gat_dims[0], gat_dims[1], temps[2])
        self.HtrgGAT_layer_ST22 = HtrgGraphAttentionLayer(gat_dims[1], gat_dims[1], temps[2])
        self.pool_S = GraphPool(pool_ratios[0], gat_dims[0])
        self.pool_T = GraphPool(pool_ratios[1], gat_dims[0])
        self.pool_hS1 = GraphPool(pool_ratios[2], gat_dims[1])
        self.pool_hT1 = GraphPool(pool_ratios[2], gat_dims[1])
        self.pool_hS2 = GraphPool(pool_ratios[2], gat_dims[1])
        self.pool_hT2 = GraphPool(pool_ratios[2], gat_dims[1])
        self.out_layer = nn.Linear(5 * gat_dims[1], 2)

    def forward(self, feat):  # feat (B, frames, 1024) from the SSL front end
        x = self.LL(feat).transpose(1, 2).unsqueeze(1)  # (B, 1, 128, frames)
        x = F.selu(self.first_bn(F.max_pool2d(x, (3, 3))))
        x = F.selu(self.first_bn1(self.encoder(x)))  # (B, 64, 42, T)
        w = self.attention(x)
        e_S = torch.sum(x * F.softmax(w, dim=-1), dim=-1).transpose(1, 2) + self.pos_S  # spectral nodes
        out_S = self.pool_S(self.GAT_layer_S(e_S))
        e_T = torch.sum(x * F.softmax(w, dim=-2), dim=-2).transpose(1, 2)  # temporal nodes
        out_T = self.pool_T(self.GAT_layer_T(e_T))

        def branch(st1, st2, pool_s, pool_t, master0):
            t1, s1, m1 = st1(out_T, out_S, master=master0)
            s1, t1 = pool_s(s1), pool_t(t1)
            ta, sa, ma = st2(t1, s1, master=m1)
            return t1 + ta, s1 + sa, m1 + ma

        T1, S1, M1 = branch(self.HtrgGAT_layer_ST11, self.HtrgGAT_layer_ST12, self.pool_hS1, self.pool_hT1, self.master1)
        T2, S2, M2 = branch(self.HtrgGAT_layer_ST21, self.HtrgGAT_layer_ST22, self.pool_hS2, self.pool_hT2, self.master2)
        oT, oS, m = torch.max(T1, T2), torch.max(S1, S2), torch.max(M1, M2)
        hidden = torch.cat([torch.max(torch.abs(oT), dim=1)[0], torch.mean(oT, dim=1),
                            torch.max(torch.abs(oS), dim=1)[0], torch.mean(oS, dim=1), m.squeeze(1)], dim=1)
        return self.out_layer(hidden)  # (B, 2); dropout before it is the identity at inference


# ------------------------------------------------------------------ fairseq -> transformers key map
_LAYER_SUB = {"self_attn.k_proj": "attention.k_proj", "self_attn.v_proj": "attention.v_proj",
              "self_attn.q_proj": "attention.q_proj", "self_attn.out_proj": "attention.out_proj",
              "self_attn_layer_norm": "layer_norm", "fc1": "feed_forward.intermediate_dense",
              "fc2": "feed_forward.output_dense", "final_layer_norm": "final_layer_norm"}


def front_key(k: str, pos_conv_names: dict) -> str | None:
    """fairseq Wav2Vec2Model key (without the ssl_model.model. prefix) -> transformers Wav2Vec2Model key."""
    if k == "mask_emb":
        return "masked_spec_embed"
    m = re.fullmatch(r"feature_extractor\.conv_layers\.(\d+)\.(\d+)(?:\.(\d+))?\.(weight|bias)", k)
    if m:  # fairseq block = Sequential(conv, dropout, Sequential(TransposeLast, LayerNorm, TransposeLast), GELU)
        i, t, sub, p = m.groups()
        if t == "0" and sub is None:
            return f"feature_extractor.conv_layers.{i}.conv.{p}"
        if t == "2" and sub == "1":
            return f"feature_extractor.conv_layers.{i}.layer_norm.{p}"
        return None
    m = re.fullmatch(r"(layer_norm|post_extract_proj|encoder\.layer_norm)\.(weight|bias)", k)
    if m:
        return {"layer_norm": "feature_projection.layer_norm", "post_extract_proj": "feature_projection.projection",
                "encoder.layer_norm": "encoder.layer_norm"}[m.group(1)] + "." + m.group(2)
    m = re.fullmatch(r"encoder\.pos_conv\.0\.(bias|weight_g|weight_v)", k)
    if m:
        return pos_conv_names[m.group(1)]
    m = re.fullmatch(r"encoder\.layers\.(\d+)\.(.+)\.(weight|bias)", k)
    if m and m.group(2) in _LAYER_SUB:
        return f"encoder.layers.{m.group(1)}.{_LAYER_SUB[m.group(2)]}.{m.group(3)}"
    return None


def build_front():
    from transformers import Wav2Vec2Config, Wav2Vec2Model

    cfg = Wav2Vec2Config.from_pretrained(XLSR_REPO, revision=XLSR_REV)
    cfg._attn_implementation = "eager"
    with torch.device("meta"):
        front = Wav2Vec2Model(cfg)
    return front, cfg


class SslAasist(nn.Module):
    def __init__(self, front, back):
        super().__init__()
        self.front, self.back = front, back

    @torch.inference_mode()
    def forward(self, x):  # x (B, CUT) raw 16 kHz waveform
        return self.back(self.front(x).last_hidden_state)


def load(ckpt: str | Path, threads: int = 6):
    """-> (model in eval mode, report dict). Every checkpoint tensor is either loaded (strict, shapes
    checked) or listed in report['unused'] (contrastive-pretraining heads only)."""
    torch.set_num_threads(threads)
    sd = torch.load(str(ckpt), map_location="cpu", weights_only=True, mmap=True)
    dp = all(k.startswith("module.") for k in sd)  # saved from nn.DataParallel (the DF checkpoint)
    if dp:
        sd = {k[len("module."):]: v for k, v in sd.items()}
    front, cfg = build_front()
    target = front.state_dict()
    if "encoder.pos_conv_embed.conv.weight_g" in target:
        pc = {"bias": "encoder.pos_conv_embed.conv.bias", "weight_g": "encoder.pos_conv_embed.conv.weight_g",
              "weight_v": "encoder.pos_conv_embed.conv.weight_v"}
    else:  # torch parametrizations.weight_norm: original0 = g (magnitude), original1 = v (direction)
        pc = {"bias": "encoder.pos_conv_embed.conv.bias",
              "weight_g": "encoder.pos_conv_embed.conv.parametrizations.weight.original0",
              "weight_v": "encoder.pos_conv_embed.conv.parametrizations.weight.original1"}
    fsd, bsd, unused, unmapped, shape_bad = {}, {}, [], [], []
    for k, v in sd.items():
        if k.startswith(PREFIX):
            kk = k[len(PREFIX):]
            if kk.startswith(PRETRAIN_ONLY):
                unused.append(k)
                continue
            t = front_key(kk, pc)
            if t is None or t not in target:
                unmapped.append(k)
                continue
            if tuple(target[t].shape) != tuple(v.shape):
                shape_bad.append((k, tuple(v.shape), t, tuple(target[t].shape)))
            fsd[t] = v
        else:
            bsd[k] = v
    assert not unmapped and not shape_bad, (unmapped, shape_bad)
    missing_front = sorted(set(target) - set(fsd))
    front.load_state_dict(fsd, strict=True, assign=True)
    back = AasistBackend()
    bt = back.state_dict()
    shape_bad += [(k, tuple(v.shape), k, tuple(bt[k].shape)) for k, v in bsd.items() if k in bt and tuple(bt[k].shape) != tuple(v.shape)]
    assert not shape_bad, shape_bad
    back.load_state_dict(bsd, strict=True)
    model = SslAasist(front, back).eval()
    report = {"n_tensors": len(sd), "dataparallel_prefix": dp, "n_front": len(fsd), "n_back": len(bsd), "unused": unused,
              "unmapped": unmapped, "missing_front": missing_front, "shape_mismatch": shape_bad,
              "n_params_used": int(sum(v.numel() for v in fsd.values()) + sum(v.numel() for k, v in bsd.items() if v.dtype.is_floating_point)),
              "front_config": {k: getattr(cfg, k) for k in ("hidden_size", "num_hidden_layers", "num_attention_heads", "intermediate_size",
                                                         "feat_extract_norm", "do_stable_layer_norm", "conv_bias", "num_conv_pos_embeddings",
                                                         "num_conv_pos_embedding_groups")}}
    return model, report


def score_windows(model, wins: np.ndarray, batch: int = 4) -> np.ndarray:
    """(n, CUT) float32 windows -> (n, 2) logits [spoof, bona fide]."""
    out = []
    for i in range(0, len(wins), batch):
        out.append(model(torch.from_numpy(np.ascontiguousarray(wins[i:i + batch], dtype=np.float32))).float().numpy())
    return np.concatenate(out)
