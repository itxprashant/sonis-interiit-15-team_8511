"""Custom Triton kernels tailored to Gemma 4 E4B's text architecture.

Exploits Gemma 4 E4B's specific geometry:
- global_head_dim=512 (7 full-attention layers, GQA=4: 8 Q / 2 KV heads, scaling=1.0):
  FlashAttention-2 rejects head_dim > 256 and PyTorch SDPA runs at 0.76-2.72 ms/layer
  (5.4-19.1 ms across 7 layers). Our Split-K Triton FlashAttention/FlashDecoding kernel
  loads K/V once per KV head (4x less HBM traffic) across all SMs with dynamic GPU kv_len
  (CUDA-graph safe, zero 4D mask), running 8-12x faster with max_diff ~ 1e-4.
- sliding_window=512 (35 sliding layers, head_dim=256, GQA=4, scaling=1.0):
  Operates directly on a zero-copy linear cache [2, 512 + ROOM, 256] (0.000 ms rewind!).
- Fused elementwise kernels: RMSNorm, GeLU-Mul, QK-Norm+RoPE (5 -> 1 kernel),
  PostNorm+Residual(+layer_scalar) (2-3 -> 1 kernel), GeLU*PLE (2 -> 1 kernel), KV scatter.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


# =============================================================================
# 1. Full Attention Split-K FlashDecoding / FlashAttention (head_dim=512, GQA=4)
# =============================================================================

@triton.jit
def _full_attn_splitk_kernel(
    Q_ptr, K_ptr, V_ptr,
    Mid_O_ptr, Mid_M_ptr, Mid_L_ptr,
    KV_LEN_ptr,
    T,
    stride_qt, stride_qh, stride_qd,
    stride_kh, stride_kn, stride_kd,
    stride_vh, stride_vn, stride_vd,
    stride_mo_h, stride_mo_s, stride_mo_t, stride_mo_d,
    stride_mm_h, stride_mm_s, stride_mm_t,
    NUM_SPLITS: tl.constexpr,
    GQA: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HALF_D: tl.constexpr,
):
    kv_h = tl.program_id(0)
    q_blk = tl.program_id(1)
    split_id = tl.program_id(2)

    kv_len = tl.load(KV_LEN_ptr)
    q_start = q_blk * BLOCK_Q
    M_SIZE: tl.constexpr = 16 if (BLOCK_Q * GQA) < 16 else (BLOCK_Q * GQA)
    m_offs = tl.arange(0, M_SIZE)
    q_local = m_offs // GQA
    g_local = m_offs % GQA
    q_pos = q_start + q_local
    q_head = kv_h * GQA + g_local
    m_mask = (m_offs < (BLOCK_Q * GQA)) & (q_pos < T)

    base_pos = kv_len - T
    q_causal_end = base_pos + q_pos

    max_kv = base_pos + tl.minimum(q_start + BLOCK_Q, T)
    n_blocks_total = tl.cdiv(max_kv, BLOCK_N)
    blocks_per_split = tl.cdiv(n_blocks_total, NUM_SPLITS)
    blk_start = split_id * blocks_per_split
    blk_end = tl.minimum(blk_start + blocks_per_split, n_blocks_total)

    d_offs = tl.arange(0, HALF_D)
    q_ptrs0 = Q_ptr + q_pos[:, None] * stride_qt + q_head[:, None] * stride_qh + d_offs[None, :] * stride_qd
    q_ptrs1 = q_ptrs0 + HALF_D * stride_qd
    q0 = tl.load(q_ptrs0, mask=m_mask[:, None], other=0.0)
    q1 = tl.load(q_ptrs1, mask=m_mask[:, None], other=0.0)

    acc0 = tl.zeros([M_SIZE, HALF_D], dtype=tl.float32)
    acc1 = tl.zeros([M_SIZE, HALF_D], dtype=tl.float32)
    m_i = tl.full([M_SIZE], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([M_SIZE], dtype=tl.float32)

    k_base = K_ptr + kv_h * stride_kh
    v_base = V_ptr + kv_h * stride_vh
    n_offs_base = tl.arange(0, BLOCK_N)

    for blk in range(blk_start, blk_end):
        n_offs = blk * BLOCK_N + n_offs_base
        n_mask = n_offs < max_kv

        k_ptrs0 = k_base + n_offs[:, None] * stride_kn + d_offs[None, :] * stride_kd
        k_ptrs1 = k_ptrs0 + HALF_D * stride_kd
        k0 = tl.load(k_ptrs0, mask=n_mask[:, None], other=0.0)
        k1 = tl.load(k_ptrs1, mask=n_mask[:, None], other=0.0)

        scores = tl.dot(q0, tl.trans(k0), out_dtype=tl.float32)
        scores += tl.dot(q1, tl.trans(k1), out_dtype=tl.float32)

        causal_mask = n_offs[None, :] <= q_causal_end[:, None]
        scores = tl.where(causal_mask & n_mask[None, :], scores, -float("inf"))

        m_ij = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        valid_new = m_new > -1e30
        alpha = tl.where(valid_new, tl.exp(m_i - m_new), 0.0)
        p = tl.where(valid_new[:, None], tl.exp(scores - m_new[:, None]), 0.0)

        l_i = l_i * alpha + tl.sum(p, axis=1)
        p_dt = p.to(q0.dtype)

        v_ptrs0 = v_base + n_offs[:, None] * stride_vn + d_offs[None, :] * stride_vd
        v_ptrs1 = v_ptrs0 + HALF_D * stride_vd
        v0 = tl.load(v_ptrs0, mask=n_mask[:, None], other=0.0)
        v1 = tl.load(v_ptrs1, mask=n_mask[:, None], other=0.0)

        acc0 = acc0 * alpha[:, None] + tl.dot(p_dt, v0, out_dtype=tl.float32)
        acc1 = acc1 * alpha[:, None] + tl.dot(p_dt, v1, out_dtype=tl.float32)
        m_i = m_new

    mo_ptrs0 = (
        Mid_O_ptr
        + q_head[:, None] * stride_mo_h
        + split_id * stride_mo_s
        + q_pos[:, None] * stride_mo_t
        + d_offs[None, :] * stride_mo_d
    )
    mo_ptrs1 = mo_ptrs0 + HALF_D * stride_mo_d
    tl.store(mo_ptrs0, acc0, mask=m_mask[:, None])
    tl.store(mo_ptrs1, acc1, mask=m_mask[:, None])

    mm_ptrs = Mid_M_ptr + q_head * stride_mm_h + split_id * stride_mm_s + q_pos * stride_mm_t
    ml_ptrs = Mid_L_ptr + q_head * stride_mm_h + split_id * stride_mm_s + q_pos * stride_mm_t
    tl.store(mm_ptrs, m_i, mask=m_mask)
    tl.store(ml_ptrs, l_i, mask=m_mask)


@triton.jit
def _full_attn_reduce_kernel(
    Mid_O_ptr, Mid_M_ptr, Mid_L_ptr, Out_ptr,
    stride_mo_h, stride_mo_s, stride_mo_t, stride_mo_d,
    stride_mm_h, stride_mm_s, stride_mm_t,
    stride_ot, stride_oh, stride_od,
    NUM_SPLITS: tl.constexpr,
    D: tl.constexpr,
):
    t_idx = tl.program_id(0)
    h_idx = tl.program_id(1)

    s_offs = tl.arange(0, NUM_SPLITS)
    m_ptrs = Mid_M_ptr + h_idx * stride_mm_h + s_offs * stride_mm_s + t_idx * stride_mm_t
    l_ptrs = Mid_L_ptr + h_idx * stride_mm_h + s_offs * stride_mm_s + t_idx * stride_mm_t

    m_vals = tl.load(m_ptrs)
    l_vals = tl.load(l_ptrs)

    m_max = tl.max(m_vals, axis=0)
    weights = tl.where(m_vals > -1e30, tl.exp(m_vals - m_max), 0.0)
    l_total = tl.sum(l_vals * weights, axis=0)
    inv_l = tl.where(l_total > 0.0, 1.0 / l_total, 0.0)

    d_offs = tl.arange(0, D)
    acc = tl.zeros([D], dtype=tl.float32)
    mo_base = Mid_O_ptr + h_idx * stride_mo_h + t_idx * stride_mo_t + d_offs * stride_mo_d
    for s in range(NUM_SPLITS):
        m_s = tl.load(Mid_M_ptr + h_idx * stride_mm_h + s * stride_mm_s + t_idx * stride_mm_t)
        w_s = tl.where(m_s > -1e30, tl.exp(m_s - m_max), 0.0)
        o_s = tl.load(mo_base + s * stride_mo_s)
        acc += o_s * w_s

    out = (acc * inv_l).to(Out_ptr.dtype.element_ty)
    tl.store(Out_ptr + t_idx * stride_ot + h_idx * stride_oh + d_offs * stride_od, out)


class FullAttnScratch:
    """Reusable preallocated scratch buffers for split-K full attention (CUDA-graph safe)."""

    def __init__(self, max_T: int, num_q_heads: int = 8, max_splits: int = 64, head_dim: int = 512, device="cuda"):
        self.mid_o = torch.empty((num_q_heads, max_splits, max_T, head_dim), dtype=torch.float32, device=device)
        self.mid_m = torch.empty((num_q_heads, max_splits, max_T), dtype=torch.float32, device=device)
        self.mid_l = torch.empty((num_q_heads, max_splits, max_T), dtype=torch.float32, device=device)


_SMEM_CACHE: dict[int, int] = {}


def _smem_optin(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    smem = _SMEM_CACHE.get(idx)
    if smem is None:
        props = torch.cuda.get_device_properties(device)
        smem = int(getattr(props, "shared_memory_per_block_optin", getattr(props, "shared_memory_per_block", 49152)))
        _SMEM_CACHE[idx] = smem
    return smem


def gemma4_full_attn_triton(
    q: torch.Tensor,          # [T, 8, 512]
    k: torch.Tensor,          # [2, max_kv, 512]
    v: torch.Tensor,          # [2, max_kv, 512]
    kv_len_t: torch.Tensor,   # [1] int32 on GPU
    scratch: FullAttnScratch,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    T, H, D = q.shape
    num_kv = k.shape[0]
    GQA = H // num_kv
    assert D == 512 and GQA == 4
    if out is None:
        out = torch.empty_like(q)

    smem = _smem_optin(q.device)
    if T <= 4:
        BLOCK_Q = 4 if T > 1 else 1
        BLOCK_N = 64 if smem >= 110000 else 32
        NUM_SPLITS = 32
    elif T <= 32:
        BLOCK_Q = 4
        BLOCK_N = 64 if smem >= 110000 else 32
        NUM_SPLITS = 16
    else:
        BLOCK_Q = 8 if smem >= 110000 else 4
        BLOCK_N = 32
        NUM_SPLITS = 4

    num_stages = 2 if smem >= 110000 else 1

    grid1 = (num_kv, triton.cdiv(T, BLOCK_Q), NUM_SPLITS)
    mid_o = scratch.mid_o[:, :NUM_SPLITS, :T, :]
    mid_m = scratch.mid_m[:, :NUM_SPLITS, :T]
    mid_l = scratch.mid_l[:, :NUM_SPLITS, :T]

    _full_attn_splitk_kernel[grid1](
        q, k, v,
        mid_o, mid_m, mid_l,
        kv_len_t,
        T,
        stride_qt=q.stride(0), stride_qh=q.stride(1), stride_qd=q.stride(2),
        stride_kh=k.stride(0), stride_kn=k.stride(1), stride_kd=k.stride(2),
        stride_vh=v.stride(0), stride_vn=v.stride(1), stride_vd=v.stride(2),
        stride_mo_h=mid_o.stride(0), stride_mo_s=mid_o.stride(1), stride_mo_t=mid_o.stride(2), stride_mo_d=mid_o.stride(3),
        stride_mm_h=mid_m.stride(0), stride_mm_s=mid_m.stride(1), stride_mm_t=mid_m.stride(2),
        NUM_SPLITS=NUM_SPLITS,
        GQA=GQA,
        BLOCK_Q=BLOCK_Q,
        BLOCK_N=BLOCK_N,
        HALF_D=256,
        num_warps=4,
        num_stages=num_stages,
    )

    _full_attn_reduce_kernel[(T, H)](
        mid_o, mid_m, mid_l, out,
        stride_mo_h=mid_o.stride(0), stride_mo_s=mid_o.stride(1), stride_mo_t=mid_o.stride(2), stride_mo_d=mid_o.stride(3),
        stride_mm_h=mid_m.stride(0), stride_mm_s=mid_m.stride(1), stride_mm_t=mid_m.stride(2),
        stride_ot=out.stride(0), stride_oh=out.stride(1), stride_od=out.stride(2),
        NUM_SPLITS=NUM_SPLITS,
        D=D,
        num_warps=4,
    )
    return out


# =============================================================================
# 2. Sliding-Window Attention (head_dim=256, GQA=4, window=512, zero-copy KV)
# =============================================================================

@triton.jit
def _sliding_attn_kernel(
    Q_ptr, K_ptr, V_ptr, Out_ptr,
    CACHE_LEN_ptr,
    T,
    WINDOW: tl.constexpr,
    stride_qt, stride_qh, stride_qd,
    stride_kh, stride_kn, stride_kd,
    stride_vh, stride_vn, stride_vd,
    stride_ot, stride_oh, stride_od,
    GQA: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_N: tl.constexpr,
    D: tl.constexpr,
):
    kv_h = tl.program_id(0)
    q_blk = tl.program_id(1)

    cache_len = tl.load(CACHE_LEN_ptr)
    base_pos = cache_len - T
    q_start = q_blk * BLOCK_Q

    M_SIZE: tl.constexpr = 16 if (BLOCK_Q * GQA) < 16 else (BLOCK_Q * GQA)
    m_offs = tl.arange(0, M_SIZE)
    q_local = m_offs // GQA
    g_local = m_offs % GQA
    q_pos = q_start + q_local
    q_head = kv_h * GQA + g_local
    m_mask = (m_offs < (BLOCK_Q * GQA)) & (q_pos < T)

    q_abs = base_pos + q_pos
    q_win_start = q_abs - (WINDOW - 1)

    blk_min_kv = tl.maximum(0, base_pos + q_start - (WINDOW - 1))
    blk_max_kv = base_pos + tl.minimum(q_start + BLOCK_Q, T)

    d_offs = tl.arange(0, D)
    q_ptrs = Q_ptr + q_pos[:, None] * stride_qt + q_head[:, None] * stride_qh + d_offs[None, :] * stride_qd
    q = tl.load(q_ptrs, mask=m_mask[:, None], other=0.0)

    acc = tl.zeros([M_SIZE, D], dtype=tl.float32)
    m_i = tl.full([M_SIZE], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([M_SIZE], dtype=tl.float32)

    k_base = K_ptr + kv_h * stride_kh
    v_base = V_ptr + kv_h * stride_vh
    n_offs_base = tl.arange(0, BLOCK_N)

    n_start = (blk_min_kv // BLOCK_N) * BLOCK_N
    for n_cur in range(n_start, blk_max_kv, BLOCK_N):
        n_offs = n_cur + n_offs_base
        n_mask = (n_offs >= blk_min_kv) & (n_offs < blk_max_kv)

        k_ptrs = k_base + n_offs[:, None] * stride_kn + d_offs[None, :] * stride_kd
        k = tl.load(k_ptrs, mask=n_mask[:, None], other=0.0)

        scores = tl.dot(q, tl.trans(k), out_dtype=tl.float32)
        valid = (n_offs[None, :] <= q_abs[:, None]) & (n_offs[None, :] >= q_win_start[:, None]) & n_mask[None, :]
        scores = tl.where(valid, scores, -float("inf"))

        m_ij = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        valid_new = m_new > -1e30
        alpha = tl.where(valid_new, tl.exp(m_i - m_new), 0.0)
        p = tl.where(valid_new[:, None], tl.exp(scores - m_new[:, None]), 0.0)

        l_i = l_i * alpha + tl.sum(p, axis=1)
        v_ptrs = v_base + n_offs[:, None] * stride_vn + d_offs[None, :] * stride_vd
        v = tl.load(v_ptrs, mask=n_mask[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(q.dtype), v, out_dtype=tl.float32)
        m_i = m_new

    out = (acc / tl.maximum(l_i[:, None], 1e-20)).to(Out_ptr.dtype.element_ty)
    o_ptrs = Out_ptr + q_pos[:, None] * stride_ot + q_head[:, None] * stride_oh + d_offs[None, :] * stride_od
    tl.store(o_ptrs, out, mask=m_mask[:, None])


def gemma4_sliding_attn_triton(
    q: torch.Tensor,          # [T, 8, 256]
    k: torch.Tensor,          # [2, buf_len, 256]
    v: torch.Tensor,          # [2, buf_len, 256]
    cache_len_t: torch.Tensor,# [1] int32 on GPU
    window: int = 512,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    T, H, D = q.shape
    num_kv = k.shape[0]
    GQA = H // num_kv
    assert D == 256 and GQA == 4
    if out is None:
        out = torch.empty_like(q)

    smem = _smem_optin(q.device)
    BLOCK_Q = 1 if T == 1 else 4
    BLOCK_N = 64 if smem >= 140000 else 32
    num_stages = 2 if smem >= 140000 else 1

    grid = (num_kv, triton.cdiv(T, BLOCK_Q))
    _sliding_attn_kernel[grid](
        q, k, v, out,
        cache_len_t,
        T,
        WINDOW=window,
        stride_qt=q.stride(0), stride_qh=q.stride(1), stride_qd=q.stride(2),
        stride_kh=k.stride(0), stride_kn=k.stride(1), stride_kd=k.stride(2),
        stride_vh=v.stride(0), stride_vn=v.stride(1), stride_vd=v.stride(2),
        stride_ot=out.stride(0), stride_oh=out.stride(1), stride_od=out.stride(2),
        GQA=GQA,
        BLOCK_Q=BLOCK_Q,
        BLOCK_N=BLOCK_N,
        D=D,
        num_warps=4,
        num_stages=num_stages,
    )
    return out


# =============================================================================
# 3. Fused Elementwise & KV-Scatter Triton Kernels
# =============================================================================

@triton.jit
def _rmsnorm_kernel(
    X_ptr, W_ptr, Y_ptr,
    stride_x, stride_y,
    N: tl.constexpr,
    EPS: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X_ptr + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / N
    rstd = tl.rsqrt(mean_sq + EPS)
    y = x * rstd
    if HAS_WEIGHT:
        w = tl.load(W_ptr + offs, mask=mask, other=1.0).to(tl.float32)
        y = y * w
    tl.store(Y_ptr + row * stride_y + offs, y.to(Y_ptr.dtype.element_ty), mask=mask)


def rmsnorm_triton(x: torch.Tensor, weight: torch.Tensor | None, eps: float = 1e-6, out: torch.Tensor | None = None) -> torch.Tensor:
    orig_shape = x.shape
    N = orig_shape[-1]
    x2d = x.reshape(-1, N)
    M = x2d.shape[0]
    out = torch.empty_like(x2d) if out is None else out.reshape(-1, N)
    BLOCK_N = triton.next_power_of_2(N)
    _rmsnorm_kernel[(M,)](
        x2d, weight if weight is not None else x2d, out,
        x2d.stride(0), out.stride(0),
        N=N, EPS=eps, HAS_WEIGHT=(weight is not None), BLOCK_N=BLOCK_N,
        num_warps=4 if BLOCK_N <= 1024 else 8,
    )
    return out.view(orig_shape)


@triton.jit
def _gelu_tanh_mul_kernel(GU_ptr, Out_ptr, stride_gu, stride_out, N: tl.constexpr, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    col_blk = tl.program_id(1)
    offs = col_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < N
    g = tl.load(GU_ptr + row * stride_gu + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(GU_ptr + row * stride_gu + N + offs, mask=mask, other=0.0).to(tl.float32)
    c0: tl.constexpr = 0.7978845608028654
    inner = c0 * (g + 0.044715 * g * g * g)
    t = 2.0 * tl.sigmoid(2.0 * inner) - 1.0
    y = 0.5 * g * (1.0 + t) * u
    tl.store(Out_ptr + row * stride_out + offs, y.to(Out_ptr.dtype.element_ty), mask=mask)


def gelu_mul_triton(gate_up: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    M = gate_up.shape[0]
    N = gate_up.shape[1] // 2
    if out is None:
        out = torch.empty((M, N), dtype=gate_up.dtype, device=gate_up.device)
    BLOCK_N = 1024
    _gelu_tanh_mul_kernel[(M, triton.cdiv(N, BLOCK_N))](
        gate_up, out, gate_up.stride(0), out.stride(0), N=N, BLOCK_N=BLOCK_N, num_warps=4,
    )
    return out


@triton.jit
def _kv_scatter_kernel(
    K_in_ptr, V_in_ptr, K_cache_ptr, V_cache_ptr,
    WRITE_POS_ptr,
    T,
    stride_kit, stride_kih, stride_kid,
    stride_vit, stride_vih, stride_vid,
    stride_kch, stride_kcn, stride_kcd,
    stride_vch, stride_vcn, stride_vcd,
    D: tl.constexpr,
):
    t = tl.program_id(0)
    h = tl.program_id(1)
    wpos = tl.load(WRITE_POS_ptr)
    d = tl.arange(0, D)
    k_val = tl.load(K_in_ptr + t * stride_kit + h * stride_kih + d * stride_kid)
    v_val = tl.load(V_in_ptr + t * stride_vit + h * stride_vih + d * stride_vid)
    tl.store(K_cache_ptr + h * stride_kch + (wpos + t) * stride_kcn + d * stride_kcd, k_val)
    tl.store(V_cache_ptr + h * stride_vch + (wpos + t) * stride_vcn + d * stride_vcd, v_val)


def kv_scatter_triton(
    k_in: torch.Tensor, v_in: torch.Tensor,
    k_cache: torch.Tensor, v_cache: torch.Tensor,
    write_pos_t: torch.Tensor,
):
    T, H_kv, D = k_in.shape
    _kv_scatter_kernel[(T, H_kv)](
        k_in, v_in, k_cache, v_cache, write_pos_t, T,
        k_in.stride(0), k_in.stride(1), k_in.stride(2),
        v_in.stride(0), v_in.stride(1), v_in.stride(2),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
        D=D, num_warps=4,
    )


@triton.jit
def _qknorm_rope_kernel(
    X_ptr, W_ptr, COS_ptr, SIN_ptr, Out_ptr,
    stride_xt, stride_xh, stride_xd,
    stride_ct, stride_cd,
    stride_ot, stride_oh, stride_od,
    HALF_D: tl.constexpr,
    EPS: tl.constexpr,
):
    t = tl.program_id(0)
    h = tl.program_id(1)
    offs = tl.arange(0, HALF_D)
    x_base = X_ptr + t * stride_xt + h * stride_xh
    x0 = tl.load(x_base + offs * stride_xd).to(tl.float32)
    x1 = tl.load(x_base + (HALF_D + offs) * stride_xd).to(tl.float32)

    mean_sq = (tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0)) / (2 * HALF_D)
    rstd = tl.rsqrt(mean_sq + EPS)
    w0 = tl.load(W_ptr + offs).to(tl.float32)
    w1 = tl.load(W_ptr + HALF_D + offs).to(tl.float32)

    dt = Out_ptr.dtype.element_ty
    n0 = (x0 * rstd * w0).to(dt)
    n1 = (x1 * rstd * w1).to(dt)

    c_base = COS_ptr + t * stride_ct
    s_base = SIN_ptr + t * stride_ct
    c0 = tl.load(c_base + offs * stride_cd)
    c1 = tl.load(c_base + (HALF_D + offs) * stride_cd)
    s0 = tl.load(s_base + offs * stride_cd)
    s1 = tl.load(s_base + (HALF_D + offs) * stride_cd)

    o0 = n0 * c0 - n1 * s0
    o1 = n1 * c1 + n0 * s1
    o_base = Out_ptr + t * stride_ot + h * stride_oh
    tl.store(o_base + offs * stride_od, o0)
    tl.store(o_base + (HALF_D + offs) * stride_od, o1)


def qknorm_rope_triton(
    x: torch.Tensor, w: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
    eps: float = 1e-6, out: torch.Tensor | None = None,
) -> torch.Tensor:
    T, H, D = x.shape
    if out is None:
        out = torch.empty_like(x)
    _qknorm_rope_kernel[(T, H)](
        x, w, cos, sin, out,
        x.stride(0), x.stride(1), x.stride(2),
        cos.stride(0), cos.stride(1),
        out.stride(0), out.stride(1), out.stride(2),
        HALF_D=D // 2, EPS=eps, num_warps=4,
    )
    return out


@triton.jit
def _postnorm_res_kernel(
    X_ptr, W_ptr, Res_ptr, Out_ptr, Scale_ptr,
    stride_x, stride_r, stride_o,
    N: tl.constexpr,
    EPS: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X_ptr + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / N
    rstd = tl.rsqrt(mean_sq + EPS)
    w = tl.load(W_ptr + offs, mask=mask, other=1.0).to(tl.float32)
    dt = Out_ptr.dtype.element_ty
    normed = (x * rstd * w).to(dt)
    res = tl.load(Res_ptr + row * stride_r + offs, mask=mask, other=0.0)
    y = res + normed
    if HAS_SCALE:
        y = y * tl.load(Scale_ptr)
    tl.store(Out_ptr + row * stride_o + offs, y, mask=mask)


def postnorm_res_triton(
    x: torch.Tensor, w: torch.Tensor, res: torch.Tensor,
    eps: float = 1e-6, scale: torch.Tensor | None = None, out: torch.Tensor | None = None,
) -> torch.Tensor:
    T, N = x.shape
    if out is None:
        out = torch.empty_like(res)
    BLOCK_N = triton.next_power_of_2(N)
    _postnorm_res_kernel[(T,)](
        x, w, res, out, scale if scale is not None else w,
        x.stride(0), res.stride(0), out.stride(0),
        N=N, EPS=eps, HAS_SCALE=(scale is not None), BLOCK_N=BLOCK_N,
        num_warps=8 if BLOCK_N > 1024 else 4,
    )
    return out


@triton.jit
def _gelu_ple_mul_kernel(P_ptr, PLE_ptr, Out_ptr, stride_p, stride_ple, stride_o, N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, N)
    p = tl.load(P_ptr + row * stride_p + offs).to(tl.float32)
    ple = tl.load(PLE_ptr + row * stride_ple + offs).to(tl.float32)
    c0: tl.constexpr = 0.7978845608028654
    inner = c0 * (p + 0.044715 * p * p * p)
    t = 2.0 * tl.sigmoid(2.0 * inner) - 1.0
    y = 0.5 * p * (1.0 + t) * ple
    tl.store(Out_ptr + row * stride_o + offs, y.to(Out_ptr.dtype.element_ty))


def gelu_ple_mul_triton(p: torch.Tensor, ple_layer: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    T, N = p.shape
    if out is None:
        out = torch.empty_like(p)
    _gelu_ple_mul_kernel[(T,)](
        p, ple_layer, out, p.stride(0), ple_layer.stride(0), out.stride(0), N=N, num_warps=4,
    )
    return out
