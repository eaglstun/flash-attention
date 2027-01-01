"""FA2 dense and packed MPS forward with online fp32 softmax and optional log-sum-exp."""

import functools
import os

import torch

from flash_attn.mps.metal_common import compile_kernel, pack_tiles, padded_length, window_bounds


_SOURCE = r"""
// Packed inputs have no padding between documents. Only the last
// partial fragment needs lane-wise loads. Never fetch another document's
// values, even when its attention weights would be zero.
template<bool Transpose = false>
inline void load_fragment(thread InputTile& tile, device const INPUT_TYPE* src,
                          uint first, uint length, ulong stride, ulong pitch, uint lane) {
#ifdef VARLEN
    if (first + 8 > length) {
        const uint r = row(lane), c = col(lane);
        #pragma unroll
        for (uint i = 0; i < 2; ++i) {
            const uint token = first + (Transpose ? c + i : r);
            const uint channel = Transpose ? r : c + i;
            tile.thread_elements()[i] = token < length
                ? src[token * stride + channel] : INPUT_TYPE(0);
        }
        return;
    }
#endif
    simdgroup_load(tile, src + first * stride, pitch, ulong2(0), Transpose);
}

// Each SIMD group processes one or two 8-row query tiles, rescaling
// the numerator and denominator to the same running maximum.
kernel void FORWARD_NAME(device const INPUT_TYPE* q [[buffer(0)]],
                          device const INPUT_TYPE* k [[buffer(1)]],
                          device const INPUT_TYPE* v [[buffer(2)]],
                          device INPUT_TYPE* out [[buffer(3)]],
                          device float* lse [[buffer(4)]],
                          constant long* args [[buffer(5)]],
                          constant float& scale [[buffer(6)]],
#ifdef VARLEN
                          device const int* cu_q [[buffer(7)]],
                          device const int* cu_k [[buffer(8)]],
#endif
                          uint2 tid [[thread_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint groups = HEAD_DIM == 128 ? 2 : 1;
    constexpr uint tiles = HEAD_DIM / 8;
    constexpr uint blocks = BLOCK_ROWS / 8;
    const uint base = tid.x / 32 * 8 * groups;
#ifdef VARLEN
    const uint hq = args[1], hk = args[2];
    const uint batch = tid.y / hq, head = tid.y % hq;
    const uint q_start = cu_q[batch], k_start = cu_k[batch];
    const uint nq = cu_q[batch + 1] - q_start, nk = cu_k[batch + 1] - k_start;
    if (base >= nq) return;
    const int shift = int(nk) - int(nq);
    const int before = min(int(args[3]), int(nk) - 1) - shift;
    const int after = min(int(args[4]), int(nq) - 1) + shift;
    const bool write_lse = args[5];
    const ulong lse_start = ulong(head) * args[0] + q_start;
    const ulong out_start = q_start;
#else
    const uint nq = args[0], nk = args[1], hq = args[2], hk = args[3];
    if (base >= nq) return;
    const uint batch = tid.y / hq, head = tid.y % hq;
    const ulong q_start = ulong(batch) * args[4], k_start = ulong(batch) * args[5];
    const int before = args[6], after = args[7];
    const bool write_lse = args[8];
    const ulong lse_start = ulong(tid.y) * nq;
    const ulong out_start = ulong(batch) * nq;
#endif
    const ulong qstride = ulong(hq) * D;
    q += q_start * qstride + head * D;
    const uint kv_head = head / (hq / hk);
#if HEAD_DIM == 128 && !defined(VARLEN)
    // Only dense D=128 uses prepacked contiguous KV tiles.
    const ulong kv = (ulong(batch) * hk + kv_head) * args[5] * D;
    const ulong kstride = D;
    constexpr uint step = 64, pitch = 8;
#else
    const ulong kstride = ulong(hk) * D;
    const ulong kv = k_start * kstride + kv_head * D;
    const ulong pitch = kstride;
    constexpr uint step = 8;
#endif
#if HEAD_DIM == 64
    InputTile queries[tiles];
    #pragma unroll
    for (uint t = 0; t < tiles; ++t)
        load_fragment(queries[t], q + t * 8, base, nq, qstride, qstride, lane);
#endif
    k += kv;
    v += kv;
    const uint begin = HAS_WINDOW ? uint(max(0, int(base) - before)) / B * B : 0;
    const uint end = HAS_WINDOW ? uint(clamp(int(base + 8 * groups) + after, 0, int(nk))) : nk;
    Tile acc[groups][tiles];
    float m[groups], sum[groups];
    #pragma unroll
    for (uint i = 0; i < groups; ++i) {
        m[i] = -FLT_MAX;
        sum[i] = 0;
        #pragma unroll
        for (uint t = 0; t < tiles; ++t)
            acc[i][t] = Tile(0.0f);
    }
    for (uint j = begin; j < end; j += B) {
        Tile p[groups][blocks];
        float keep[groups];
#if HEAD_DIM == 128
        // Load Q a fragment at a time to bound register use. Both query
        // tiles reuse each key fragment, then each value fragment below.
        #pragma unroll
        for (uint l = 0; l < blocks; ++l) {
            p[0][l] = Tile(0.0f);
            p[1][l] = Tile(0.0f);
        }
        #pragma unroll
        for (uint t = 0; t < tiles; ++t) {
            InputTile q0, q1;
            load_fragment(q0, q + t * 8, base, nq, qstride, qstride, lane);
            load_fragment(q1, q + t * 8, base + 8, nq, qstride, qstride, lane);
            #pragma unroll
            for (uint l = 0; l < blocks; ++l) {
                InputTile keys;
                load_fragment<true>(keys, k + t * step, j + l * 8, nk, kstride, pitch, lane);
                simdgroup_multiply_accumulate(p[0][l], q0, keys, p[0][l]);
                simdgroup_multiply_accumulate(p[1][l], q1, keys, p[1][l]);
            }
        }
#endif
        #pragma unroll
        for (uint i = 0; i < groups; ++i) {
            const uint r = base + i * 8 + row(lane);
            float peak = m[i];
            #pragma unroll
            for (uint l = 0; l < blocks; ++l) {
                const uint index = j + l * 8;
#if HEAD_DIM == 64
                p[i][l] = Tile(0.0f);
                #pragma unroll
                for (uint t = 0; t < tiles; ++t) {
                    InputTile keys;
                    load_fragment<true>(keys, k + t * step, index, nk, kstride, pitch, lane);
                    simdgroup_multiply_accumulate(p[i][l], queries[t], keys, p[i][l]);
                }
#endif
                float2 s = pair_of(p[i][l]) * scale;
                const int2 cols = int(index + col(lane)) + int2(0, 1);
                if (HAS_TAIL)
                    s = select(s, float2(-INFINITY), cols >= int(nk));
                if (HAS_WINDOW)
                    s = select(s, float2(-INFINITY),
                               (cols < int(r) - before) | (cols > int(r) + after));
                pair_of(p[i][l]) = s;
                peak = max(peak, max(s.x, s.y));
            }
            peak = row_max(peak);
            keep[i] = exp(m[i] - peak);
            m[i] = peak;
            sum[i] *= keep[i];
            #pragma unroll
            for (uint l = 0; l < blocks; ++l) {
                float2 w = exp(pair_of(p[i][l]) - peak);
                sum[i] += w.x + w.y;
                pair_of(p[i][l]) = w;
            }
        }
        #pragma unroll
        for (uint t = 0; t < tiles; ++t) {
            // Keep both accumulator indices constant. A loop over these two
            // updates, even with an unroll hint, was slower on M4 Max.
            pair_of(acc[0][t]) *= keep[0];
#if HEAD_DIM == 128
            pair_of(acc[1][t]) *= keep[1];
#endif
            #pragma unroll
            for (uint l = 0; l < blocks; ++l) {
                InputTile values;
                load_fragment(values, v + t * step, j + l * 8, nk, kstride, pitch, lane);
                simdgroup_multiply_accumulate(acc[0][t], p[0][l], values, acc[0][t]);
#if HEAD_DIM == 128
                simdgroup_multiply_accumulate(acc[1][t], p[1][l], values, acc[1][t]);
#endif
            }
        }
    }
    #pragma unroll
    for (uint i = 0; i < groups; ++i) {
        const float total = row_sum(float2(sum[i], 0)).x;
        const uint r = base + i * 8 + row(lane);
        if (r >= nq) continue;
        const float inv = total == 0 ? 0 : 1.0f / total;
        if (write_lse && col(lane) == 0)
            lse[lse_start + r] = total == 0 ? INFINITY : m[i] + log(total);
        device INPUT_TYPE* dest = out + (out_start + r) * qstride + head * D + col(lane);
        #pragma unroll
        for (uint t = 0; t < tiles; ++t) {
            float2 value = pair_of(acc[i][t]) * inv;
            dest[t * 8] = INPUT_TYPE(value.x);
            dest[t * 8 + 1] = INPUT_TYPE(value.y);
        }
    }
}
"""


@functools.lru_cache(maxsize=16)
def _kernel(dtype, dim, block_rows, tail, masked):
    source = _SOURCE.replace("FORWARD_NAME", "dense_forward")
    return compile_kernel(source, "dense_forward", dtype, dim, block_rows, tail, masked)


@functools.lru_cache(maxsize=4)
def _varlen_kernel(dtype, dim):
    source = "#define VARLEN 1\n" + _SOURCE.replace("FORWARD_NAME", "varlen_forward")
    return compile_kernel(
        source, "varlen_forward", dtype, dim, 64 if dim == 128 else 32, True, True
    )


def _pack(x, rows):
    """Keep BSHD strides for contiguous inputs and pad only the final tile."""
    if x.shape[1] != rows:
        return torch.nn.functional.pad(x, (0, 0, 0, 0, 0, rows - x.shape[1])).contiguous()
    return _contiguous(x)


def _contiguous(x):
    x = x.contiguous()
    return x.clone() if x.storage_offset() else x


def use_by_default(nq, nk, bounds, need_lse):
    shorter = min(nq, nk)
    left, right, windowed = bounds
    # Ordinary dense SDPA is already fused. Prefer Metal when it can skip
    # most of the keys or replace a separate normalizer pass.
    narrow = windowed and left + 1 + right <= shorter // 4
    causal_prefix = right == 0 and nq >= 2 * nk
    return shorter >= 2048 and (narrow or causal_prefix or need_lse)


@torch.no_grad()
def dense_forward(q, k, v, *, causal, softmax_scale, window_size, need_lse, grouped=False):
    """Return (output, FA2 LSE or None), or None for the existing PyTorch path."""
    # Mixed groups have already passed the whole-batch policy in metal_varlen.
    mode = os.getenv("FLASH_ATTENTION_MPS_METAL_FORWARD", "auto")
    if mode == "0" or q.ndim != 4 or k.ndim != 4:
        return None
    batch, nq, heads, dim = q.shape
    nk, kv_heads = k.shape[1:3]
    if (
        q.device.type != "mps"
        or q.dtype not in (torch.float16, torch.bfloat16)
        or dim not in (64, 128)
        or not min(batch, heads, kv_heads, nq, nk)
        or heads % kv_heads
        or k.shape != (batch, nk, kv_heads, dim)
        or v.shape != k.shape
        or max(nq, nk) > (2**32 - 1) // dim
        or any(t.dtype != q.dtype or t.device != q.device for t in (k, v))
    ):
        return None
    bounds = window_bounds(nq, nk, causal, window_size)
    if mode != "1" and not grouped and not use_by_default(nq, nk, bounds, need_lse):
        return None
    left, right, windowed = bounds
    block_rows = 64
    pq = padded_length(nq)
    pk = padded_length(nk, block_rows)
    kernel = _kernel(q.dtype, dim, block_rows, pk != nk, windowed or right == 0)
    if kernel is None:
        return None
    out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    # Always bind a real buffer even when no lane writes LSE.
    lse = torch.empty(
        (batch, heads, nq) if need_lse else (1,), device=q.device, dtype=torch.float32
    )
    # Translate the FA2 center (query index + shift) to signed tile offsets.
    shift = nk - nq
    pack_kv = pack_tiles if dim == 128 else _pack
    # Each threadgroup covers 32 query rows, including the padded tail.
    threads_per_group = 64 if dim == 128 else 128
    kernel(
        _pack(q, pq),
        pack_kv(k, pk),
        pack_kv(v, pk),
        out,
        lse,
        [nq, nk, heads, kv_heads, pq, pk, left - shift, right + shift, int(need_lse)],
        float(softmax_scale if softmax_scale is not None else dim**-0.5),
        threads=(pq // 32 * threads_per_group, batch * heads),
        group_size=(threads_per_group, 1),
    )
    return out, lse if need_lse else None


def varlen_forward(
    q, k, v, cu_q, cu_k, max_q, max_k, *, causal, softmax_scale, window_size, need_lse
):
    """Run one attention dispatch for validated, fully used packed sequences."""
    total_q, heads, dim = q.shape
    kv_heads = k.size(1)
    batch = cu_q.numel() - 1
    if (
        not heads
        or not kv_heads
        or heads % kv_heads
        or k.size(-1) != dim
        or any(t.dtype != q.dtype or t.device != q.device for t in (k, v))
        or max(total_q, k.size(0)) > 2**31 - 1
        or max(max_q, max_k) > (2**32 - 1) // dim
    ):
        return None
    kernel = _varlen_kernel(q.dtype, dim)
    if kernel is None:
        return None
    # Maxima come from validated offsets. The shader clamps the window
    # again and applies the bottom-right shift separately per sequence.
    left, right, _ = window_bounds(max_q, max_k, causal, window_size)
    out = q.new_empty(q.shape)
    lse = q.new_empty((heads, total_q) if need_lse else (1,), dtype=torch.float32)
    offsets_q = _contiguous(cu_q.to(device=q.device, dtype=torch.int32))
    offsets_k = (
        offsets_q if cu_k is cu_q else _contiguous(cu_k.to(device=q.device, dtype=torch.int32))
    )
    # One grid row per sequence and query head. SIMD groups beyond
    # the sequence's final query exit before loading any fragments.
    threads = 64 if dim == 128 else 128
    kernel(
        _contiguous(q),
        _contiguous(k),
        _contiguous(v),
        out,
        lse,
        [total_q, heads, kv_heads, left, right, int(need_lse)],
        float(softmax_scale if softmax_scale is not None else dim**-0.5),
        offsets_q,
        offsets_k,
        threads=(padded_length(max_q) // 32 * threads, batch * heads),
        group_size=(threads, 1),
    )
    return out, lse if need_lse else None
