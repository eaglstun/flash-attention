"""FA2 dense MPS forward with online fp32 softmax and optional log-sum-exp."""

import functools
import os

import torch

from flash_attn.mps.metal_common import compile_kernel, padded_length, window_bounds


_SOURCE = r"""
// One SIMD group owns eight queries. Stream K and V once, rescaling
// the numerator and denominator to the same running maximum.
kernel void dense_forward(device const INPUT_TYPE* q [[buffer(0)]],
                          device const INPUT_TYPE* k [[buffer(1)]],
                          device const INPUT_TYPE* v [[buffer(2)]],
                          device INPUT_TYPE* out [[buffer(3)]],
                          device float* lse [[buffer(4)]],
                          constant long* args [[buffer(5)]],
                          constant float& scale [[buffer(6)]],
                          uint2 tid [[thread_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    const uint base = tid.x / 32 * 8;
    const uint nq = args[0], nk = args[1], hq = args[2], hk = args[3];
    if (base >= nq) return;
    // BSHD storage. Each group of hq/hk query heads reads one KV head.
    const uint batch = tid.y / hq, head = tid.y % hq;
    const ulong qstride = ulong(hq) * D, kstride = ulong(hk) * D;
    q += (ulong(batch) * args[4] + base) * qstride + head * D;
    const ulong kv = ulong(batch) * args[5] * kstride + (head / (hq / hk)) * D;
    k += kv;
    v += kv;
    const uint r = base + row(lane);
    const int before = args[6], after = args[7];
    const uint begin = HAS_WINDOW ? uint(max(0, int(base) - before)) / B * B : 0;
    const uint end = HAS_WINDOW ? uint(clamp(int(base) + 8 + after, 0, int(nk))) : nk;
    constexpr uint tiles = HEAD_DIM / 8;
    constexpr uint blocks = BLOCK_ROWS / 8;
    InputTile queries[tiles];
    Tile acc[tiles];
    #pragma unroll
    for (uint t = 0; t < tiles; ++t) {
        simdgroup_load(queries[t], q + t * 8, qstride);
        acc[t] = Tile(0.0f);
    }
    // A finite floor also covers rows that never see a valid key.
    float m = -FLT_MAX;
    float sum = 0;
    for (uint j = begin; j < end; j += B) {
        Tile p[blocks];
        float peak = m;
        #pragma unroll
        for (uint l = 0; l < blocks; ++l) {
            const uint index = j + l * 8;
            p[l] = Tile(0.0f);
            #pragma unroll
            for (uint t = 0; t < tiles; ++t) {
                InputTile keys;
                simdgroup_load(keys, k + index * kstride + t * 8, kstride, ulong2(0), true);
                simdgroup_multiply_accumulate(p[l], queries[t], keys, p[l]);
            }
            float2 s = pair_of(p[l]) * scale;
            const int2 cols = int(index + col(lane)) + int2(0, 1);
            if (HAS_TAIL)
                s = select(s, float2(-INFINITY), cols >= int(nk));
            if (HAS_WINDOW)
                s = select(s, float2(-INFINITY),
                           (cols < int(r) - before) | (cols > int(r) + after));
            pair_of(p[l]) = s;
            peak = max(peak, max(s.x, s.y));
        }
        peak = row_max(peak);
        const float keep = exp(m - peak);
        m = peak;
        sum *= keep;
        #pragma unroll
        for (uint l = 0; l < blocks; ++l) {
            float2 w = exp(pair_of(p[l]) - m);
            sum += w.x + w.y;
            pair_of(p[l]) = w;
        }
        #pragma unroll
        for (uint t = 0; t < tiles; ++t) {
            pair_of(acc[t]) *= keep;
            #pragma unroll
            for (uint l = 0; l < blocks; ++l) {
                InputTile values;
                simdgroup_load(values, v + (j + l * 8) * kstride + t * 8, kstride);
                simdgroup_multiply_accumulate(acc[t], p[l], values, acc[t]);
            }
        }
    }
    // All four lanes for this row share the running maximum. Reduce the
    // denominator just once, after the final block.
    const float total = row_sum(float2(sum, 0)).x;
    if (r >= nq) return;
    const float inv = total == 0 ? 0 : 1.0f / total;
    if (args[8] && col(lane) == 0)
        lse[ulong(tid.y) * nq + r] = total == 0 ? INFINITY : m + log(total);
    out += (ulong(batch) * nq + r) * qstride + head * D + col(lane);
    #pragma unroll
    for (uint t = 0; t < tiles; ++t) {
        float2 value = pair_of(acc[t]) * inv;
        out[t * 8] = INPUT_TYPE(value.x);
        out[t * 8 + 1] = INPUT_TYPE(value.y);
    }
}
"""


@functools.lru_cache(maxsize=16)
def _kernel(dtype, dim, block_rows, tail, masked):
    return compile_kernel(_SOURCE, "dense_forward", dtype, dim, block_rows, tail, masked)


def _pack(x, rows):
    """Keep BSHD strides for contiguous inputs and pad only the final tile."""
    if x.shape[1] != rows:
        return torch.nn.functional.pad(x, (0, 0, 0, 0, 0, rows - x.shape[1])).contiguous()
    x = x.contiguous()
    return x.clone() if x.storage_offset() else x


@torch.no_grad()
def dense_forward(q, k, v, *, causal, softmax_scale, window_size, need_lse):
    """Return (output, FA2 LSE or None), or None for the existing PyTorch path."""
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
    shorter = min(nq, nk)
    if mode != "1" and shorter < 2048:
        return None
    left, right, windowed = window_bounds(nq, nk, causal, window_size)
    # Ordinary dense SDPA is already fused. Prefer Metal when it can skip
    # most of the keys or replace a separate normalizer pass.
    narrow = windowed and left + 1 + right <= shorter // 4
    causal_prefix = right == 0 and nq >= 2 * nk
    fuse_lse = need_lse and (dim == 64 or (right == 0 and nq >= nk))
    if mode != "1" and not (narrow or causal_prefix or fuse_lse):
        return None
    block_rows = 64 if dim == 64 else 32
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
    kernel(
        _pack(q, pq),
        _pack(k, pk),
        _pack(v, pk),
        out,
        lse,
        [nq, nk, heads, kv_heads, pq, pk, left - shift, right + shift, int(need_lse)],
        float(softmax_scale if softmax_scale is not None else dim**-0.5),
        threads=(pq // 8 * 32, batch * heads),
        group_size=(128, 1),
    )
    return out, lse if need_lse else None
