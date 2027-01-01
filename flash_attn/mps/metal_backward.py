"""Tiled FA2 backward for dense self-attention and cross-attention on MPS.

The dQ dispatch streams K/V and accumulates unnormalized softmax weights
w = exp(score - row_max). With Z = sum(w) and dP = dout @ V.T, it computes
delta = sum(w * dP) / Z and dQ = scale * ((w * dP) @ K - delta * (w @ K)) / Z.
Only (row_max, 1/Z, delta) survive per query. The dK/dV dispatch streams
Q/dout and uses these statistics to reconstruct P and dS = P * (dP - delta).
For grouped and multi-query attention, each KV tile accumulates contributions
from all its query heads in fp32 before storing the shared gradients.
Neither dispatch needs the forward LSE or a sequence-by-sequence buffer.
"""

import functools
import os

import torch

from flash_attn.mps.metal_common import compile_kernel, pack_tiles, padded_length, window_bounds


_SOURCE = r"""
// One SIMD group owns 8 rows of dQ or of (dK, dV). KV evaluates
// transposed tiles so all three gradients have a single writer.
// (a,b) have fixed row indices and (c,e) stream through in blocks of B rows.
// dQ uses (Q,dout) and (K,V). dK/dV swap the two pairs.
template<bool KV>
inline void backward(device const INPUT_TYPE* a, device const INPUT_TYPE* b,
                     device const INPUT_TYPE* c, device const INPUT_TYPE* e,
                     device float* dx, device float* dy, device float4* stats,
                     uint2 strides, uint2 lengths, bool causal, float scale, uint heads_per_kv,
                     uint2 group, uint lane, int2 window) {
    const uint base = group.x * 8;
    const uint diagonal = base / B * B;
    // x is Q and y is KV. The output side owns rows, the other side streams.
    const uint n = KV ? strides.x : strides.y;
    const uint valid = KV ? lengths.x : lengths.y;
    const ulong head = ulong(group.y) * (KV ? strides.y : strides.x);
    a += (head + base) * D;
    b += (head + base) * D;
    // Flattening batch and heads preserves contiguous groups. In dQ,
    // group.y indexes Q. In dK/dV it indexes the shared KV head.
    const ulong q_row = KV ? ulong(group.y) * heads_per_kv * strides.x : head;
    const ulong kv_row = KV ? head : ulong(group.y / heads_per_kv) * n;
    stats += q_row;
    // Each 8x8 fragment spans eight features of the same eight rows.
    // Only the 128-wide inputs are tiled. All stores remain row-major.
    constexpr uint stride = HEAD_DIM == 128 ? 8 : HEAD_DIM;
    constexpr uint step = HEAD_DIM == 128 ? 64 : 8;
    constexpr uint tiles = HEAD_DIM / 8;
    constexpr uint blocks = BLOCK_ROWS / 8;
    Tile acc[tiles], aux[tiles];
    // A boundary block can be entirely masked for some rows. Start at a
    // finite floor so their online update never subtracts two infinities.
    float m = HAS_WINDOW ? -FLT_MAX : -INFINITY;
    float2 sums = 0;
    #pragma unroll
    for (uint t = 0; t < tiles; ++t) {
        acc[t] = Tile(0.0f);
        aux[t] = Tile(0.0f);
    }
    const uint r = base + row(lane);
    // Reverse the signed, bottom-right aligned bounds for the KV pass.
    // A complete group can lie before the first visible query or key.
    const int before = KV ? window.y : window.x;
    const int after = KV ? window.x : window.y;
    uint begin = causal && KV ? diagonal : 0;
    uint end = causal && !KV ? diagonal + B : n;
    if (HAS_WINDOW) {
        begin = uint(max(0, int(base) - before)) / B * B;
        end = uint(clamp(int(base) + 8 + after, 0, int(n)));
    }
    const uint streams = KV ? heads_per_kv : 1;
    for (uint h = 0; h < streams; ++h) {
        const ulong start = KV ? q_row + ulong(h) * n : kv_row;
        device const INPUT_TYPE* lhs = c + start * D;
        device const INPUT_TYPE* rhs = e + start * D;
        for (uint j = begin; j < end; j += B) {
            Tile p[blocks], ds[blocks];
            #pragma unroll
            for (uint l = 0; l < blocks; ++l) {
                p[l] = Tile(0.0f);
                ds[l] = Tile(0.0f);
            }
            // Reuse one pair of fragments across all columns of the score
            // tile. Keeping two complete 128-wide rows live costs registers.
            #pragma unroll
            for (uint t = 0; t < tiles; ++t) {
                InputTile x, y;
                simdgroup_load(x, a + t * step, stride);
                simdgroup_load(y, b + t * step, stride);
                #pragma unroll
                for (uint l = 0; l < blocks; ++l) {
                    InputTile kt, vt;
                    const uint offset = (j + l * 8) * D + t * step;
                    simdgroup_load(kt, lhs + offset, stride, ulong2(0), true);
                    simdgroup_load(vt, rhs + offset, stride, ulong2(0), true);
                    simdgroup_multiply_accumulate(p[l], x, kt, p[l]);
                    simdgroup_multiply_accumulate(ds[l], y, vt, ds[l]);
                }
            }
            float peak = m;
            #pragma unroll
            for (uint l = 0; l < blocks; ++l) {
                uint k = j + l * 8 + col(lane);
                float2 s = pair_of(p[l]) * scale;
                // Exclude padded keys in dQ and padded queries in dK/dV.
                if (HAS_TAIL && j + B > valid) {
                    s = select(s, float2(-INFINITY), uint2(k, k + 1) >= valid);
                }
                if (HAS_WINDOW) {
                    int2 cols = int2(k, k + 1);
                    s = select(s, float2(-INFINITY),
                               (cols < int(r) - before) | (cols > int(r) + after));
                } else if (causal && j == diagonal) {
                    uint2 cols = uint2(k, k + 1);
                    s = select(s, float2(-INFINITY), KV ? cols < r : cols > r);
                }
                pair_of(p[l]) = s;
                if (!KV) peak = max(peak, max(s.x, s.y));
            }
            if (!KV) {
                // Online softmax. Keep both weighted dP*K and weighted K
                // so the row correction can be applied after the last tile.
                peak = row_max(peak);
                float keep = exp(m - peak);
                sums *= keep;
                m = peak;
                #pragma unroll
                for (uint t = 0; t < tiles; ++t) {
                    pair_of(acc[t]) *= keep;
                    pair_of(aux[t]) *= keep;
                }
            }
            #pragma unroll
            for (uint l = 0; l < blocks; ++l) {
                float2 s = pair_of(p[l]);
                float2 dp = pair_of(ds[l]);
                float2 w, dw;
                if (KV) {
                    uint k = j + l * 8 + col(lane);
                    device const float4* rows = stats + ulong(h) * n;
                    float4 u = rows[k], v = rows[k + 1];
                    w = exp(s - float2(u.x, v.x)) * float2(u.y, v.y);
                    dw = w * (dp - float2(u.z, v.z));
                } else {
                    w = exp(s - peak);
                    dw = w * dp;
                    sums += float2(w.x + w.y, dw.x + dw.y);
                }
                pair_of(p[l]) = w;
                pair_of(ds[l]) = dw;
            }
            #pragma unroll
            for (uint t = 0; t < tiles; ++t) {
                #pragma unroll
                for (uint l = 0; l < blocks; ++l) {
                    InputTile keys, values;
                    uint offset = (j + l * 8) * D + t * step;
                    simdgroup_load(keys, lhs + offset, stride);
                    if (KV) simdgroup_load(values, rhs + offset, stride);
                    simdgroup_multiply_accumulate(acc[t], ds[l], keys, acc[t]);
                    if (KV)
                        simdgroup_multiply_accumulate(aux[t], p[l], values, aux[t]);
                    else
                        simdgroup_multiply_accumulate(aux[t], p[l], keys, aux[t]);
                }
            }
        }
    }
    float inv = 1, delta = 0;
    if (!KV) {
        float2 total = row_sum(sums);
        // Fully masked queries (e.g. a causal prefix with Q longer than
        // KV) have zero probability mass and contribute no gradients.
        inv = HAS_WINDOW && total.x == 0.0f ? 0.0f : 1.0f / total.x;
        delta = total.y * inv;
        if (col(lane) == 0)
            stats[r] = float4(m, inv, delta, 0);
    }
    #pragma unroll
    for (uint t = 0; t < tiles; ++t) {
        ulong offset = (head + base) * D + t * 8;
        if (KV) simdgroup_store(aux[t], dy + offset, D);
        else pair_of(acc[t]) -= delta * pair_of(aux[t]);
        // One key or a zero-radius window gives constant softmax weights.
        // Preserve exact zeros in dQ and dK.
        if ((HAS_TAIL && lengths.y == 1) || (HAS_WINDOW && before + after == 0))
            pair_of(acc[t]) = float2(0);
        else pair_of(acc[t]) *= scale * inv;
        simdgroup_store(acc[t], dx + offset, D);
    }
}

kernel void dense_backward(device const INPUT_TYPE* q [[buffer(0)]],
                           device const INPUT_TYPE* k [[buffer(1)]],
                           device const INPUT_TYPE* v [[buffer(2)]],
                           device const INPUT_TYPE* dout [[buffer(3)]],
                           device float* dq [[buffer(4)]],
                           device float* dk [[buffer(5)]],
                           device float* dv [[buffer(6)]],
                           device float4* stats [[buffer(7)]],
                           constant long* args [[buffer(8)]],
                           constant float& scale [[buffer(9)]],
                           uint2 tid [[thread_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    uint2 group = uint2(tid.x / 32, tid.y);
    const uint2 strides = uint2(args[0], args[1]);
    const uint2 lengths = uint2(args[2], args[3]);
    const bool causal = args[4];
    const uint heads_per_kv = args[6];
    const int2 window = int2(args[7], args[8]);
    if (args[5])
        backward<true>(k, v, q, dout, dk, dv, stats, strides, lengths,
                       causal, scale, heads_per_kv, group, lane, window);
    else
        backward<false>(q, dout, k, v, dq, dv, stats, strides, lengths,
                        causal, scale, heads_per_kv, group, lane, window);
}
"""


def _block_rows(dim):
    # Keep the same streaming width on partial tiles as on aligned sequences.
    return 64 if dim == 128 else 32


def _kernel(dtype, dim, length, kv_length, windowed):
    block_rows = _block_rows(dim)
    pq, pk = padded_length(length, block_rows), padded_length(kv_length, block_rows)
    return _compile_kernel(dtype, dim, block_rows, pq != length or pk != kv_length, windowed)


@functools.lru_cache(maxsize=16)
def _compile_kernel(dtype, dim, block_rows, has_tail, windowed):
    return compile_kernel(_SOURCE, "dense_backward", dtype, dim, block_rows, has_tail, windowed)


def _pack(t, padded):
    """Give every SIMD load a full tile, including the final partial block."""
    if t.shape[-1] == 128:
        return pack_tiles(t, padded)
    x = t.transpose(1, 2)
    if padded != x.shape[2]:
        return torch.nn.functional.pad(x, (0, 0, 0, padded - x.shape[2])).contiguous()
    x = x.contiguous()
    return x.clone() if x.storage_offset() else x


def use_by_default(length, kv_length, dim, bounds):
    left, right, windowed = bounds
    diagonal_causal = right == 0 and length == kv_length
    # Wide windows use the dense thresholds. Narrow windows skip enough
    # blocks to benefit at shorter lengths (see BENCHMARKS.md).
    shorter = min(length, kv_length)
    if windowed and left + right + 1 <= shorter // 2:
        return shorter >= 1024
    if length != kv_length:
        # With a long causal prefix the 128-wide kernel can skip at least
        # half of the query rows, even without a local window.
        causal_prefix = right == 0 and length >= 2 * kv_length
        return shorter >= 2048 and (dim == 64 or causal_prefix)
    return length >= 2048 if diagonal_causal else dim == 64 and length >= 4096


@torch.no_grad()
def dense_backward(
    dout, q, k, v, *, causal, softmax_scale, window_size=(None, None), grouped=False
):
    """Return fp32 gradients in BSHD order, or None to use the torch path."""
    batch, length, heads, dim = q.shape
    kv_length, kv_heads = k.shape[1:3]
    block_rows = _block_rows(dim)
    pq, pk = padded_length(length, block_rows), padded_length(kv_length, block_rows)
    bounds = window_bounds(length, kv_length, causal, window_size)
    left, right, windowed = bounds
    diagonal_causal = right == 0 and length == kv_length
    # Mixed groups have already passed the whole-batch policy in metal_varlen.
    mode = os.getenv("FLASH_ATTENTION_MPS_METAL_BACKWARD", "auto")
    if (
        mode == "0"
        or (mode != "1" and not grouped and not use_by_default(length, kv_length, dim, bounds))
        or q.device.type != "mps"
        or q.dtype not in (torch.float16, torch.bfloat16)
        or dim not in (64, 128)
        or not batch
        or not heads
        or not kv_heads
        or heads % kv_heads
        or k.shape != (batch, kv_length, kv_heads, dim)
        or v.shape != k.shape
        or dout.shape != q.shape
        or not length
        or not kv_length
        or max(pq, pk) > (2**32 - 1) // dim
        or any(t.dtype != q.dtype or t.device != q.device for t in (k, v, dout))
    ):
        return None
    kernel = _kernel(q.dtype, dim, length, kv_length, windowed)
    if kernel is None:
        return None
    inputs = [_pack(q, pq), _pack(k, pk), _pack(v, pk), _pack(dout, pq)]
    outputs = [
        torch.empty((batch, h, rows, dim), dtype=torch.float32, device=q.device)
        for h, rows in ((heads, pq), (kv_heads, pk), (kv_heads, pk))
    ]
    stats = torch.empty((batch, heads, pq, 4), device=q.device, dtype=torch.float32)
    # Translate i + shift - left <= j <= i + shift + right into signed
    # offsets around i. Swapping the offsets gives the transposed mask.
    shift = kv_length - length
    for kv, (rows, output_heads) in enumerate(((pq, heads), (pk, kv_heads))):
        kernel(
            *inputs,
            *outputs,
            stats,
            [
                pq,
                pk,
                length,
                kv_length,
                int(diagonal_causal),
                kv,
                heads // kv_heads,
                left - shift,
                right + shift,
            ],
            float(softmax_scale if softmax_scale is not None else dim**-0.5),
            threads=(rows // 8 * 32, batch * output_heads),
            group_size=(128, 1),
        )
    if pq != length or pk != kv_length:
        outputs = [x[:, :, :rows] for x, rows in zip(outputs, (length, kv_length, kv_length))]
    return tuple(x.transpose(1, 2) for x in outputs)
