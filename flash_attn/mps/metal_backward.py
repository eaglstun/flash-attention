"""Tiled backward for dense and packed self-attention and cross-attention on MPS.

The dQ dispatch streams K/V and accumulates unnormalized softmax weights
w = exp(score - row_max). With Z = sum(w) and dP = dout @ V.T, it computes
delta = sum(w * dP) / Z and dQ = scale * ((w * dP) @ K - delta * (w @ K)) / Z.
Only (row_max, 1/Z, delta) survive per query. The dK/dV dispatch streams
Q/dout and uses these statistics to reconstruct P and dS = P * (dP - delta).
For grouped and multi-query attention, each KV tile accumulates contributions
from all its query heads in fp32 before storing the shared gradients.
For a loss on FA4 log-sum-exp, the first pass subtracts dLSE from the
shared delta. The extra score gradient is P * dLSE, with no change to dV.
Neither dispatch needs the forward LSE or a sequence-by-sequence buffer.
"""

import functools
import os

import torch

from flash_attn.mps.metal_common import (
    compile_kernel,
    contiguous_buffer,
    narrow_packed_window,
    packed_offsets,
    pack_tiles,
    padded_length,
    window_bounds,
)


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
                     uint2 group, uint lane, int2 window, uint2 head_counts, float dlog) {
    const uint base = group.x * 8;
    const uint diagonal = base / B * B;
#ifdef VARLEN
    const uint owned = KV ? lengths.y : lengths.x;
    if (base >= owned) return;
#else
    // Dense stats include padded rows read by the transposed pass.
    const uint owned = KV ? strides.y : strides.x;
#endif
    // x is Q and y is KV. The output side owns rows, the other side streams.
    const uint n = KV ? strides.x : strides.y;
    const uint valid = KV ? lengths.x : lengths.y;
    // Dense batches fold the batch index into the head index.
    const ulong q_head = KV ? ulong(group.y) * heads_per_kv : group.y;
    const ulong kv_head = KV ? group.y : group.y / heads_per_kv;
    stats += q_head * strides.x;
    // A head step counts rows. Narrow packed windows keep interleaved
    // heads, while dense and wide attention store whole heads together.
#ifdef TOKEN_MAJOR
    constexpr ulong owned_step = 1, stream_step = 1;
#else
    const ulong owned_step = KV ? strides.y : strides.x;
    const ulong stream_step = n;
#endif
    const ulong head = group.y * owned_step;
    const ulong owned_row = ulong(KV ? head_counts.y : head_counts.x) * D;
    const ulong stream_row = ulong(KV ? head_counts.x : head_counts.y) * D;
    a += head * D;
    b += head * D;
    // Only dense 128-wide inputs use prepacked tiles.
#if HEAD_DIM == 128 && !defined(VARLEN)
    constexpr uint owned_pitch = 8, stream_pitch = 8, step = 64;
#else
    const ulong owned_pitch = owned_row, stream_pitch = stream_row;
    constexpr uint step = 8;
#endif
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
    const bool constant_weights = (HAS_TAIL && lengths.y == 1)
                               || (HAS_WINDOW && before + after == 0);
    uint begin = causal && KV ? diagonal : 0;
    uint end = causal && !KV ? diagonal + B : n;
    if (HAS_WINDOW) {
        begin = window_start(base, before);
        end = uint(clamp(int(base) + 8 + after, 0, int(valid)));
    }
    const uint streams = KV ? heads_per_kv : 1;
    for (uint h = 0; h < streams; ++h) {
        const ulong start = (KV ? q_head + h : kv_head) * stream_step;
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
                load_fragment(x, a + t * step, base, owned, owned_row, owned_pitch, lane);
                load_fragment(y, b + t * step, base, owned, owned_row, owned_pitch, lane);
                #pragma unroll
                for (uint l = 0; l < blocks; ++l) {
                    InputTile kt, vt;
                    const uint first = j + l * 8;
                    load_fragment<true>(kt, lhs + t * step, first, valid, stream_row, stream_pitch, lane);
                    load_fragment<true>(vt, rhs + t * step, first, valid, stream_row, stream_pitch, lane);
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
#ifdef HAS_DLSE
                // Constant weights give no output contribution to dQ/dK,
                // but the single visible logit still contributes to LSE.
                if (constant_weights) dp = float2(0);
#endif
                float2 w, dw;
                if (KV) {
                    uint k = j + l * 8 + col(lane);
                    device const float4* rows = stats + ulong(h) * n;
#ifdef VARLEN
                    // Stats have no padding between documents. Masked tail
                    // lanes must not consume the next document's normalizer.
                    float4 u = k < valid ? rows[k] : float4(0);
                    float4 v = k + 1 < valid ? rows[k + 1] : float4(0);
#else
                    float4 u = rows[k], v = rows[k + 1];
#endif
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
                    const uint first = j + l * 8;
                    load_fragment(keys, lhs + t * step, first, valid, stream_row, stream_pitch, lane);
                    if (KV) load_fragment(values, rhs + t * step, first, valid, stream_row, stream_pitch, lane);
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
#ifdef HAS_DLSE
        if (inv != 0) delta -= dlog;
#endif
        if (col(lane) == 0 && r < owned)
            stats[r] = float4(m, inv, delta, 0);
    }
    #pragma unroll
    for (uint t = 0; t < tiles; ++t) {
        ulong offset = head * D + base * owned_row + t * 8;
        if (!KV) pair_of(acc[t]) -= delta * pair_of(aux[t]);
        pair_of(acc[t]) *= scale * inv;
#ifndef HAS_DLSE
        if (constant_weights) pair_of(acc[t]) = float2(0);
#endif
#ifdef VARLEN
        if (base + 8 > owned) {
            if (r < owned) {
                offset += row(lane) * owned_row + col(lane);
                dx[offset] = pair_of(acc[t]).x;
                dx[offset + 1] = pair_of(acc[t]).y;
                if (KV) {
                    dy[offset] = pair_of(aux[t]).x;
                    dy[offset + 1] = pair_of(aux[t]).y;
                }
            }
            continue;
        }
#endif
        if (KV) simdgroup_store(aux[t], dy + offset, owned_row);
        simdgroup_store(acc[t], dx + offset, owned_row);
    }
}

kernel void BACKWARD_NAME(device const INPUT_TYPE* q [[buffer(0)]],
                           device const INPUT_TYPE* k [[buffer(1)]],
                           device const INPUT_TYPE* v [[buffer(2)]],
                           device const INPUT_TYPE* dout [[buffer(3)]],
                           device float* dq [[buffer(4)]],
                           device float* dk [[buffer(5)]],
                           device float* dv [[buffer(6)]],
                           device float4* stats [[buffer(7)]],
                           constant long* args [[buffer(8)]],
                           constant float& scale [[buffer(9)]],
#ifdef VARLEN
                           device const int* cu_q [[buffer(10)]],
                           device const int* cu_k [[buffer(11)]],
#endif
#ifdef HAS_DLSE
                           device const float* dlse [[buffer(12)]],
#endif
                           uint2 tid [[thread_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    uint2 group = uint2(tid.x / 32, tid.y);
    const uint2 strides = uint2(args[0], args[1]);
#ifdef TOKEN_MAJOR
    const uint2 head_counts = uint2(args[2], args[3]);
#else
    const uint2 head_counts = uint2(1);
#endif
#ifdef VARLEN
    const uint hq = args[2], hk = args[3];
    const uint heads_per_kv = hq / hk;
    const uint heads = args[5] ? hk : hq;
    const uint batch = tid.y / heads;
    group.y = tid.y % heads;
    const uint qs = cu_q[batch], ks = cu_k[batch];
    const uint2 lengths = uint2(cu_q[batch + 1] - qs, cu_k[batch + 1] - ks);
    const ulong qi = ulong(qs) * head_counts.x * D;
    const ulong ki = ulong(ks) * head_counts.y * D;
    q += qi;
    dout += qi;
    dq += qi;
    stats += qs;
    k += ki;
    v += ki;
    dk += ki;
    dv += ki;
    const int shift = int(lengths.y) - int(lengths.x);
    const int2 window = int2(min(int(args[4]), int(lengths.y) - 1) - shift,
                             min(int(args[6]), int(lengths.x) - 1) + shift);
    // The signed window handles square causal and rectangular masks.
    const bool causal = false;
#else
    const uint2 lengths = uint2(args[2], args[3]);
    const bool causal = args[4];
    const uint heads_per_kv = args[6];
    const int2 window = int2(args[7], args[8]);
#endif
    float dlog = 0;
#ifdef HAS_DLSE
    // Packed LSE is [query head, total queries]. The second pass
    // consumes the adjusted delta from stats and never reads dLSE.
    const uint r = group.x * 8 + row(lane);
    if (!args[5] && r < lengths.x)
        dlog = dlse[ulong(group.y) * strides.x + qs + r];
#endif
    if (args[5])
        backward<true>(k, v, q, dout, dk, dv, stats, strides, lengths,
                       causal, scale, heads_per_kv, group, lane, window, head_counts, dlog);
    else
        backward<false>(q, dout, k, v, dq, dv, stats, strides, lengths,
                        causal, scale, heads_per_kv, group, lane, window, head_counts, dlog);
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
    source = _SOURCE.replace("BACKWARD_NAME", "dense_backward")
    return compile_kernel(source, "dense_backward", dtype, dim, block_rows, has_tail, windowed)


@functools.lru_cache(maxsize=16)
def _varlen_kernel(dtype, dim, narrow, has_dlse=False):
    source = _SOURCE.replace("BACKWARD_NAME", "varlen_backward")
    if has_dlse:
        source = "#define HAS_DLSE 1\n" + source
    if narrow:
        source = "#define TOKEN_MAJOR 1\n" + source
    # Smaller blocks reduce masked work and the live score tiles at D=128.
    rows = 32 if narrow else _block_rows(dim)
    return compile_kernel(source, "varlen_backward", dtype, dim, rows, True, True, varlen=True)


def _pack(t, padded):
    """Give every SIMD load a full tile, including the final partial block."""
    if t.shape[-1] == 128:
        return pack_tiles(t, padded)
    x = t.transpose(1, 2)
    if padded != x.shape[2]:
        return torch.nn.functional.pad(x, (0, 0, 0, padded - x.shape[2])).contiguous()
    return contiguous_buffer(x)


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


def varlen_backward(
    dout, q, k, v, cu_q, cu_k, max_q, max_k, *, causal, softmax_scale, window_size, dlse=None
):
    """Compute packed fp32 gradients in two dispatches for a validated layout."""
    total_q, heads, dim = q.shape
    total_k, kv_heads, _ = k.shape
    batch = cu_q.numel() - 1
    if (
        not heads
        or not kv_heads
        or heads % kv_heads
        or k.size(-1) != dim
        or dout.shape != q.shape
        or any(t.dtype != q.dtype or t.device != q.device for t in (k, v, dout))
        or max(total_q, total_k) > 2**31 - 1
        or max(max_q, max_k) > (2**32 - 1) // dim
    ):
        return None
    bounds = window_bounds(max_q, max_k, causal, window_size)
    left, right, _ = bounds
    narrow = narrow_packed_window(max_q, max_k, bounds)
    if dlse is not None:
        if dlse.shape != (heads, total_q) or dlse.device != q.device or dlse.dtype != torch.float32:
            return None
        kernel = _varlen_kernel(q.dtype, dim, narrow, True)
    else:
        kernel = _varlen_kernel(q.dtype, dim, narrow)
    if kernel is None:
        return None
    metadata = packed_offsets(cu_q, cu_k, q.device)
    if dlse is not None:
        metadata = (*metadata, contiguous_buffer(dlse))
    # Narrow windows have fewer reads to amortize a transpose. Keep FA2
    # order there and reuse contiguous inputs, including the upstream gradient.
    inputs = [contiguous_buffer(t if narrow else t.transpose(0, 1)) for t in (q, k, v, dout)]
    outputs = [torch.empty_like(t, dtype=torch.float32) for t in inputs[:3]]
    stats = q.new_empty((heads, total_q, 4), dtype=torch.float32)
    for kv, (rows, h) in enumerate(((max_q, heads), (max_k, kv_heads))):
        kernel(
            *inputs,
            *outputs,
            stats,
            [total_q, total_k, heads, kv_heads, left, kv, right],
            float(softmax_scale if softmax_scale is not None else dim**-0.5),
            *metadata,
            threads=(padded_length(rows) // 8 * 32, batch * h),
            group_size=(128, 1),
        )
    return tuple(outputs) if narrow else tuple(x.transpose(0, 1) for x in outputs)
