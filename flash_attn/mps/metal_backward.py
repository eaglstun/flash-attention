"""Tiled FA2 backward for dense, equal-length multi-head attention on MPS.

The dQ dispatch streams K/V and accumulates unnormalized softmax weights
w = exp(score - row_max). With Z = sum(w) and dP = dout @ V.T, it computes
delta = sum(w * dP) / Z and dQ = scale * ((w * dP) @ K - delta * (w @ K)) / Z.
Only (row_max, 1/Z, delta) survive per query. The dK/dV dispatch streams
Q/dout and uses these statistics to reconstruct P and dS = P * (dP - delta).
Neither dispatch needs the forward LSE or a sequence-by-sequence buffer.
"""

import functools
import os

import torch


_SOURCE = r"""
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

using InputTile = simdgroup_matrix<INPUT_TYPE, 8, 8>;
using Tile = simdgroup_float8x8;
constant uint D = 64;
constant uint B = 32;

// Each lane owns two adjacent columns in an 8x8 fragment. Check this
// layout once on the actual device before relying on it for reductions.
inline uint row(uint lane) { return ((lane >> 1) & 3) | ((lane >> 2) & 4); }
inline uint col(uint lane) { return (lane & 1) * 2 + ((lane >> 1) & 4); }
inline thread float2& pair_of(thread Tile& a) {
    return reinterpret_cast<thread float2&>(a.thread_elements());
}

kernel void check_layout(device float* dst [[buffer(0)]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint width [[threads_per_simdgroup]]) {
    if (width != 32) return;
    Tile a;
    pair_of(a) = float2(0, 1) + float(8 * row(lane) + col(lane));
    simdgroup_store(a, dst, 8);
}

inline float row_max(float x) {
    x = max(x, simd_shuffle_xor(x, 1));
    return max(x, simd_shuffle_xor(x, 8));
}
inline float2 row_sum(float2 x) {
    x += simd_shuffle_xor(x, 1);
    return x + simd_shuffle_xor(x, 8);
}

// One SIMD group owns 8 rows of dQ or of (dK, dV). KV evaluates
// transposed tiles so all three gradients have a single writer.
// (a,b) stay in registers and (c,e) stream through in 32-row blocks.
// dQ uses (Q,dout) and (K,V). dK/dV swap the two pairs.
template<bool KV>
inline void backward(device const INPUT_TYPE* a, device const INPUT_TYPE* b,
                     device const INPUT_TYPE* c, device const INPUT_TYPE* e,
                     device float* dx, device float* dy, device float4* stats,
                     uint n, bool causal, float scale, uint2 group, uint lane) {
    const uint base = group.x * 8;
    const uint diagonal = base / B * B;
    const ulong head = ulong(group.y) * n;
    a += (head + base) * D;
    b += (head + base) * D;
    c += head * D;
    e += head * D;
    stats += head;
    InputTile x[8], y[8];
    Tile acc[8], aux[8];
    float m = -INFINITY;
    float2 sums = 0;
    #pragma unroll
    for (uint t = 0; t < 8; ++t) {
        simdgroup_load(x[t], a + t * 8, D);
        simdgroup_load(y[t], b + t * 8, D);
        acc[t] = Tile(0.0f);
        aux[t] = Tile(0.0f);
    }
    const uint r = base + row(lane);
    const uint end = causal && !KV ? diagonal + B : n;
    for (uint j = causal && KV ? diagonal : 0; j < end; j += B) {
        Tile p[4], ds[4];
        #pragma unroll
        for (uint l = 0; l < 4; ++l) {
            p[l] = Tile(0.0f);
            ds[l] = Tile(0.0f);
            #pragma unroll
            for (uint t = 0; t < 8; ++t) {
                InputTile kt, vt;
                const uint offset = (j + l * 8) * D + t * 8;
                simdgroup_load(kt, c + offset, D, ulong2(0), true);
                simdgroup_load(vt, e + offset, D, ulong2(0), true);
                simdgroup_multiply_accumulate(p[l], x[t], kt, p[l]);
                simdgroup_multiply_accumulate(ds[l], y[t], vt, ds[l]);
            }
        }
        float peak = m;
        #pragma unroll
        for (uint l = 0; l < 4; ++l) {
            uint k = j + l * 8 + col(lane);
            float2 s = pair_of(p[l]) * scale;
            if (causal && j == diagonal) {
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
            for (uint t = 0; t < 8; ++t) {
                pair_of(acc[t]) *= keep;
                pair_of(aux[t]) *= keep;
            }
        }
        #pragma unroll
        for (uint l = 0; l < 4; ++l) {
            float2 s = pair_of(p[l]);
            float2 dp = pair_of(ds[l]);
            float2 w, dw;
            if (KV) {
                uint k = j + l * 8 + col(lane);
                float4 u = stats[k], v = stats[k + 1];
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
        for (uint t = 0; t < 8; ++t) {
            #pragma unroll
            for (uint l = 0; l < 4; ++l) {
                InputTile keys, values;
                uint offset = (j + l * 8) * D + t * 8;
                simdgroup_load(keys, c + offset, D);
                if (KV) simdgroup_load(values, e + offset, D);
                simdgroup_multiply_accumulate(acc[t], ds[l], keys, acc[t]);
                if (KV)
                    simdgroup_multiply_accumulate(aux[t], p[l], values, aux[t]);
                else
                    simdgroup_multiply_accumulate(aux[t], p[l], keys, aux[t]);
            }
        }
    }
    float inv = 1, delta = 0;
    if (!KV) {
        float2 total = row_sum(sums);
        inv = 1.0f / total.x;
        delta = total.y * inv;
        if (col(lane) == 0)
            stats[r] = float4(m, inv, delta, 0);
    }
    #pragma unroll
    for (uint t = 0; t < 8; ++t) {
        ulong offset = (head + base) * D + t * 8;
        if (KV) simdgroup_store(aux[t], dy + offset, D);
        else pair_of(acc[t]) -= delta * pair_of(aux[t]);
        pair_of(acc[t]) *= scale * inv;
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
    if (args[2])
        backward<true>(k, v, q, dout, dk, dv, stats, args[0], args[1], scale, group, lane);
    else
        backward<false>(q, dout, k, v, dq, dv, stats, args[0], args[1], scale, group, lane);
}
"""


@functools.lru_cache(maxsize=2)
def _kernel(dtype):
    if not hasattr(torch.mps, "compile_shader"):
        return None
    try:
        lib = torch.mps.compile_shader(
            _SOURCE.replace("INPUT_TYPE", "half" if dtype == torch.float16 else "bfloat")
        )
        # Resolve both pipelines now. Some devices accept the source but
        # cannot create a pipeline for a particular matrix type.
        kernel = lib.dense_backward
        check = lib.check_layout
    except (SyntaxError, RuntimeError):
        return None
    probe = torch.full((64,), -1.0, device="mps", dtype=torch.float32)
    check(probe, threads=32, group_size=32)
    if torch.equal(probe.cpu(), torch.arange(64, device="cpu", dtype=torch.float32)):
        return kernel
    return None


@torch.no_grad()
def dense_backward(dout, q, k, v, *, causal, softmax_scale):
    """Return fp32 gradients in BSHD order, or None to use the torch path."""
    batch, length, heads, dim = q.shape
    # Noncausal SDPA stays competitive longer. Above these cutoffs the
    # main advantage is bounded temporary storage (see BENCHMARKS.md).
    min_length = 2048 if causal else 4096
    mode = os.getenv("FLASH_ATTENTION_MPS_METAL_BACKWARD", "auto")
    if (
        mode == "0"
        or (mode != "1" and length < min_length)
        or q.device.type != "mps"
        or q.dtype not in (torch.float16, torch.bfloat16)
        or dim != 64
        or not batch
        or not heads
        or not length
        or length % 32
        or length > (2**32 - 1) // 64
        or any(
            t.shape != q.shape or t.dtype != q.dtype or t.device != q.device for t in (k, v, dout)
        )
    ):
        return None
    kernel = _kernel(q.dtype)
    if kernel is None:
        return None
    # Keep packed views and nonzero storage offsets out of the shader ABI.
    inputs = [t.transpose(1, 2).contiguous() for t in (q, k, v, dout)]
    inputs = [t.clone() if t.storage_offset() else t for t in inputs]
    outputs = [torch.empty_like(t, dtype=torch.float32) for t in inputs[:3]]
    stats = torch.empty((batch, heads, length, 4), device=q.device, dtype=torch.float32)
    # Four SIMD groups per threadgroup, each responsible for eight rows.
    for kv in (0, 1):
        kernel(
            *inputs,
            *outputs,
            stats,
            [length, int(causal), kv],
            float(softmax_scale if softmax_scale is not None else dim**-0.5),
            threads=(length // 8 * 32, batch * heads),
            group_size=(128, 1),
        )
    return tuple(x.transpose(1, 2) for x in outputs)
