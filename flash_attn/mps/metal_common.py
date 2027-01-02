"""Shared SIMD matrix layout, compiler probe and mask geometry for FA2 Metal."""

import torch


_HEADER = r"""
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

using InputTile = simdgroup_matrix<INPUT_TYPE, 8, 8>;
using Tile = simdgroup_float8x8;
constant uint D = HEAD_DIM;
constant uint B = BLOCK_ROWS;

// Each lane owns two adjacent columns in an 8x8 fragment. Check this
// layout once on the actual device before relying on it for reductions.
inline uint row(uint lane) { return ((lane >> 1) & 3) | ((lane >> 2) & 4); }
inline uint col(uint lane) { return (lane & 1) * 2 + ((lane >> 1) & 4); }
inline thread float2& pair_of(thread Tile& a) {
    return reinterpret_cast<thread float2&>(a.thread_elements());
}

// Each packed fragment is guarded independently. Round down to just
// eight rows so a narrow window skips fully masked leading fragments.
// Dense loads rely on padding through the end of a complete B-row block.
inline uint window_start(uint base, int before) {
#ifdef VARLEN
    constexpr uint alignment = 8;
#else
    constexpr uint alignment = B;
#endif
    return uint(max(0, int(base) - before)) / alignment * alignment;
}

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

kernel void check_layout(device float* dst [[buffer(0)]],
#ifdef VARLEN
                         device INPUT_TYPE* tail [[buffer(1)]],
#endif
                         uint lane [[thread_index_in_simdgroup]],
                         uint width [[threads_per_simdgroup]]) {
    if (width != 32) return;
    Tile a;
    pair_of(a) = float2(0, 1) + float(8 * row(lane) + col(lane));
    simdgroup_store(a, dst, 8);
#ifdef VARLEN
    // Guard direct lane access in the low-precision tail loads as well.
    InputTile b;
    b.thread_elements()[0] = INPUT_TYPE(8 * row(lane) + col(lane));
    b.thread_elements()[1] = INPUT_TYPE(8 * row(lane) + col(lane) + 1);
    simdgroup_store(b, tail, 8);
#endif
}

inline float row_max(float x) {
    x = max(x, simd_shuffle_xor(x, 1));
    return max(x, simd_shuffle_xor(x, 8));
}
inline float2 row_sum(float2 x) {
    x += simd_shuffle_xor(x, 1);
    return x + simd_shuffle_xor(x, 8);
}

"""


def padded_length(length, multiple=32):
    # By default, four SIMD groups of eight rows form a threadgroup.
    return (length + multiple - 1) // multiple * multiple


def contiguous_buffer(x):
    x = x.contiguous()
    return x.clone() if x.storage_offset() else x


def packed_offsets(cu_q, cu_k, device):
    offsets_q = contiguous_buffer(cu_q.to(device=device, dtype=torch.int32))
    offsets_k = (
        offsets_q if cu_k is cu_q else contiguous_buffer(cu_k.to(device=device, dtype=torch.int32))
    )
    return offsets_q, offsets_k


def pack_tiles(x, rows):
    """Pack BSHD into contiguous [batch, head, row tile, feature tile, 8, 8].

    Each SIMD matrix load now touches 64 consecutive elements. The start
    of a group of eight rows is still at row * head_dim within its head.
    """
    if rows != x.shape[1]:
        x = torch.nn.functional.pad(x, (0, 0, 0, 0, 0, rows - x.shape[1]))
    tiles = x.unflatten(1, (-1, 8)).unflatten(-1, (-1, 8))
    return tiles.permute(0, 3, 1, 4, 2, 5).contiguous()


def window_bounds(length, kv_length, causal, window_size):
    """Clamp radii around i + kv_length - length, using logical lengths."""

    def radius(value, maximum):
        if value is None:
            return maximum
        value = int(value)
        return maximum if value < 0 else min(value, maximum)

    # The last query aligns with the last key. The first query can be
    # before key zero, so an unbounded right side needs length - 1.
    left = radius(window_size[0], kv_length - 1)
    right = 0 if causal else radius(window_size[1], length - 1)
    # Only square causal attention can use the diagonal-only mask.
    diagonal = length == kv_length and right == 0
    windowed = left < kv_length - 1 or (right < length - 1 and not diagonal)
    return left, right, windowed


def narrow_packed_window(max_q, max_k, bounds):
    """Check the window span against the smaller of the two packed length maxima."""
    left, right, windowed = bounds
    return max(max_q, max_k) > 256 and windowed and left + right + 1 <= min(max_q, max_k) // 4


def compile_kernel(source, name, dtype, dim, block_rows, has_tail, windowed, *, varlen=False):
    """Compile a specialized kernel and verify the device's lane layout before use."""
    if not hasattr(torch.mps, "compile_shader"):
        return None
    try:
        # Specialize both the row stride and fragment counts at compile time.
        input_type = "half" if dtype == torch.float16 else "bfloat"
        prefix = "#define VARLEN 1\n" if varlen else ""
        source = (
            (prefix + _HEADER + source)
            .replace("INPUT_TYPE", input_type)
            .replace("HEAD_DIM", str(dim))
            .replace("BLOCK_ROWS", str(block_rows))
            .replace("HAS_TAIL", "true" if has_tail else "false")
            .replace("HAS_WINDOW", "true" if windowed else "false")
        )
        lib = torch.mps.compile_shader(source)
        # Resolve both pipelines now. Some devices accept the source but
        # cannot create a pipeline for a particular matrix type.
        kernel = getattr(lib, name)
        check = lib.check_layout
    except (SyntaxError, RuntimeError):
        return None
    probe = torch.full((64,), -1.0, device="mps", dtype=torch.float32)
    probes = [probe, probe.to(dtype)] if varlen else [probe]
    check(*probes, threads=32, group_size=32)
    expected = torch.arange(64, device="cpu", dtype=torch.float32)
    return kernel if all(torch.equal(x.cpu(), expected) for x in probes) else None
