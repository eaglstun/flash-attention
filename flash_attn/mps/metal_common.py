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

"""


def padded_length(length, multiple=32):
    # By default, four SIMD groups of eight rows form a threadgroup.
    return (length + multiple - 1) // multiple * multiple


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


def compile_kernel(source, name, dtype, dim, block_rows, has_tail, windowed):
    """Compile a specialized kernel and verify the device's lane layout before use."""
    if not hasattr(torch.mps, "compile_shader"):
        return None
    try:
        # Specialize both the row stride and fragment counts at compile time.
        input_type = "half" if dtype == torch.float16 else "bfloat"
        source = (
            (_HEADER + source)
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
    check(probe, threads=32, group_size=32)
    if torch.equal(probe.cpu(), torch.arange(64, device="cpu", dtype=torch.float32)):
        return kernel
    return None
