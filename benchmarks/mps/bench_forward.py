"""Compare public FA2 forward on MPS with Metal disabled and forced.

Run from the repository root with PYTHONPATH=. python benchmarks/mps/bench_forward.py
"""

import argparse
import os

import torch
from common import TorchMemHighWater, median_iqr, time_op

from flash_attn import flash_attn_func
from flash_attn.mps import metal_forward

MODE = "FLASH_ATTENTION_MPS_METAL_FORWARD"


@torch.no_grad()
def benchmark(nq, nk, dim, kv_heads, dtype, causal, window, lse, iters, metal_first):
    torch.manual_seed(47)
    inputs = [
        torch.randn(1, n, h, dim, device="mps", dtype=dtype)
        for n, h in ((nq, 8), (nk, kv_heads), (nk, kv_heads))
    ]

    def forward():
        return flash_attn_func(*inputs, causal=causal, window_size=window, return_attn_probs=lse)

    modes = ("1", "0") if metal_first else ("0", "1")
    print(f"Q={nq} KV={nk} h=8 hkv={kv_heads} d={dim} causal={causal} window={window} lse={lse}")
    for mode in modes:
        os.environ[MODE] = mode
        if mode == "1":
            probe = metal_forward.dense_forward(
                *inputs, causal=causal, window_size=window, need_lse=lse, softmax_scale=None
            )
            if probe is None:
                raise RuntimeError("Metal forward unavailable for this configuration")
            del probe
        median, iqr = median_iqr(time_op(forward, iters=iters))
        with TorchMemHighWater() as mem:
            forward()
        name = "Metal" if mode == "1" else "PyTorch"
        print(
            f"{name} {median * 1e3:.3f} ms IQR {iqr * 1e3:.3f} ms sampled extra {mem.peak_extra / 2**20:.1f} MiB",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", type=int, nargs="+", default=[1024, 2048, 4096])
    parser.add_argument("--kv-length", type=int)
    parser.add_argument("--head-dim", type=int, choices=(64, 128), default=64)
    parser.add_argument("--kv-heads", type=int, choices=(1, 2, 4, 8), default=2)
    parser.add_argument("--window-size", type=int, nargs=2, default=(-1, -1))
    parser.add_argument("--causal", action="store_true")
    parser.add_argument("--lse", action="store_true")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--iters", type=int, default=7)
    parser.add_argument("--metal-first", action="store_true")
    args = parser.parse_args()
    if (
        min(args.lengths) < 1
        or (args.kv_length is not None and args.kv_length < 1)
        or args.iters < 1
    ):
        parser.error("Lengths and iteration counts must be positive")
    dtype = torch.bfloat16 if args.bf16 else torch.float16
    print(f"PyTorch {torch.__version__}, {dtype}")
    for nq in args.lengths:
        benchmark(
            nq,
            args.kv_length or nq,
            args.head_dim,
            args.kv_heads,
            dtype,
            args.causal,
            tuple(args.window_size),
            args.lse,
            args.iters,
            args.metal_first,
        )


if __name__ == "__main__":
    main()
