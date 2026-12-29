"""Time the public FA2 MPS backward and training step separately.

Run from the repository root with PYTHONPATH=. python benchmarks/mps/bench_backward.py
Use the same script and environment in both checkouts when comparing commits.
"""

import argparse
import os
from functools import partial

import torch

from common import TorchMemHighWater, median_iqr, time_op
from flash_attn import flash_attn_func


def benchmark(
    batch,
    length,
    dtype,
    iters,
    *,
    causal,
    head_dim=64,
    kv_heads=8,
    kv_length=None,
    window_size=(-1, -1),
):
    torch.manual_seed(97)
    kv_length = length if kv_length is None else kv_length
    inputs = [
        torch.randn(batch, rows, heads, head_dim, device="mps", dtype=dtype, requires_grad=True)
        for rows, heads in ((length, 8), (kv_length, kv_heads), (kv_length, kv_heads))
    ]
    grad = torch.randn_like(inputs[0])

    def forward():
        return flash_attn_func(*inputs, causal=causal, window_size=window_size)

    out = forward()

    def backward():
        return torch.autograd.grad(out, inputs, grad, retain_graph=True)

    def train():
        return torch.autograd.grad(forward(), inputs, grad)

    for actual, expected in zip(backward(), train()):
        torch.testing.assert_close(actual, expected)
    for label, fn in (("backward", backward), ("train", train)):
        median, iqr = median_iqr(time_op(fn, iters=iters))
        with TorchMemHighWater() as mem:
            fn()
        print(
            f"{label:8} {batch}x{length} kv_length={kv_length} causal={causal} window={window_size} "
            f"median={median * 1e3:.2f} ms IQR={iqr * 1e3:.2f} ms "
            f"sampled extra={mem.peak_extra / 2**20:.0f} MiB",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--head-dim", type=int, choices=(64, 128), default=64)
    parser.add_argument("--kv-heads", type=int, choices=(1, 2, 4, 8), default=8)
    parser.add_argument(
        "--lengths",
        nargs="+",
        type=int,
        metavar="N",
        help="Sequence lengths to test with --compare-metal (default 1024 2048 4096)",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        nargs=2,
        metavar=("LEFT", "RIGHT"),
        help="FA2 radii for --compare-metal. The causal run sets RIGHT to zero.",
    )
    parser.add_argument(
        "--kv-length",
        type=int,
        help="Fixed key/value length for --compare-metal (defaults to the query length)",
    )
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument(
        "--compare-metal",
        choices=["baseline-first", "metal-first"],
        help="Time both FA2 backward paths on dense attention in the same process",
    )
    args = parser.parse_args()
    if args.lengths and (not args.compare_metal or min(args.lengths) < 1):
        parser.error("--lengths needs --compare-metal and positive lengths")
    if args.kv_length is not None and (not args.compare_metal or args.kv_length < 1):
        parser.error("--kv-length needs --compare-metal and a positive length")
    if args.window_size and not args.compare_metal:
        parser.error("--window-size needs --compare-metal")
    dtype = torch.bfloat16 if args.bf16 else torch.float16
    print(f"PyTorch {torch.__version__}, {dtype}, h=8, kv={args.kv_heads}, d={args.head_dim}")
    run = partial(benchmark, head_dim=args.head_dim, kv_heads=args.kv_heads)
    if args.compare_metal:
        from flash_attn.mps import metal_backward, metal_common

        modes = ["0", "1"] if args.compare_metal == "baseline-first" else ["1", "0"]
        for length in args.lengths or (1024, 2048, 4096):
            for causal in (True, False):
                left, right = args.window_size or (-1, -1)
                window = (left, 0 if causal and args.window_size else right)
                kv_length = args.kv_length or length
                _, _, windowed = metal_common.window_bounds(length, kv_length, causal, window)
                if (
                    metal_backward._kernel(dtype, args.head_dim, length, kv_length, windowed)
                    is None
                ):
                    parser.error("Metal backward is unavailable on this device or PyTorch build")
                for mode in modes:
                    os.environ["FLASH_ATTENTION_MPS_METAL_BACKWARD"] = mode
                    print("Metal" if mode == "1" else "Baseline", flush=True)
                    run(
                        1,
                        length,
                        dtype,
                        args.iters,
                        causal=causal,
                        kv_length=kv_length,
                        window_size=window,
                    )
        raise SystemExit(0)
    for batch, length in [(2, 1024), (2, 2048), (1, 4096)]:
        run(batch, length, dtype, args.iters, causal=True)
    run(1, 4096, dtype, args.iters, causal=True, window_size=(256, 0))
    run(2, 2048, dtype, args.iters, causal=False)
