"""Time the public FA2 MPS backward and training step separately.

Run from the repository root with PYTHONPATH=. python benchmarks/mps/bench_backward.py
Use the same script and environment in both checkouts when comparing commits.
"""

import argparse

import torch

from common import TorchMemHighWater, median_iqr, time_op
from flash_attn import flash_attn_func


def benchmark(batch, length, dtype, iters, *, causal, window_size=(-1, -1)):
    torch.manual_seed(97)
    inputs = [
        torch.randn(batch, length, 8, 64, device="mps", dtype=dtype, requires_grad=True)
        for _ in range(3)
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
            f"{label:8} {batch}x{length} causal={causal} window={window_size} "
            f"median={median * 1e3:.2f} ms IQR={iqr * 1e3:.2f} ms "
            f"sampled extra={mem.peak_extra / 2**20:.0f} MiB",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--bf16", action="store_true")
    args = parser.parse_args()
    dtype = torch.bfloat16 if args.bf16 else torch.float16
    print(f"PyTorch {torch.__version__}, {dtype}, h=8, d=64")
    for batch, length in [(2, 1024), (2, 2048), (1, 4096)]:
        benchmark(batch, length, dtype, args.iters, causal=True)
    benchmark(1, 4096, dtype, args.iters, causal=True, window_size=(256, 0))
    benchmark(2, 2048, dtype, args.iters, causal=False)
