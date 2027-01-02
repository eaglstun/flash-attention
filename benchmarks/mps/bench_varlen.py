"""The (formerly) pathological paths: varlen and kvcache decode, quantified
against raw batched-SDPA upper bounds.

Phase 1 shipped these as per-sequence/per-batch Python loops; Phase 3a
batched them (docs/apple_silicon/BENCHMARKS.md). This script measures the
public entry points (whatever strategy the driver picks) against the same
alternatives as the Phase 2 survey, so before/after is apples-to-apples.

Usage:
    PYTHONPATH=. python benchmarks/mps/bench_varlen.py           # main table
    PYTHONPATH=. python benchmarks/mps/bench_varlen.py --skew    # heuristic sweep
    PYTHONPATH=. python benchmarks/mps/bench_varlen.py --uniform # packed FA2 training
    PYTHONPATH=. python benchmarks/mps/bench_varlen.py --uniform --auto-first
    PYTHONPATH=. python benchmarks/mps/bench_varlen.py --mixed  # grouped and irregular FA2
    PYTHONPATH=. python benchmarks/mps/bench_varlen.py --native # packed forward, add --auto-first to reverse
    PYTHONPATH=. python benchmarks/mps/bench_varlen.py --native-backward # packed training
    PYTHONPATH=. python benchmarks/mps/bench_varlen.py --long # longer packed training
    PYTHONPATH=. python benchmarks/mps/bench_varlen.py --fa4  # packed FA4, including LSE gradients
"""

import os
import sys
from unittest.mock import patch

import torch
import torch.nn.functional as F

sys.path.insert(0, "benchmarks/mps")
from common import median_iqr, sync, time_op  # noqa: E402

from flash_attn import flash_attn_func, flash_attn_varlen_func, flash_attn_with_kvcache  # noqa: E402
from flash_attn.mps.varlen import mps_flash_attn_varlen  # noqa: E402


def bench(label, fn, **kw):
    torch.mps.empty_cache()  # keep one case's transients from starving the next
    times = time_op(fn, **kw)
    med, iqr = median_iqr(times)
    print(f"  {label:56s} {med * 1e3:9.2f} ms (iqr {iqr * 1e3:.2f}, n={len(times)})")
    return med


def varlen_bench():
    torch.manual_seed(0)
    nseq, hq, hk, hd = 32, 8, 8, 64
    lens = torch.randint(64, 1025, (nseq,))
    total = int(lens.sum())
    max_len = int(lens.max())
    cu = torch.zeros(nseq + 1, dtype=torch.int32)
    cu[1:] = lens.cumsum(0)
    cu_mps = cu.to("mps")
    print(
        f"\n== varlen: {nseq} packed seqs, lens 64..1024 (total={total}, max={max_len}), "
        f"h{hq} d{hd} fp16 causal =="
    )
    q = torch.randn(
        total, hq, hd, device="mps", dtype=torch.float16, requires_grad=True
    )
    k = torch.randn(
        total, hk, hd, device="mps", dtype=torch.float16, requires_grad=True
    )
    v = torch.randn(
        total, hk, hd, device="mps", dtype=torch.float16, requires_grad=True
    )
    dout = torch.randn_like(q)

    def varlen_fwd():
        with torch.no_grad():
            flash_attn_varlen_func(
                q, k, v, cu_mps, cu_mps, max_len, max_len, causal=True
            )

    bench("flash_attn_varlen_func fwd (auto strategy)", varlen_fwd, budget_s=20)

    def varlen_fwd_bwd():
        q.grad = k.grad = v.grad = None
        out = flash_attn_varlen_func(
            q, k, v, cu_mps, cu_mps, max_len, max_len, causal=True
        )
        out.backward(dout)

    bench(
        "flash_attn_varlen_func fwd+bwd (auto strategy)",
        varlen_fwd_bwd,
        warmup=2,
        iters=5,
        budget_s=60,
    )

    def varlen_fwd_nolse():
        with torch.no_grad():
            mps_flash_attn_varlen(
                q,
                k,
                v,
                cu_seqlens_q=cu_mps,
                cu_seqlens_k=cu_mps,
                causal=True,
                return_lse=False,
            )

    bench(
        "varlen driver fwd, no lse (FA4 return_lse=False)",
        varlen_fwd_nolse,
        budget_s=20,
    )

    # padded-dense alternatives (upper bound on wasted FLOPs, one launch)
    qp = torch.zeros(nseq, max_len, hq, hd, device="mps", dtype=torch.float16)
    kp = torch.zeros(nseq, max_len, hk, hd, device="mps", dtype=torch.float16)
    vp = torch.zeros(nseq, max_len, hk, hd, device="mps", dtype=torch.float16)
    with torch.no_grad():
        for i in range(nseq):
            s0, s1 = int(cu[i]), int(cu[i + 1])
            qp[i, : s1 - s0] = q[s0:s1]
            kp[i, : s1 - s0] = k[s0:s1]
            vp[i, : s1 - s0] = v[s0:s1]
    qp.requires_grad_(), kp.requires_grad_(), vp.requires_grad_()
    doutp = torch.randn_like(qp)

    def padded_core_fwd():
        with torch.no_grad():
            flash_attn_func(qp, kp, vp, causal=True)

    bench(
        "padded dense core fwd (1 launch, wasted pad FLOPs)",
        padded_core_fwd,
        budget_s=20,
    )

    def padded_sdpa_fwd():
        with torch.no_grad():
            F.scaled_dot_product_attention(
                qp.transpose(1, 2),
                kp.transpose(1, 2),
                vp.transpose(1, 2),
                is_causal=True,
            )

    bench("padded dense torch-SDPA fwd", padded_sdpa_fwd, budget_s=20)

    def padded_sdpa_fwd_bwd():
        qp.grad = kp.grad = vp.grad = None
        o = F.scaled_dot_product_attention(
            qp.transpose(1, 2), kp.transpose(1, 2), vp.transpose(1, 2), is_causal=True
        ).transpose(1, 2)
        o.backward(doutp)

    bench("padded dense torch-SDPA fwd+bwd", padded_sdpa_fwd_bwd, budget_s=20)


def decode_bench():
    torch.manual_seed(0)
    b, cache_len, hq, hk, hd = 32, 4096, 8, 2, 128
    print(f"\n== kvcache decode: b={b} sq=1 cache={cache_len} h{hq}/{hk} d{hd} fp16 ==")
    q = torch.randn(b, 1, hq, hd, device="mps", dtype=torch.float16)
    kc = torch.randn(b, cache_len, hk, hd, device="mps", dtype=torch.float16)
    vc = torch.randn(b, cache_len, hk, hd, device="mps", dtype=torch.float16)
    cache_seqlens = torch.full((b,), cache_len, dtype=torch.int32, device="mps")

    def kvcache():
        flash_attn_with_kvcache(q, kc, vc, cache_seqlens=cache_seqlens, causal=True)

    bench("flash_attn_with_kvcache (batched)", kvcache, budget_s=20)

    def sdpa_decode():
        with torch.no_grad():
            F.scaled_dot_product_attention(
                q.transpose(1, 2),
                kc.transpose(1, 2),
                vc.transpose(1, 2),
                enable_gqa=True,
            )

    bench("batched torch-SDPA decode (1 launch)", sdpa_decode, budget_s=20)

    # ragged cache lengths (the case the batched masking has to earn)
    torch.manual_seed(1)
    ragged = torch.randint(64, cache_len, (b,), dtype=torch.int32, device="mps")

    def kvcache_ragged():
        flash_attn_with_kvcache(q, kc, vc, cache_seqlens=ragged, causal=True)

    bench("flash_attn_with_kvcache, ragged cache_seqlens", kvcache_ragged, budget_s=20)


def skew_bench():
    """Batched-vs-looped sweep that calibrates the varlen strategy heuristic
    (flash_attn/mps/varlen.py constants). Prints both forced strategies plus
    what the heuristic actually picks."""
    import random

    random.seed(0)
    cases = {
        "32 x 64..1024 (ragged)": [random.randint(64, 1024) for _ in range(32)],
        "64 x 128 (uniform small)": [128] * 64,
        "256 x 32 (launch-bound)": [32] * 256,
        "8 x 2048 (uniform large)": [2048] * 8,
        "skew 1x4096 + 31x128": [4096] + [128] * 31,
        "skew 1x8192 + 63x64": [8192] + [64] * 63,
    }
    for label, lens in cases.items():
        lens_t = torch.tensor(lens)
        total = int(lens_t.sum())
        cu = torch.zeros(len(lens) + 1, dtype=torch.int32)
        cu[1:] = lens_t.cumsum(0)
        cu_mps = cu.to("mps")
        torch.manual_seed(0)
        q = torch.randn(total, 8, 64, device="mps", dtype=torch.float16)
        k = torch.randn(total, 8, 64, device="mps", dtype=torch.float16)
        v = torch.randn(total, 8, 64, device="mps", dtype=torch.float16)
        print(f"\n== {label} (total={total}) ==")
        for lse in (True, False):
            for forced, name in (
                (True, "batched"),
                (False, "looped "),
                (None, "auto   "),
            ):

                def run():
                    with torch.no_grad():
                        mps_flash_attn_varlen(
                            q,
                            k,
                            v,
                            cu_seqlens_q=cu_mps,
                            cu_seqlens_k=cu_mps,
                            causal=True,
                            return_lse=lse,
                            _force_batched=forced,
                        )

                bench(f"{'lse  ' if lse else 'nolse'} {name}", run, budget_s=25)


def packed_cases(mixed):
    repeated = [2048, 3072] * 2 if mixed else [2048] * 2
    for dim in (64, 128):
        yield dim, repeated, repeated, True, (-1, -1)
        yield dim, repeated, repeated, False, (256, 63)
        yield dim, [2 * n for n in repeated], repeated, True, (-1, -1)
    if mixed:
        yield 128, repeated, repeated, False, (-1, -1)
        for lengths in (
            [2048, 2048, 3072, 3072],
            [1024, 1536] * 4,
            [2048, 2573, 2137, 2981],
            [511, 1013, 739, 179, 997, 817, 431, 293],
            list(range(257, 257 + 32 * 17, 17)),
        ):
            yield 64, lengths, lengths, False, (256, 63)


def packed_inputs(dim, qlens, klens, causal, window, training, dtype=torch.float16, *, fa4=False):
    torch.manual_seed(15)
    inputs = [
        torch.randn(sum(lengths), h, dim, dtype=dtype, device="mps", requires_grad=training)
        for lengths, h in ((qlens, 8), (klens, 2), (klens, 2))
    ]
    cu_q, cu_k = [
        torch.tensor([0, *lengths], device="mps", dtype=torch.int32).cumsum(0, dtype=torch.int32)
        for lengths in (qlens, klens)
    ]

    if fa4:
        from flash_attn.cute import flash_attn_varlen_func as fa4_varlen

        def forward(lse=False):
            return fa4_varlen(
                *inputs,
                cu_seqlens_q=cu_q,
                cu_seqlens_k=cu_k,
                causal=causal,
                window_size=window,
                return_lse=lse,
            )

        return inputs, forward

    def forward(lse=False):
        return flash_attn_varlen_func(
            *inputs,
            cu_q,
            cu_k,
            max(qlens),
            max(klens),
            causal=causal,
            window_size=window,
            return_attn_probs=lse,
        )

    return inputs, forward


def packed_bench(mixed, auto_first=False):
    """Time the public packed API with dense Metal disabled and automatic."""
    print(f"PyTorch {torch.__version__}, fp16, 8 query heads, 2 KV heads")
    modes = ("auto", "0") if auto_first else ("0", "auto")
    for dim, qlens, klens, causal, window in packed_cases(mixed):
        inputs, forward = packed_inputs(dim, qlens, klens, causal, window, training=True)
        grad = torch.randn_like(inputs[0])

        def train():
            return torch.autograd.grad(forward(), inputs, grad)

        print(f"Q={qlens} KV={klens} dim={dim} causal={causal} window={window}")
        for mode in modes:
            with patch.dict(
                os.environ,
                FLASH_ATTENTION_MPS_METAL_FORWARD=mode,
                FLASH_ATTENTION_MPS_METAL_BACKWARD=mode,
                FLASH_ATTENTION_MPS_METAL_VARLEN_FORWARD="auto",
                FLASH_ATTENTION_MPS_METAL_VARLEN_BACKWARD="auto",
            ):
                label = "automatic" if mode == "auto" else "PyTorch"
                bench(f"{label} forward with LSE", lambda: forward(True), iters=7)
                bench(f"{label} forward + backward", train, iters=7)


def native_bench(auto_first=False):
    """Compare packed forward against the previous grouped policy and PyTorch."""
    print(f"PyTorch {torch.__version__}, fp16, 8 query heads, 2 KV heads")
    modes = [("PyTorch", "0", "0"), ("previous", "auto", "0"), ("automatic", "auto", "auto")]
    if auto_first:
        modes.reverse()
    for dim in (64, 128):
        short = list(range(128, 192))
        for qlens, klens, causal, window, lse in (
            (list(range(1, 65)), list(range(1, 65)), False, (-1, -1), False),
            (short[:16], short[:16], True, (-1, -1), False),
            (short, short, True, (-1, -1), False),
            (short, short, False, (256, 63), True),
            (short, short[::-1], True, (-1, -1), True),
            (list(range(400, 464)), list(range(400, 464)), False, (256, 63), True),
        ):
            _, forward = packed_inputs(dim, qlens, klens, causal, window, training=False)
            print(
                f"dim={dim} Q={qlens[0]}..{qlens[-1]} KV={klens[0]}..{klens[-1]} "
                f"causal={causal} window={window} LSE={lse}"
            )
            for label, metal, native in modes:
                with patch.dict(
                    os.environ,
                    FLASH_ATTENTION_MPS_METAL_FORWARD=metal,
                    FLASH_ATTENTION_MPS_METAL_VARLEN_FORWARD=native,
                ):
                    bench(label, lambda: forward(lse), iters=7)


def native_backward_bench(auto_first=False):
    """Time FA2 forward + backward while varying only packed backward dispatch."""
    print(f"PyTorch {torch.__version__}, 8 query heads, 2 KV heads")
    modes = [("previous", "0"), ("automatic", "auto")]
    if auto_first:
        modes.reverse()
    short = list(range(128, 192))
    for dim in (64, 128):
        for dtype, qlens, klens, causal, window in (
            (torch.float16, short[:16], short[:16], True, (-1, -1)),
            (torch.float16, short, short, True, (-1, -1)),
            (torch.float16, short, short, False, (32, 8)),
            (torch.bfloat16, short, short[::-1], True, (-1, -1)),
            (torch.bfloat16, list(range(1, 65)), list(range(1, 65)), False, (-1, -1)),
        ):
            inputs, forward = packed_inputs(
                dim, qlens, klens, causal, window, training=True, dtype=dtype
            )
            grad = torch.randn_like(inputs[0])

            def train():
                return torch.autograd.grad(forward(), inputs, grad)

            print(
                f"{dtype} dim={dim} Q={qlens[0]}..{qlens[-1]} KV={klens[0]}..{klens[-1]} "
                f"causal={causal} window={window}"
            )
            for label, mode in modes:
                with patch.dict(
                    os.environ,
                    FLASH_ATTENTION_MPS_METAL_FORWARD="auto",
                    FLASH_ATTENTION_MPS_METAL_VARLEN_FORWARD="auto",
                    FLASH_ATTENTION_MPS_METAL_BACKWARD="auto",
                    FLASH_ATTENTION_MPS_METAL_VARLEN_BACKWARD=mode,
                ):
                    bench(label, train, iters=7)


def long_bench(auto_first=False):
    """Alternate paired public FA2 training calls above the grouped dispatch cap."""
    print(f"PyTorch {torch.__version__}, 40 length pairs, 8 query heads, 2 KV heads")
    for dim in (64, 128):
        for dtype in (torch.float16, torch.bfloat16):
            cases = [(512, False), (1024, False)]
            if dim == 64:
                cases.append((512, True))
            for longest, causal in cases:
                qlens = list(range(longest - 39, longest + 1))
                klens = qlens if dtype == torch.float16 else qlens[::-1]
                window = (-1, -1) if causal else (64, 8)
                inputs, forward = packed_inputs(
                    dim, qlens, klens, causal, window, training=True, dtype=dtype
                )
                grad = torch.randn_like(inputs[0])

                def train():
                    return torch.autograd.grad(forward(), inputs, grad)

                print(
                    f"{dtype} dim={dim} Q={qlens[0]}..{qlens[-1]} KV={klens[0]}..{klens[-1]} "
                    f"causal={causal} window={window}"
                )
                paired_bench(train, auto_first)


def paired_bench(fn, auto_first):
    """Alternate the previous PyTorch path and automatic packed dispatch."""
    torch.mps.empty_cache()
    times = {"0": [], "auto": []}
    modes = list(times)
    if auto_first:
        modes.reverse()
    for i in range(10):
        for mode in modes:
            with patch.dict(
                os.environ,
                FLASH_ATTENTION_MPS_METAL_FORWARD="auto",
                FLASH_ATTENTION_MPS_METAL_BACKWARD="auto",
                FLASH_ATTENTION_MPS_METAL_VARLEN_FORWARD=mode,
                FLASH_ATTENTION_MPS_METAL_VARLEN_BACKWARD=mode,
            ):
                sample = time_op(fn, iters=1, warmup=0)
                if i >= 3:
                    times[mode].extend(sample)
        modes.reverse()
    for mode, label in (("0", "previous"), ("auto", "automatic")):
        med, iqr = median_iqr(times[mode])
        print(f"  {label} {med * 1e3:.2f} ms (iqr {iqr * 1e3:.2f}, n=7)")


def fa4_bench(auto_first=False):
    """Time FA4 inference and training with gradients on one or both outputs."""
    print(f"PyTorch {torch.__version__}, FA4, 8 query heads, 2 KV heads")
    for dim, dtype in ((64, torch.float16), (128, torch.bfloat16)):
        for longest, window in ((167, (-1, -1)), (512, (64, 8))):
            qlens = list(range(longest - 39, longest + 1))
            klens = qlens if dim == 64 else qlens[::-1]
            causal = window[0] == -1
            inputs, forward = packed_inputs(
                dim, qlens, klens, causal, window, True, dtype, fa4=True
            )
            dout = torch.randn_like(inputs[0])
            dlse = torch.randn(8, sum(qlens), device="mps", dtype=torch.float32)

            @torch.no_grad()
            def inference():
                return forward(True)

            def train():
                return torch.autograd.grad(forward()[0], inputs, dout)

            def train_both():
                return torch.autograd.grad(forward(True), inputs, (dout, dlse))

            for fn in (inference, train, train_both):
                print(
                    f"{dtype} dim={dim} Q={qlens[0]}..{qlens[-1]} KV={klens[0]}..{klens[-1]} "
                    f"causal={causal} window={window} {fn.__name__}"
                )
                paired_bench(fn, auto_first)


if __name__ == "__main__":
    sync()
    if "--fa4" in sys.argv:
        fa4_bench("--auto-first" in sys.argv)
    elif "--long" in sys.argv:
        long_bench("--auto-first" in sys.argv)
    elif "--native-backward" in sys.argv:
        native_backward_bench(auto_first="--auto-first" in sys.argv)
    elif "--native" in sys.argv:
        native_bench(auto_first="--auto-first" in sys.argv)
    elif "--uniform" in sys.argv or "--mixed" in sys.argv:
        packed_bench(mixed="--mixed" in sys.argv, auto_first="--auto-first" in sys.argv)
    elif "--skew" in sys.argv:
        skew_bench()
    else:
        varlen_bench()
        decode_bench()
