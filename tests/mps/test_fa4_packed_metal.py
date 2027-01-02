"""Public FA4 packed Metal dispatch and gradients through both outputs."""

import pytest
import torch
from checks import check_tensor_budget, fa2_reference

from flash_attn.cute import flash_attn_varlen_func
from flash_attn.mps import metal_backward, metal_forward


if not torch.backends.mps.is_available() or not hasattr(torch.mps, "compile_shader"):
    pytest.skip("MPS runtime shader compilation unavailable", allow_module_level=True)


@pytest.fixture
def calls(monkeypatch):
    for direction in ("FORWARD", "BACKWARD"):
        for prefix in ("", "VARLEN_"):
            monkeypatch.delenv(f"FLASH_ATTENTION_MPS_METAL_{prefix}{direction}", raising=False)
    torch.manual_seed(37)
    log = []

    def track(module, name):
        fn = getattr(module, name)

        def wrapper(*args, **kwargs):
            result = fn(*args, **kwargs)
            if result is not None:
                log.append((name, kwargs.get("dlse") is not None))
            return result

        monkeypatch.setattr(module, name, wrapper)

    track(metal_forward, "varlen_forward")
    track(metal_backward, "varlen_backward")
    return log


def _cu(lengths):
    return torch.tensor([0, *lengths], dtype=torch.int32, device="mps").cumsum(0, dtype=torch.int32)


def _reference(inputs, qlens, klens, causal, window, dout, dlse):
    # CPU attention per document, including FA4's sign for fully masked rows.
    q, k, v = leaves = [x.detach().requires_grad_() for x in inputs]
    pieces = [
        fa2_reference(qi[None], ki[None], vi[None], causal, window, 0.17)
        for qi, ki, vi in zip(q.split(qlens), k.split(klens), v.split(klens))
    ]
    out = torch.cat([y[0] for y, _ in pieces])
    lse = torch.cat([l[0] for _, l in pieces], 1)
    lse = lse.masked_fill(lse.isposinf(), -torch.inf)
    grads = torch.autograd.grad((out, lse), leaves, (dout.to(q.dtype), dlse.to(q.dtype)))
    return (out, *grads), lse


@pytest.mark.parametrize("dim", [64, 128])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("loss", ["out", "lse", "both"])
@pytest.mark.parametrize(
    "causal,window", [(True, (-1, -1)), (False, (0, 0)), (False, (17, 3)), (False, (-1, -1))]
)
def test_packed_gradients(calls, dim, dtype, loss, causal, window):
    qlens = [*range(1, 34), 69]
    klens = [*range(33, 0, -1), 49]
    if window == (17, 3):
        # Exercise the interleaved-head kernel and partial final tiles.
        qlens[-1], klens[-1] = 313, 299
    inputs = [
        torch.randn(sum(ns), h, dim).to(dtype) for ns, h in ((qlens, 4), (klens, 2), (klens, 2))
    ]
    q, k, v = [x.to("mps") for x in inputs]
    # Non-contiguous KV views with different storage offsets.
    k, v = torch.stack([k, v], 1).unbind(1)
    leaves = tuple(x.requires_grad_() for x in (q, k, v))
    out, lse = flash_attn_varlen_func(
        *leaves,
        cu_seqlens_q=_cu(qlens),
        cu_seqlens_k=_cu(klens),
        causal=causal,
        window_size=window,
        softmax_scale=0.17,
        return_lse=loss != "out",
    )
    dout = torch.randn_like(inputs[0]) if loss != "lse" else torch.zeros_like(inputs[0])
    dlse = torch.randn(q.shape[:2]).T if loss != "out" else torch.zeros(q.shape[:2]).T
    if loss == "out":
        assert lse is None
        grads = torch.autograd.grad(out, leaves, dout.to("mps"))
    else:
        assert lse.shape == dlse.shape and lse.dtype == torch.float32
        upstream = dlse.T.to("mps").T
        if loss == "lse":
            grads = torch.autograd.grad(lse, leaves, upstream)
            assert not grads[2].any()
        else:
            grads = torch.autograd.grad((out, lse), leaves, (dout.to("mps"), upstream))
    assert calls == [("varlen_forward", False), ("varlen_backward", loss != "out")]
    ref, expected_lse = _reference(
        [x.float() for x in inputs], qlens, klens, causal, window, dout, dlse
    )
    pt, _ = _reference(inputs, qlens, klens, causal, window, dout, dlse)
    for name, actual, expected, baseline in zip(("out", "dq", "dk", "dv"), (out, *grads), ref, pt):
        check_tensor_budget(name, actual, expected.to(dtype), baseline, dtype)
    if lse is not None:
        torch.testing.assert_close(lse.cpu(), expected_lse, rtol=2e-5, atol=2e-5)
    masked = expected_lse.isneginf().all(0)
    assert not out.cpu()[masked].any() and not grads[0].cpu()[masked].any()


def _batch(dim=64, dtype=torch.float16):
    lengths = list(range(8, 16))
    cu = _cu(lengths)
    inputs = [
        torch.randn(sum(lengths), h, dim, dtype=dtype, device="mps", requires_grad=True)
        for h in (2, 1, 1)
    ]
    return inputs, dict(cu_seqlens_q=cu, cu_seqlens_k=cu, return_lse=True)


@pytest.mark.parametrize("direction", ["forward", "backward"])
def test_missing_pipeline(calls, monkeypatch, direction):
    inputs, opts = _batch()
    monkeypatch.setenv("FLASH_ATTENTION_MPS_METAL_VARLEN_FORWARD", "0")

    def run():
        y, lse = flash_attn_varlen_func(*inputs, **opts)
        return torch.autograd.grad(y.float().sum() + lse.sum(), inputs)

    baseline = run()
    assert not calls
    monkeypatch.delenv("FLASH_ATTENTION_MPS_METAL_VARLEN_FORWARD")
    module = metal_forward if direction == "forward" else metal_backward
    monkeypatch.setattr(module, "_varlen_kernel", lambda *args: None)
    actual = run()
    assert calls == ([] if direction == "forward" else [("varlen_forward", False)])
    for a, b in zip(actual, baseline):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize(
    "case",
    [
        "offset",
        "sink",
        "cap",
        "clip_q",
        "clip_k",
        "fp32",
        "dimension",
        "empty",
        "backward_off",
        "forward_off",
    ],
)
def test_torch_fallback(calls, monkeypatch, case):
    inputs, opts = _batch(
        dim=32 if case == "dimension" else 64,
        dtype=torch.float32 if case == "fp32" else torch.float16,
    )
    if case == "offset":
        opts["window_size"] = (-8, 4)
    elif case == "sink":
        opts["learnable_sink"] = torch.ones(2, device="mps", requires_grad=True)
    elif case == "cap":
        opts["softcap"] = 2.0
    elif case.startswith("clip"):
        opts["seqused_" + case[-1]] = torch.full((8,), 6, dtype=torch.int32, device="mps")
    elif case == "empty":
        opts["cu_seqlens_k"] = _cu([0, 17, *range(10, 16)])
    elif case.endswith("_off"):
        monkeypatch.setenv("FLASH_ATTENTION_MPS_METAL_" + case.split("_")[0].upper(), "0")
    out, lse = flash_attn_varlen_func(*inputs, **opts)
    if case == "offset":
        assert not out.any() and lse.isneginf().all()
    grads = torch.autograd.grad(out.float().sum() + lse.sum(), inputs, allow_unused=True)
    assert not calls and all(g is None or g.isfinite().all() for g in grads)


def test_inference_and_forced_single_key(calls, monkeypatch):
    inputs, opts = _batch()
    monkeypatch.setenv("FLASH_ATTENTION_MPS_METAL_BACKWARD", "0")
    with torch.no_grad():
        out, lse = flash_attn_varlen_func(*inputs, **opts)
    assert calls == [("varlen_forward", False)] and not out.requires_grad and not lse.requires_grad
    calls.clear()
    monkeypatch.delenv("FLASH_ATTENTION_MPS_METAL_BACKWARD")
    for direction in ("FORWARD", "BACKWARD"):
        monkeypatch.setenv("FLASH_ATTENTION_MPS_METAL_VARLEN_" + direction, "1")
    q, k, v = [x[:n].detach().requires_grad_() for x, n in zip(inputs, [9, 1, 1])]
    _, lse = flash_attn_varlen_func(
        q, k, v, cu_seqlens_q=_cu([9]), cu_seqlens_k=_cu([1]), return_lse=True, softmax_scale=0.5
    )
    dq, dk, dv = torch.autograd.grad(lse.sum(), (q, k, v))
    assert calls == [("varlen_forward", False), ("varlen_backward", True)]
    torch.testing.assert_close(dq, 0.5 * k.expand_as(q))
    torch.testing.assert_close(dk, 0.5 * q.float().sum((0, 1), keepdim=True).half())
    assert not dv.any()


def test_cached_offsets_and_repeated_backward(calls):
    """Inference-mode offsets can be reused for losses on either output."""
    inputs, opts = _batch()
    q, k, v = inputs
    with torch.inference_mode():
        cu = opts["cu_seqlens_q"].long()
    out, lse = flash_attn_varlen_func(q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu, return_lse=True)
    first = torch.autograd.grad(out.sum(), inputs, retain_graph=True)
    second = torch.autograd.grad(lse.sum(), inputs, retain_graph=True)
    combined = torch.autograd.grad(out.sum() + lse.sum(), inputs)
    assert calls == [
        ("varlen_forward", False),
        ("varlen_backward", False),
        ("varlen_backward", True),
        ("varlen_backward", True),
    ]
    for a, b, c in zip(first, second, combined):
        torch.testing.assert_close(a.float() + b.float(), c.float(), rtol=0.002, atol=0.002)


def test_requested_lse_inference_range(calls):
    """Only inference uses the longer forward-only LSE range."""
    lengths = list(range(225, 258))
    cu = _cu(lengths)
    x = torch.randn(sum(lengths), 1, 64, device="mps", dtype=torch.float16, requires_grad=True)
    opts = dict(cu_seqlens_q=cu, cu_seqlens_k=cu, return_lse=True)
    with torch.no_grad():
        y, lse = flash_attn_varlen_func(x, x, x, **opts)
    assert calls == [("varlen_forward", False)]
    calls.clear()
    train_y, train_lse = flash_attn_varlen_func(x, x, x, **opts)
    assert not calls and train_y.requires_grad and train_lse.requires_grad
    torch.testing.assert_close(y, train_y, rtol=0.003, atol=0.003)
    torch.testing.assert_close(lse, train_lse, rtol=2e-5, atol=2e-5)


def test_tensor_window_is_fixed_at_forward(calls):
    inputs, opts = _batch()
    left = torch.tensor(3)
    y, _ = flash_attn_varlen_func(*inputs, **opts, window_size=(left, 1))
    baseline = torch.autograd.grad(y.sum(), inputs, retain_graph=True)
    left.fill_(0)
    grads = torch.autograd.grad(y.sum(), inputs)
    assert calls == [
        ("varlen_forward", False),
        ("varlen_backward", False),
        ("varlen_backward", False),
    ]
    for actual, expected in zip(grads, baseline):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
