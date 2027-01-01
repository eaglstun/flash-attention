"""FA2 length groups preserve token order and per-document masks on MPS."""

import pytest
import torch
from checks import check_tensor_budget, fa2_reference

from flash_attn import (
    flash_attn_varlen_func,
    flash_attn_varlen_kvpacked_func,
    flash_attn_varlen_qkvpacked_func,
)
from flash_attn.mps import metal_backward, metal_forward

if not torch.backends.mps.is_available():
    pytest.skip("MPS not available", allow_module_level=True)

FORWARD = "FLASH_ATTENTION_MPS_METAL_FORWARD"
BACKWARD = "FLASH_ATTENTION_MPS_METAL_BACKWARD"


def _offsets(lengths):
    return torch.tensor([0, *lengths], device="mps", dtype=torch.int32).cumsum(0, dtype=torch.int32)


@pytest.fixture
def calls(monkeypatch):
    if not hasattr(torch.mps, "compile_shader"):
        pytest.skip("torch.mps.compile_shader unavailable")
    log = []

    def track(module, name):
        original = getattr(module, name)

        def record(*args, **kwargs):
            result = original(*args, **kwargs)
            if result is not None:
                q, k, v = args[-3:]
                log.append((name, q.size(0), q.size(1), k.size(1)))
            return result

        monkeypatch.setattr(module, name, record)

    track(metal_forward, "dense_forward")
    track(metal_backward, "dense_backward")
    return log


def _reference(inputs, grad, qlens, klens, causal, window):
    """Build independent CPU attention matrices in packed order."""
    q, k, v = [x.detach().requires_grad_() for x in inputs]
    pairs = [
        fa2_reference(qi[None], ki[None], vi[None], causal, window, 0.17)
        for qi, ki, vi in zip(q.split(qlens), k.split(klens), v.split(klens))
    ]
    out = torch.cat([o[0] for o, _ in pairs])
    lse = torch.cat([l[0] for _, l in pairs], dim=1)
    grads = torch.autograd.grad(out, (q, k, v), grad.to(q.dtype))
    return (out, *grads), lse


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("causal,window", [(True, (-1, -1)), (False, (15, 4)), (False, (-1, -1))])
@pytest.mark.parametrize("need_lse", [False, True])
@pytest.mark.parametrize(
    "packing,qlens,klens,hk,dim",
    [
        ("qkv", [35, 67, 35, 67], [35, 67, 35, 67], 4, 64),
        ("kv", [71, 71, 71, 71], [49, 83, 49, 83], 2, 125),
        ("separate", [65, 65, 23, 23], [47, 47, 47, 47], 1, 128),
        ("separate", [65, 47, 65, 47, 31], [47, 65, 47, 65, 31], 2, 64),
    ],
)
def test_grouped_public(
    monkeypatch, calls, packing, qlens, klens, hk, dim, dtype, causal, window, need_lse
):
    monkeypatch.setenv(FORWARD, "1")
    monkeypatch.setenv(BACKWARD, "1")
    torch.manual_seed(143)
    inputs = [
        torch.randn(sum(lengths), h, dim).to(dtype)
        for lengths, h in ((qlens, 4), (klens, hk), (klens, hk))
    ]
    grad = torch.randn_like(inputs[0])
    q, k, v = [x.to("mps") for x in inputs]
    cuq, cuk = _offsets(qlens), _offsets(klens)
    opts = dict(causal=causal, window_size=window, softmax_scale=0.17, return_attn_probs=need_lse)
    if packing == "qkv":
        leaves = (torch.stack((q, k, v), 1).requires_grad_(),)
        result = flash_attn_varlen_qkvpacked_func(*leaves, cuq, max(qlens) + 7, **opts)
    else:
        if packing == "kv":
            fn = flash_attn_varlen_kvpacked_func
            leaves = (q.requires_grad_(), torch.stack((k, v), 1).requires_grad_())
        else:
            fn = flash_attn_varlen_func
            leaves = tuple(x.requires_grad_() for x in (q, k, v))
        result = fn(*leaves, cuq, cuk, max(qlens) + 7, max(klens) + 3, **opts)

    out = result[0] if need_lse else result
    grads = torch.autograd.grad(out, leaves, grad.to("mps"))
    if packing == "qkv":
        grads = grads[0].unbind(1)
    elif packing == "kv":
        grads = (grads[0], *grads[1].unbind(1))

    pairs = list(zip(qlens, klens))
    assert calls == [
        (name, pairs.count(pair), *pair)
        for name in ("dense_forward", "dense_backward")
        for pair in dict.fromkeys(pairs)
    ]
    ref, lse = _reference([x.float() for x in inputs], grad, qlens, klens, causal, window)
    pt, _ = _reference(inputs, grad, qlens, klens, causal, window)
    for name, actual, expected, baseline in zip(("out", "dq", "dk", "dv"), (out, *grads), ref, pt):
        check_tensor_budget(name, actual, expected.to(dtype), baseline, dtype)
    if need_lse:
        torch.testing.assert_close(result[1].cpu(), lse, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize(
    "lengths,dim,causal,window,lse,expected",
    [
        ([128, 513, 128, 513], 64, False, (-1, -1), False, ("dense_forward", "dense_backward")),
        ([1024, 1536], 128, False, (256, 63), True, ("dense_forward", "dense_backward")),
        ([2048, 2113], 64, True, (-1, -1), False, ("dense_backward",)),
        ([2048, 2113], 128, False, (-1, -1), False, ()),
        ([2048, 2113], 128, False, (-1, -1), True, ("dense_forward",)),
        ([1024, 127, 1024], 64, True, (-1, -1), True, ()),
        (list(range(128, 160)), 64, True, (-1, -1), False, ("dense_forward", "dense_backward")),
        (list(range(128, 161)), 64, True, (-1, -1), False, ()),
    ],
)
def test_auto(monkeypatch, calls, lengths, dim, causal, window, lse, expected):
    monkeypatch.delenv(FORWARD, raising=False)
    monkeypatch.delenv(BACKWARD, raising=False)
    torch.manual_seed(14)
    x = torch.randn(sum(lengths), 3, 1, dim, device="mps", dtype=torch.bfloat16, requires_grad=True)
    result = flash_attn_varlen_qkvpacked_func(
        x, _offsets(lengths), max(lengths), causal=causal, window_size=window, return_attn_probs=lse
    )
    y = result[0] if lse else result
    (grad,) = torch.autograd.grad(y[: lengths[0]].sum(), x)
    assert calls == [
        (name, lengths.count(n), n, n) for name in expected for n in dict.fromkeys(lengths)
    ]
    assert torch.isfinite(grad).all() and grad[: lengths[0]].any()
    assert not grad[lengths[0] :].any()


@pytest.mark.parametrize("failure", ["forward", "backward"])
def test_partial_dispatch_falls_back(monkeypatch, failure):
    """A missing tail specialization must fall back for the whole pass."""
    lengths = [64, 33, 64]
    torch.manual_seed(474)
    x = torch.randn(sum(lengths), 3, 2, 64, device="mps", dtype=torch.float16, requires_grad=True)
    cu = _offsets(lengths)
    g = torch.randn_like(x[:, 0])

    def run():
        y, lse, _ = flash_attn_varlen_qkvpacked_func(
            x, cu, max(lengths), causal=True, return_attn_probs=True
        )
        return y, lse, torch.autograd.grad(y, x, g)[0]

    monkeypatch.setenv(FORWARD, "0")
    monkeypatch.setenv(BACKWARD, "0")
    expected = run()
    attempts = []

    def fake(*args, **kwargs):
        q, k, v = args[-3:]
        attempts.append(q.size(1))
        if q.size(1) == 33:
            return None
        if failure == "forward":
            return torch.full_like(q, float("nan")), q.new_zeros((q.size(0), q.size(2), q.size(1)))
        return tuple(torch.full_like(t, float("nan")) for t in (q, k, v))

    if failure == "forward":
        monkeypatch.setenv(FORWARD, "1")
        monkeypatch.setattr(metal_forward, "dense_forward", fake)
    else:
        monkeypatch.setenv(BACKWARD, "1")
        monkeypatch.setattr(metal_backward, "dense_backward", fake)
    actual = run()
    assert attempts == [64, 33]
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
