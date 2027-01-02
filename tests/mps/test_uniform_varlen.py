"""Uniform packed FA2 batches can use the dense Metal forward and backward."""

import pytest
import torch
from checks import check_tensor_budget, fa2_reference

from flash_attn import (
    flash_attn_varlen_func,
    flash_attn_varlen_kvpacked_func,
    flash_attn_varlen_qkvpacked_func,
)
from flash_attn.flash_attn_interface import _flash_attn_varlen_backward, _flash_attn_varlen_forward
from flash_attn.mps import metal_backward, metal_forward, metal_varlen, varlen

if not torch.backends.mps.is_available():
    pytest.skip("MPS not available", allow_module_level=True)

FORWARD = "FLASH_ATTENTION_MPS_METAL_FORWARD"
BACKWARD = "FLASH_ATTENTION_MPS_METAL_BACKWARD"


@pytest.fixture
def dispatch(monkeypatch):
    if not hasattr(torch.mps, "compile_shader"):
        pytest.skip("torch.mps.compile_shader unavailable")
    monkeypatch.setenv("FLASH_ATTENTION_MPS_METAL_VARLEN_FORWARD", "0")
    monkeypatch.setenv("FLASH_ATTENTION_MPS_METAL_VARLEN_BACKWARD", "0")
    calls = []

    def track(module, name):
        original = getattr(module, name)

        def run(*args, **kwargs):
            result = original(*args, **kwargs)
            if result is not None:
                calls.append(name)
            return result

        monkeypatch.setattr(module, name, run)

    track(metal_forward, "dense_forward")
    track(metal_backward, "dense_backward")
    return calls


def _offsets(*lengths):
    return torch.tensor([0, *lengths], device="mps", dtype=torch.int32).cumsum(0, dtype=torch.int32)


def _oracle(inputs, grad, causal, window, scale):
    """Independent CPU scores with one attention matrix per sequence."""
    q, k, v = (t.detach().requires_grad_() for t in inputs)
    out, lse = fa2_reference(q, k, v, causal, window, scale)
    grads = torch.autograd.grad(out, (q, k, v), grad.to(q.dtype))
    return (out, *grads), lse.transpose(0, 1).flatten(1)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("return_lse", [False, True])
@pytest.mark.parametrize("causal,window", [(True, (-1, -1)), (False, (-1, -1)), (False, (15, 4))])
@pytest.mark.parametrize(
    "packing,nq,nk,hk,dim",
    [
        ("qkv", 65, 65, 4, 64),
        ("kv", 93, 49, 2, 125),
        ("separate", 31, 128, 1, 128),
        ("separate", 96, 32, 4, 64),
    ],
)
def test_uniform_public(
    monkeypatch, dispatch, dtype, return_lse, causal, window, packing, nq, nk, hk, dim
):
    monkeypatch.setenv(FORWARD, "1")
    monkeypatch.setenv(BACKWARD, "1")
    torch.manual_seed(471)
    batch = 3
    inputs = [torch.randn(batch, n, h, dim).to(dtype) for n, h in ((nq, 4), (nk, hk), (nk, hk))]
    grad = torch.randn_like(inputs[0])
    q, k, v = [t.flatten(0, 1).to("mps") for t in inputs]
    cuq, cuk = [_offsets(*([n] * batch)) for n in (nq, nk)]
    opts = dict(softmax_scale=0.17, causal=causal, window_size=window, return_attn_probs=return_lse)
    # Maximum lengths can be upper bounds. Offsets determine the actual views.
    if packing == "qkv":
        leaves = (torch.stack((q, k, v), 1).requires_grad_(),)
        result = flash_attn_varlen_qkvpacked_func(*leaves, cuq, nq + 7, **opts)
    elif packing == "kv":
        leaves = (q.requires_grad_(), torch.stack((k, v), 1).requires_grad_())
        result = flash_attn_varlen_kvpacked_func(*leaves, cuq, cuk, nq + 7, nk + 5, **opts)
    else:
        leaves = tuple(t.requires_grad_() for t in (q, k, v))
        result = flash_attn_varlen_func(*leaves, cuq, cuk, nq + 7, nk + 5, **opts)

    out = result[0] if return_lse else result
    grads = torch.autograd.grad(out, leaves, grad.flatten(0, 1).to("mps"))
    if packing == "qkv":
        grads = grads[0].unbind(1)
    elif packing == "kv":
        grads = (grads[0], *grads[1].unbind(1))
    assert dispatch == ["dense_forward", "dense_backward"]
    ref, lse = _oracle([x.float() for x in inputs], grad, causal, window, 0.17)
    pt, _ = _oracle(inputs, grad, causal, window, 0.17)
    for name, actual, expected, baseline in zip(("out", "dq", "dk", "dv"), (out, *grads), ref, pt):
        check_tensor_budget(
            name, actual, expected.flatten(0, 1).to(dtype), baseline.flatten(0, 1), dtype
        )
    if return_lse:
        assert result[2].numel() == 0
        torch.testing.assert_close(result[1].cpu(), lse, atol=2e-5, rtol=2e-5)
    if causal and nq > nk:
        for x in (out, grads[0]):
            assert not x.unflatten(0, (batch, nq))[:, : nq - nk].any()


@pytest.mark.parametrize(
    "nq,nk,dim,causal,window,lse,expected",
    [
        (2048, 2048, 64, True, (-1, -1), False, ["dense_backward"]),
        (2048, 2048, 128, False, (-1, -1), True, ["dense_forward"]),
        (4096, 2048, 128, True, (-1, -1), False, ["dense_forward", "dense_backward"]),
        (2049, 2049, 64, False, (256, 63), False, ["dense_forward", "dense_backward"]),
        (512, 512, 64, True, (-1, -1), False, []),
    ],
)
def test_uniform_auto(monkeypatch, dispatch, nq, nk, dim, causal, window, lse, expected):
    """Selection uses per-sequence lengths, independently for forward and backward."""
    monkeypatch.delenv(FORWARD, raising=False)
    monkeypatch.delenv(BACKWARD, raising=False)
    torch.manual_seed(82)
    batch = 4 if nq == 512 else 2
    q, k, v = [
        torch.randn(batch * n, 1, dim, device="mps", dtype=torch.bfloat16, requires_grad=True)
        for n in (nq, nk, nk)
    ]
    cuq, cuk = [_offsets(*([n] * batch)) for n in (nq, nk)]
    result = flash_attn_varlen_func(
        q, k, v, cuq, cuk, nq, nk, causal=causal, window_size=window, return_attn_probs=lse
    )
    out = result[0] if lse else result
    grads = torch.autograd.grad(out[:nq].sum(), (q, k, v))
    assert dispatch == expected
    for t, n in zip(grads, (nq, nk, nk)):
        assert torch.isfinite(t).all() and t[:n].any()
        assert not t[n:].any()


@pytest.fixture
def forbid_dense(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("ineligible packed input attempted dense Metal")

    monkeypatch.setenv(FORWARD, "1")
    monkeypatch.setenv(BACKWARD, "1")
    monkeypatch.setenv("FLASH_ATTENTION_MPS_METAL_VARLEN_FORWARD", "1")
    monkeypatch.setattr(metal_forward, "varlen_forward", fail)
    monkeypatch.setattr(metal_forward, "dense_forward", fail)
    monkeypatch.setenv("FLASH_ATTENTION_MPS_METAL_VARLEN_BACKWARD", "1")
    monkeypatch.setattr(metal_backward, "varlen_backward", fail)
    monkeypatch.setattr(metal_backward, "dense_backward", fail)


@pytest.mark.parametrize(
    "ql,kl,bias",
    [
        ((31, 33), (32, 32), None),
        ((32, 32), (33, 31), None),
        ((0, 64), (32, 32), None),
        ((32, 32), (0, 64), None),
        ((32, 32), (32, 32), "softcap"),
        ((32, 32), (32, 32), "alibi"),
    ],
)
def test_fallback(forbid_dense, monkeypatch, ql, kl, bias):
    if min(*ql, *kl) and bias is None:
        # Tiny mixed inputs are eligible only when explicitly forced.
        monkeypatch.setenv("FLASH_ATTENTION_MPS_METAL_VARLEN_FORWARD", "auto")
        monkeypatch.setenv(FORWARD, "auto")
        monkeypatch.setenv("FLASH_ATTENTION_MPS_METAL_VARLEN_BACKWARD", "auto")
        monkeypatch.setenv(BACKWARD, "auto")
    q, k, v = [
        torch.randn(64, 2, 64, device="mps", dtype=torch.float16, requires_grad=True)
        for _ in range(3)
    ]
    opts = {}
    if bias == "softcap":
        opts["softcap"] = 30.0
    if bias == "alibi":
        opts["alibi_slopes"] = torch.ones(2, device="mps")
    out = flash_attn_varlen_func(q, k, v, _offsets(*ql), _offsets(*kl), max(ql), max(kl), **opts)
    for t in (out, *torch.autograd.grad(out.sum(), (q, k, v))):
        assert torch.isfinite(t).all()


def test_partial_keys(forbid_dense):
    """Equal used lengths still need per-sequence slicing when storage is longer."""
    q, k = [torch.zeros(64, 1, 64, device="mps", dtype=torch.float16) for _ in range(2)]
    v = torch.ones_like(k)
    v[16:32] = 10
    v[48:] = 10
    cu = _offsets(32, 32)
    used = torch.tensor([16, 16], device="mps", dtype=torch.int32)
    out, lse, _, _ = _flash_attn_varlen_forward(
        q, k, v, cu, cu, 32, 32, 0.0, 0.125, False, seqused_k=used
    )
    torch.testing.assert_close(out, torch.ones_like(out))
    torch.testing.assert_close(lse, torch.full_like(lse, 16.0).log())


def test_uniform_views_and_coverage():
    src = torch.empty(96, 3, 2, 64)
    q, k, v = src.unbind(1)
    cu = torch.tensor([0, 32, 64, 96])
    layout = varlen.varlen_layout(q, k, cu, cu)
    assert layout.fully_packed(q, k, v)
    [(qs, ks)] = metal_varlen._group_spans(layout)
    views = qs.gather(q), ks.gather(k), ks.gather(v)
    for dense, packed in zip(views, (q, k, v)):
        assert dense.shape == (3, 32, 2, 64) and dense.data_ptr() == packed.data_ptr()
    for bad in (torch.tensor([1, 33, 65, 97]), torch.tensor([0, 31, 62, 93])):
        assert not varlen.varlen_layout(q, k, cu, bad).fully_packed(q, k, v)
    with pytest.raises(ValueError, match="covers"):
        varlen.varlen_layout(q, k, cu[:-1], cu[:-1])


def test_packed_auxiliary_buffers(monkeypatch, dispatch):
    """Check the skipped LSE slot and FA2's packed, padded softmax derivative."""
    monkeypatch.setenv(FORWARD, "1")
    monkeypatch.setenv(BACKWARD, "1")
    torch.manual_seed(93)
    cu = _offsets(33, 33)
    q, k, v, dout = torch.randn(4, 66, 2, 64, device="mps", dtype=torch.float16).unbind()
    out, lse, _, _ = _flash_attn_varlen_forward(
        q, k, v, cu, cu, 33, 33, 0.0, 0.125, True, need_lse=False
    )
    assert lse.shape == (0,) and lse.dtype == torch.float32
    d = _flash_attn_varlen_backward(
        dout,
        q,
        k,
        v,
        out,
        lse,
        None,
        None,
        None,
        cu,
        cu,
        33,
        33,
        0.0,
        0.125,
        True,
        -1,
        -1,
        0.0,
        None,
        False,
    )
    assert dispatch == ["dense_forward", "dense_backward"]
    assert d.shape == (2, 66 + 2 * 128)
    torch.testing.assert_close(d[:, :66], (out.float() * dout.float()).sum(-1).T)
    assert not d[:, 66:].any()


def test_shared_offsets_single_read_on_fallback(monkeypatch):
    """Do not reparse offsets when Metal is disabled or the layout is ragged."""
    monkeypatch.setenv(FORWARD, "0")
    monkeypatch.setenv(BACKWARD, "0")
    reads = []
    original = varlen._seq_lengths

    def record(*args):
        reads.append(args[1])
        return original(*args)

    monkeypatch.setattr(varlen, "_seq_lengths", record)
    for cu in (_offsets(32, 32), _offsets(31, 33)):
        x = torch.randn(64, 3, 2, 64, device="mps", dtype=torch.float16, requires_grad=True)
        reads.clear()
        y = flash_attn_varlen_qkvpacked_func(x, cu, 33)
        assert len(reads) == 1
        torch.autograd.grad(y.sum(), x)
        assert len(reads) == 2
