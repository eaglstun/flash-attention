"""Public FA2 Metal forward, LSE contract, training and dispatch guards."""

import pytest
import torch
from checks import check_tensor_budget

from flash_attn import flash_attn_func, flash_attn_kvpacked_func, flash_attn_qkvpacked_func
from flash_attn.mps import fa2_backend, metal_forward

if not torch.backends.mps.is_available():
    pytest.skip("MPS not available", allow_module_level=True)

MODE = "FLASH_ATTENTION_MPS_METAL_FORWARD"


@pytest.fixture
def require_metal(monkeypatch):
    """A successful PyTorch fallback must not count as a kernel test."""
    if not hasattr(torch.mps, "compile_shader"):
        pytest.skip("torch.mps.compile_shader unavailable")
    monkeypatch.setenv(MODE, "1")
    calls = []
    original = metal_forward.dense_forward

    def record(*args, **kwargs):
        result = original(*args, **kwargs)
        assert result is not None
        assert (result[1] is not None) == kwargs["need_lse"]
        calls.append(kwargs["need_lse"])
        return result

    monkeypatch.setattr(metal_forward, "dense_forward", record)
    yield calls
    assert calls


def _reference(q, k, v, causal, window, scale):
    """Explicit CPU attention, including bottom-right alignment and empty rows."""
    nq, nk = q.shape[1], k.shape[1]
    group = q.shape[2] // k.shape[2]
    offset = torch.arange(nk)[None, :] - (torch.arange(nq)[:, None] + nk - nq)
    left, right = window
    if causal:
        right = 0
    keep = (offset >= -(nk if left < 0 else left)) & (offset <= (nq if right < 0 else right))
    empty = ~keep.any(dim=-1)
    keys, values = (x.transpose(1, 2).repeat_interleave(group, dim=1) for x in (k, v))
    scores = (q.transpose(1, 2) @ keys.transpose(-1, -2)) * scale
    scores = scores.masked_fill(~keep, -torch.inf)
    lse = scores.logsumexp(dim=-1).masked_fill(empty, torch.inf)
    probs = scores.masked_fill(empty[:, None], 0).softmax(dim=-1).masked_fill(empty[:, None], 0)
    return (probs @ values).transpose(1, 2), lse


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "nq,nk,dim,kv_heads",
    [
        (64, 64, 64, 4),
        (96, 96, 128, 1),
        # Masked prefix ends in the second query tile, with a partial final pair.
        (93, 82, 128, 2),
        (15, 127, 128, 1),
        (131, 33, 64, 2),
        (67, 129, 125, 2),
        (128, 64, 128, 4),
        (1, 65, 64, 1),
        (65, 1, 128, 1),
        (37, 113, 64, 4),
    ],
)
@pytest.mark.parametrize(
    "causal,window",
    [
        (False, (-1, -1)),
        (True, (-1, -1)),
        (False, (0, 0)),
        (True, (33, 9)),
        (False, (8, 7)),
        (False, (-1, 2)),
        (False, (2, -1)),
    ],
)
def test_output_and_lse(require_metal, dtype, nq, nk, dim, kv_heads, causal, window):
    torch.manual_seed(112)
    q = torch.randn(2, nq, 4, dim).to(dtype)
    kv = torch.randn(2, nk, 2, kv_heads, dim).to(dtype)
    args = (q, *kv.unbind(2))
    scale = 0.17
    ref, expected_lse = _reference(*(x.float() for x in args), causal, window, scale)
    pt, _ = _reference(*args, causal, window, scale)
    out, lse, mask = flash_attn_kvpacked_func(
        q.to("mps"),
        kv.to("mps"),
        causal=causal,
        window_size=window,
        softmax_scale=scale,
        return_attn_probs=True,
    )
    assert require_metal == [True]
    assert out.dtype == dtype and mask.numel() == 0
    check_tensor_budget("out", out, ref.to(dtype), pt, dtype)
    torch.testing.assert_close(lse.cpu(), expected_lse, atol=2e-5, rtol=2e-5)
    assert not out.cpu().transpose(1, 2)[expected_lse.isinf()].any()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("packed", [True, False])
@pytest.mark.parametrize("scale", [0.0, 0.21])
@pytest.mark.parametrize("dim", [64, 128])
def test_training(require_metal, monkeypatch, dtype, packed, scale, dim):
    """Exercise autograd without LSE and check all gradients independently."""
    monkeypatch.setenv("FLASH_ATTENTION_MPS_METAL_BACKWARD", "1")
    torch.manual_seed(89)
    qkv = torch.randn(2, 129, 3, 4, dim).to(dtype)
    g = torch.randn_like(qkv[:, :, 0])
    window = (31, 5)
    x = qkv.to("mps").requires_grad_()
    if packed:
        out = flash_attn_qkvpacked_func(x, softmax_scale=scale, window_size=window)
    else:
        out = flash_attn_func(
            x[:, :, 0], x[:, :71, 1], x[:, :71, 2], softmax_scale=scale, window_size=window
        )
    assert require_metal == [False]
    grad = torch.autograd.grad(out, x, g.to("mps"))[0]

    def oracle(src):
        src.requires_grad_()
        q, k, v = src.unbind(2)
        if not packed:
            k, v = k[:, :71], v[:, :71]
        y, _ = _reference(q, k, v, False, window, scale)
        return y, torch.autograd.grad(y, src, g.to(src.dtype))[0]

    ref, dref = oracle(qkv.float())
    pt, dpt = oracle(qkv)
    check_tensor_budget("out", out, ref.to(dtype), pt, dtype)
    for name, actual, expected, baseline in zip(
        ("dq", "dk", "dv"), grad.unbind(2), dref.unbind(2), dpt.unbind(2)
    ):
        check_tensor_budget(name, actual, expected.to(dtype), baseline, dtype)


@pytest.mark.parametrize("need_lse", [False, True])
@pytest.mark.parametrize("dim", [64, 128])
def test_preallocated_and_offset(require_metal, need_lse, dim):
    torch.manual_seed(19)
    src = torch.randn(4, 1, 64, 1, dim, dtype=torch.float16)
    q, k, v = src.to("mps")[1:].unbind()
    target = torch.empty_like(q)
    out, lse, _, _ = fa2_backend.fwd(
        q, k, v, target, None, 0.0, None, True, -1, -1, 0.0, False, None, need_lse=need_lse
    )
    assert out is target
    ref, normalizer = _reference(*src[1:].float().unbind(), True, (-1, -1), dim**-0.5)
    torch.testing.assert_close(out.cpu(), ref.half())
    if need_lse:
        torch.testing.assert_close(lse.cpu(), normalizer, atol=2e-5, rtol=2e-5)
    else:
        assert lse.numel() == 0


def test_guards(monkeypatch):
    def fail(*args):
        pytest.fail("ineligible inputs reached the compiler")

    monkeypatch.setattr(metal_forward, "_kernel", fail)
    monkeypatch.setenv(MODE, "1")
    q = torch.randn(1, 64, 4, 64, device="mps", dtype=torch.float16)
    k = q[:, :, :2]
    for a, b, c in [
        (q, k, k.float()),
        (q, k, q),
        (q, k[:, :0], k[:, :0]),
        (q, q[:, :, :3], q[:, :, :3]),
        (q.float(), k.float(), k.float()),
        (q[:, :, :, :32], k[:, :, :, :32], k[:, :, :, :32]),
    ]:
        assert (
            metal_forward.dense_forward(
                a, b, c, causal=True, softmax_scale=None, window_size=(None, None), need_lse=False
            )
            is None
        )
    for kwargs in (dict(softcap=30.0), dict(alibi_slopes=torch.ones(4, device="mps"))):
        assert torch.isfinite(flash_attn_func(q, k, k, **kwargs)).all()
    monkeypatch.setenv(MODE, "0")
    assert torch.isfinite(flash_attn_func(q, k, k)).all()


def test_unavailable_compiler(monkeypatch):
    monkeypatch.setenv(MODE, "1")
    monkeypatch.setattr(metal_forward, "_kernel", lambda *args: None)
    q = torch.randn(1, 64, 1, 64, device="mps", dtype=torch.float16)
    out, lse, _ = flash_attn_func(q, q, q, return_attn_probs=True)
    assert torch.isfinite(out).all() and torch.isfinite(lse).all()


@pytest.mark.parametrize(
    "nq,nk,dim,causal,window,need_lse",
    [
        (2048, 2048, 64, False, (-1, -1), True),
        (2049, 2049, 128, True, (-1, -1), True),
        (2048, 2048, 128, False, (-1, -1), True),
        (2048, 4096, 128, True, (-1, -1), True),
        (2049, 4097, 128, False, (256, 63), False),
        (4096, 2048, 64, True, (-1, -1), False),
        (4097, 2048, 128, True, (-1, -1), False),
    ],
)
def test_automatic_dispatch(require_metal, monkeypatch, nq, nk, dim, causal, window, need_lse):
    """Check a few rows across many tiles, including the first visible causal row."""
    monkeypatch.delenv(MODE, raising=False)
    torch.manual_seed(62)
    q, k, v = [torch.randn(1, n, 1, dim).to(torch.bfloat16) for n in (nq, nk, nk)]
    result = flash_attn_func(
        *(x.to("mps") for x in (q, k, v)),
        causal=causal,
        window_size=window,
        return_attn_probs=need_lse,
    )
    assert require_metal == [need_lse]
    out = result[0] if need_lse else result
    if causal and nq > nk:
        assert not out[:, : nq - nk].any()
    for i in (max(0, nq - nk), nq // 2 + 1, nq - 1):
        aligned = i + nk - nq
        left, right = window
        if causal:
            right = 0
        lo = max(0, aligned - left) if left >= 0 else 0
        hi = min(nk, aligned + right + 1) if right >= 0 else nk
        scores = (q[0, i, 0].float() @ k[0, lo:hi, 0].float().T) * dim**-0.5
        ref = scores.softmax(0) @ v[0, lo:hi, 0].float()
        torch.testing.assert_close(out[0, i, 0].cpu(), ref.bfloat16())
        if need_lse:
            torch.testing.assert_close(
                result[1][0, 0, i].cpu(), scores.logsumexp(0), atol=2e-5, rtol=2e-5
            )


def test_auto_keeps_sdpa(monkeypatch):
    monkeypatch.delenv(MODE, raising=False)

    def fail(*args):
        pytest.fail("automatic dispatch should stay on PyTorch")

    monkeypatch.setattr(metal_forward, "_kernel", fail)
    for nq, nk, dim, causal, window, lse in [
        (2047, 2048, 64, True, (32, 0), True),
        (2048, 2048, 64, True, (-1, -1), False),
        (4096, 4096, 128, False, (-1, -1), False),
        (2048, 4096, 128, True, (-1, -1), False),
        (2048, 2048, 128, False, (256, 256), False),
    ]:
        q, k = [torch.empty(1, n, 1, dim, device="mps", dtype=torch.float16) for n in (nq, nk)]
        assert (
            metal_forward.dense_forward(
                q, k, k, softmax_scale=None, causal=causal, window_size=window, need_lse=lse
            )
            is None
        )
