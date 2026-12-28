"""Exercise the tiled Metal backward through FA2 and check its dispatch guards."""

import pytest
import torch

from checks import check_tensor_budget
from flash_attn import flash_attn_func, flash_attn_kvpacked_func, flash_attn_qkvpacked_func
from flash_attn.cute.testing import attention_ref
from flash_attn.mps import metal_backward

if not torch.backends.mps.is_available():
    pytest.skip("MPS not available", allow_module_level=True)

MODE = "FLASH_ATTENTION_MPS_METAL_BACKWARD"


def _check_public_grads(inputs, g, actual, causal, window_size=(None, None)):
    dtype = g.dtype

    def oracle(upcast):
        leaves = [x.detach().requires_grad_() for x in inputs]
        out, _ = attention_ref(
            *leaves, causal=causal, window_size=window_size, upcast=upcast, reorder_ops=not upcast
        )
        return torch.autograd.grad(out, leaves, g)

    for name, grad, ref, pt in zip(("dq", "dk", "dv"), actual, oracle(True), oracle(False)):
        check_tensor_budget(name, grad, ref, pt, dtype)


@pytest.fixture
def require_metal(monkeypatch):
    """Fail if a public API test silently takes the PyTorch fallback."""
    if not hasattr(torch.mps, "compile_shader"):
        pytest.skip("torch.mps.compile_shader unavailable")
    monkeypatch.setenv(MODE, "1")
    calls = []
    original = metal_backward.dense_backward

    def record(*args, **kwargs):
        grads = original(*args, **kwargs)
        calls.append(grads is not None)
        return grads

    monkeypatch.setattr(metal_backward, "dense_backward", record)
    yield
    assert calls == [True]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("packed", [True, False])
@pytest.mark.parametrize(
    "dim,length",
    [(64, 96), (128, 96), (128, 128), (125, 128), (64, 7), (64, 33), (128, 63), (125, 65)],
)
def test_public_backward(require_metal, dtype, causal, packed, dim, length):
    """Cover both tile widths and FA2 padding an odd head size to 128."""
    torch.manual_seed(19)
    qkv = torch.randn(2, length, 3, 3, dim).to(dtype)
    g = torch.randn_like(qkv[:, :, 0])

    if packed:
        inputs = qkv.to("mps").requires_grad_()
        out = flash_attn_qkvpacked_func(inputs, causal=causal)
        actual = torch.autograd.grad(out, inputs, g.to("mps"))[0].unbind(2)
    else:
        inputs = [x.contiguous().to("mps").requires_grad_() for x in qkv.unbind(2)]
        out = flash_attn_func(*inputs, causal=causal)
        actual = torch.autograd.grad(out, inputs, g.to("mps"))
    _check_public_grads(qkv.unbind(2), g, actual, causal)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("packed", [True, False])
@pytest.mark.parametrize(
    "dim,length,q_heads,kv_heads",
    [
        (64, 96, 6, 2),
        (128, 128, 8, 2),
        (128, 96, 4, 1),
        (64, 128, 8, 1),
        (64, 31, 6, 2),
        (64, 97, 8, 1),
        (128, 127, 8, 2),
        (128, 144, 4, 1),
    ],
)
def test_grouped_backward(require_metal, dtype, causal, packed, dim, length, q_heads, kv_heads):
    """Check per-query dQ and the sum of each group's dK and dV across two batches."""
    torch.manual_seed(37)
    q = torch.randn(2, length, q_heads, dim).to(dtype)
    kv = torch.randn(2, length, 2, kv_heads, dim).to(dtype)
    g = torch.randn_like(q)

    qm = q.to("mps").requires_grad_()
    if packed:
        kvm = kv.to("mps").requires_grad_()
        out = flash_attn_kvpacked_func(qm, kvm, causal=causal)
        dq, dkv = torch.autograd.grad(out, (qm, kvm), g.to("mps"))
        actual = (dq, *dkv.unbind(2))
    else:
        inputs = (qm, *(x.contiguous().to("mps").requires_grad_() for x in kv.unbind(2)))
        out = flash_attn_func(*inputs, causal=causal)
        actual = torch.autograd.grad(out, inputs, g.to("mps"))
    _check_public_grads((q, *kv.unbind(2)), g, actual, causal)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "dim,length,kv_heads", [(64, 96, 4), (64, 129, 2), (128, 128, 2), (128, 159, 1)]
)
@pytest.mark.parametrize(
    "causal,window",
    [
        (True, (1, 9)),
        (True, (32, -1)),
        (False, (0, 0)),
        (False, (7, 2)),
        (False, (31, 65)),
        (False, (-1, 3)),
        (False, (4, -1)),
    ],
)
def test_window_backward(require_metal, dtype, dim, length, kv_heads, causal, window):
    """Exercise both tile widths and asymmetric, causal and unbounded sides."""
    torch.manual_seed(31)
    q, k, v, g = [torch.randn(2, length, h, dim).to(dtype) for h in (4, kv_heads, kv_heads, 4)]
    qm = q.to("mps").requires_grad_()
    kv = torch.stack((k, v), dim=2).to("mps").requires_grad_()
    out = flash_attn_kvpacked_func(qm, kv, causal=causal, window_size=window)
    dq, dkv = torch.autograd.grad(out, (qm, kv), g.to("mps"))
    dk, dv = dkv.unbind(2)
    bounds = tuple(None if w < 0 else w for w in window)
    _check_public_grads((q, k, v), g, (dq, dk, dv), causal, bounds)
    if window == (0, 0):
        assert not dq.any() and not dk.any()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("scale,causal", [(0.0, True), (0.21, True), (0.21, False)])
@pytest.mark.parametrize("dim", [64, 128])
def test_long_backward(monkeypatch, dtype, scale, causal, dim):
    """Test raw fp32 accumulators, custom scaling and contiguous offset views."""
    if not hasattr(torch.mps, "compile_shader"):
        pytest.skip("torch.mps.compile_shader unavailable")
    monkeypatch.delenv(MODE, raising=False)
    if dim == 128 and not causal:
        monkeypatch.setenv(MODE, "1")
    torch.manual_seed(47)
    length = 2048 if causal else 4096
    src = torch.randn(4, 1, length, 1, dim).to(dtype)
    q, k, v, g = src.float().requires_grad_().unbind()
    # Explicit softmax keeps scale=0 well-defined. CPU SDPA on PyTorch
    # 2.16 returns NaNs in dV for that causal case.
    scores = (q[:, :, 0] @ k[:, :, 0].transpose(-1, -2)) * scale
    if causal:
        scores = scores.masked_fill(
            torch.ones(length, length, dtype=torch.bool).triu(1), -torch.inf
        )
    out = (scores.softmax(-1) @ v[:, :, 0]).unsqueeze(2)
    ref = torch.autograd.grad(out, (q, k, v), g)
    q, k, v, g = src.to("mps").unbind()
    result = metal_backward.dense_backward(g, q, k, v, causal=causal, softmax_scale=scale)
    assert result is not None
    for actual, expected in zip(result, ref):
        torch.testing.assert_close(actual.cpu(), expected, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("dim,dtype", [(64, torch.float16), (128, torch.bfloat16)])
def test_grouped_default(monkeypatch, dim, dtype):
    """Real dispatch threshold and custom scale, with explicitly repeated KV on CPU."""
    if not hasattr(torch.mps, "compile_shader"):
        pytest.skip("torch.mps.compile_shader unavailable")
    monkeypatch.delenv(MODE, raising=False)
    torch.manual_seed(51)
    q, k, v, g = [torch.randn(1, 2048, h, dim).to(dtype) for h in (8, 2, 2, 8)]
    leaves = [x.float().requires_grad_() for x in (q, k, v)]
    out = torch.nn.functional.scaled_dot_product_attention(
        leaves[0].transpose(1, 2),
        *(x.transpose(1, 2).repeat_interleave(4, dim=1) for x in leaves[1:]),
        is_causal=True,
        scale=0.125,
    ).transpose(1, 2)
    ref = torch.autograd.grad(out, leaves, g.float())
    result = metal_backward.dense_backward(
        *(x.to("mps") for x in (g, q, k, v)), causal=True, softmax_scale=0.125
    )
    assert result is not None
    for grad, expected in zip(result, ref):
        torch.testing.assert_close(grad.cpu(), expected, atol=3e-5, rtol=3e-5)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_single_token(require_metal, dtype):
    torch.manual_seed(21)
    q, k, v, g = [torch.randn(2, 1, 3, 64, dtype=dtype, device="mps") for _ in range(4)]
    dq, dk, dv = metal_backward.dense_backward(g, q, k, v, causal=True, softmax_scale=None)
    assert not dq.any() and not dk.any()
    assert torch.equal(dv, g.float())


@pytest.mark.parametrize("dim,length,causal", [(64, 4097, False), (128, 2049, True)])
def test_partial_tile_default(monkeypatch, dim, length, causal):
    """Only the last query contributes. Extra zero keys would dominate the negative logits."""
    if not hasattr(torch.mps, "compile_shader"):
        pytest.skip("torch.mps.compile_shader unavailable")
    monkeypatch.delenv(MODE, raising=False)
    torch.manual_seed(42)
    q = -torch.ones(1, length, 1, dim, dtype=torch.float16)
    k = torch.rand_like(q) + 0.5
    v = torch.randn_like(q)
    g = torch.zeros_like(q)
    g[:, -1] = torch.randn_like(g[:, -1])
    # For equal lengths the last query sees every key under either mask.
    leaves = [x.float().requires_grad_() for x in (q[:, -1:], k, v)]
    last, keys, values = leaves
    weights = (last[:, :, 0] @ keys[:, :, 0].transpose(1, 2)).softmax(-1)
    out = weights @ values[:, :, 0]
    ref = torch.autograd.grad(out, leaves, g[:, -1:, 0].float())
    result = metal_backward.dense_backward(
        *(t.to("mps") for t in (g, q, k, v)), causal=causal, softmax_scale=1.0
    )
    assert result is not None
    dq, dk, dv = result
    assert not dq[:, :-1].any()
    for grad, expected in zip((dq[:, -1:], dk, dv), ref):
        torch.testing.assert_close(grad.cpu(), expected, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize(
    "dim,length,causal,window,index",
    [
        (64, 1024, True, (1, 11), 33),
        (128, 1025, False, (13, 32), 63),
        (64, 1025, False, (65, 7), 1024),
    ],
)
def test_window_default(monkeypatch, dim, length, causal, window, index):
    """Check inclusive ends and zero gradients outside one query's visible slice."""
    if not hasattr(torch.mps, "compile_shader"):
        pytest.skip("torch.mps.compile_shader unavailable")
    monkeypatch.delenv(MODE, raising=False)
    torch.manual_seed(114)
    q, k, v = [torch.randn(1, length, 1, dim).half() for _ in range(3)]
    g = torch.zeros_like(q)
    g[:, index] = torch.randn_like(g[:, index])
    left, right = window
    lo, hi = max(0, index - left), min(length, index + 1 + (0 if causal else right))
    leaves = [x.float().requires_grad_() for x in (q, k, v)]
    qr, kr, vr = leaves
    scores = (qr[:, index : index + 1, 0] @ kr[:, lo:hi, 0].transpose(1, 2)) * 0.17
    out = scores.softmax(-1) @ vr[:, lo:hi, 0]
    ref = torch.autograd.grad(out, leaves, g[:, index : index + 1, 0].float())

    result = metal_backward.dense_backward(
        *(x.to("mps") for x in (g, q, k, v)),
        causal=causal,
        softmax_scale=0.17,
        window_size=tuple(torch.tensor(w) for w in window),
    )
    assert result is not None
    for actual, expected in zip(result, ref):
        torch.testing.assert_close(actual.cpu(), expected, atol=2e-5, rtol=2e-5)
    for grad in result[1:]:
        assert not grad[:, :lo].any() and not grad[:, hi:].any()


def test_fallback(monkeypatch):
    def should_not_compile(*args):
        pytest.fail("ineligible shape reached the Metal compiler")

    monkeypatch.setattr(metal_backward, "_kernel", should_not_compile)

    def check(
        length,
        dim=64,
        dtype=torch.float16,
        kv_heads=2,
        kv_length=None,
        q_heads=2,
        window=(None, None),
    ):
        q = torch.empty(1, length, q_heads, dim, dtype=dtype, device="mps")
        k = torch.empty(1, kv_length or length, kv_heads, dim, dtype=dtype, device="mps")
        assert (
            metal_backward.dense_backward(
                q, q, k, k, causal=False, softmax_scale=None, window_size=window
            )
            is None
        )

    monkeypatch.setenv(MODE, "0")
    check(4096)
    monkeypatch.delenv(MODE, raising=False)
    check(1024)
    check(1023, window=(256, 0))
    check(1024, window=(256, 256))
    check(4096, dim=128, window=(4096, 4096))
    check(2048)
    check(4096, dim=128)
    check(4095)
    check(4097, dim=128)
    monkeypatch.setenv(MODE, "1")
    check(0)
    check(128, dim=96)
    check(144, dim=128, kv_length=143)
    check(128, dtype=torch.float32)
    check(128, kv_heads=3)
    check(128, q_heads=6, kv_heads=4)
    check(128, kv_heads=0)
    check(128, kv_length=256)
    check(128, kv_length=256, window=(8, 7))


def test_unavailable_compiler(monkeypatch):
    monkeypatch.setenv(MODE, "1")
    monkeypatch.setattr(metal_backward, "_kernel", lambda dtype, dim, length, windowed: None)
    q = torch.randn(1, 64, 1, 64, device="mps", dtype=torch.float16, requires_grad=True)
    out = flash_attn_func(q, q, q, causal=True)
    grad = torch.autograd.grad(out.sum(), q)[0]
    assert torch.isfinite(grad).all() and grad.abs().max() > 0
