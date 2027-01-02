"""MPS backend for the FA4 (``flash_attn.cute``) public API.

``flash_attn.cute.interface.flash_attn_func`` / ``flash_attn_varlen_func``
dispatch here for MPS tensors before entering CUDA autograd. Eligible
packed batches use the shared Metal kernels. The differentiable PyTorch
driver handles other layouts and features.

Contract preserved from the CUDA path:

- Both functions always return an ``(out, lse)`` 2-tuple; ``lse`` is ``None``
  when ``return_lse=False``.
- ``lse`` is fp32. With no visible keys it equals the sink logit if supplied,
  otherwise ``-inf``. Unused query positions always get ``-inf``.
- causal/local/window resolution reuses the interface's own
  ``_resolve_causal_local_window`` (flash_attn/cute/interface.py), where -1 is unbounded
  and other negative values are offsets.
- Perf-only knobs (``num_splits``, ``pack_gqa``, ``deterministic``,
  ``min_seqlen_k``, ``max_seqlen_*`` and CUDA scheduling hints) are ignored.
- Genuinely unimplementable features (cute-typed ``score_mod``/``mask_mod``
  callables, block sparsity, paged KV, MLA ``qv``, ``gather_kv_indices``, CUDA
  kernel configs and quantization scales)
  raise ``NotImplementedError`` naming the feature.
"""

from typing import Optional, Tuple

import torch

from flash_attn.mps import metal_backward, metal_forward, metal_varlen
from flash_attn.mps.core import _window_ints, mps_flash_attn_func
from flash_attn.mps.varlen import mps_flash_attn_varlen, varlen_layout

__all__ = ["fa4_mps_flash_attn_func", "fa4_mps_flash_attn_varlen_func"]


def _unsupported(feature):
    raise NotImplementedError(
        f"flash_attn.cute on MPS (Apple Silicon): {feature} is not supported by the "
        "torch-based MPS backend. See docs/apple_silicon/MPS_STATUS.md for the "
        "feature matrix."
    )


def _reject_unsupported(**features):
    for name, value in features.items():
        if (
            name in ("aux_tensors", "aux_scalars")
            and isinstance(value, (tuple, list))
            and not value
        ):
            continue  # empty aux containers are as good as absent
        if value is not None:
            _unsupported(name)


def _resolve_window(causal, window_size):
    """Delegate to the interface's own resolver (single source of the quirks)."""
    from flash_attn.cute.interface import _resolve_causal_local_window

    causal, _local, left, right = _resolve_causal_local_window(
        causal, window_size[0], window_size[1]
    )
    return causal, (left, right)


def fa4_mps_flash_attn_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    qv=None,
    gather_kv_indices=None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Tuple[Optional[int], Optional[int]] = (None, None),
    learnable_sink: Optional[torch.Tensor] = None,
    softcap: float = 0.0,
    num_splits: int = 1,
    pack_gqa: Optional[bool] = None,
    deterministic: bool = False,
    score_mod=None,
    score_mod_bwd=None,
    mask_mod=None,
    aux_tensors=None,
    aux_scalars=None,
    block_sparse_tensors=None,
    block_sparse_tensors_bwd=None,
    return_lse: bool = False,
    config=None,
    scales=None,
):
    """MPS twin of flash_attn.cute.interface.flash_attn_func. Returns (out, lse)."""
    _reject_unsupported(
        config=config,
        scales=scales,
        qv=qv,
        gather_kv_indices=gather_kv_indices,
        score_mod=score_mod,
        score_mod_bwd=score_mod_bwd,
        mask_mod=mask_mod,
        aux_tensors=aux_tensors,
        aux_scalars=aux_scalars,
        block_sparse_tensors=block_sparse_tensors,
        block_sparse_tensors_bwd=block_sparse_tensors_bwd,
    )
    causal, window = _resolve_window(causal, window_size)
    return mps_flash_attn_func(
        q,
        k,
        v,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window,
        softcap=softcap,
        learnable_sink=learnable_sink,
        return_lse=return_lse,
    )


class _PackedMetal(torch.autograd.Function):
    """FA4 packed outputs share one backward, including gradients through LSE."""

    @staticmethod
    def forward(ctx, q, k, v, cu_q, cu_k, layout, lengths, options, return_lse):
        result = metal_forward.varlen_forward(
            q,
            k,
            v,
            cu_q,
            cu_k,
            *lengths,
            **options,
            need_lse=return_lse,
            negative_empty_lse=True,
        )
        if result is None:
            # Let the caller build the original differentiable graph outside forward.
            return None, None
        # Inference tensors (often cached offsets) lack version counters
        # and cannot be saved by autograd. Snapshot just those tensors.
        if any(ctx.needs_input_grad[:3]):
            ctx.save_for_backward(
                *(x.clone() if x.is_inference() else x for x in (q, k, v, cu_q, cu_k))
            )
        ctx.layout = layout
        ctx.lengths = lengths
        ctx.options = options
        ctx.set_materialize_grads(False)
        return result

    @staticmethod
    def backward(ctx, dout, dlse):
        q, k, v, cu_q, cu_k = ctx.saved_tensors
        if dout is None:
            dout = torch.zeros_like(q)
        grads = None
        if not torch.is_grad_enabled():
            grads = metal_backward.varlen_backward(
                dout,
                q,
                k,
                v,
                cu_q,
                cu_k,
                *ctx.lengths,
                **ctx.options,
                dlse=dlse,
            )
        if grads is None:
            # A missing backward pipeline must not drop either output's gradient.
            # Reuse the validated offsets and keep the original graph for higher derivatives.
            create_graph = torch.is_grad_enabled()
            with torch.enable_grad():
                inputs = [
                    x.view_as(x)
                    if create_graph and x.requires_grad
                    else x.detach().requires_grad_()
                    for x in (q, k, v)
                ]
                out, lse = mps_flash_attn_varlen(
                    *inputs, _layout=ctx.layout, return_lse=dlse is not None, **ctx.options
                )
                outputs = (out,) if dlse is None else (out, lse)
                upstream = (dout,) if dlse is None else (dout, dlse)
                grads = torch.autograd.grad(outputs, inputs, upstream, create_graph=create_graph)
        return tuple(g.to(q.dtype) for g in grads) + (None,) * 6


def fa4_mps_flash_attn_varlen_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    qv=None,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    min_seqlen_k: Optional[int] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    gather_kv_indices=None,
    page_table=None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Tuple[Optional[int], Optional[int]] = (None, None),
    learnable_sink: Optional[torch.Tensor] = None,
    softcap: float = 0.0,
    num_splits: int = 1,
    pack_gqa: Optional[bool] = None,
    deterministic: bool = False,
    score_mod=None,
    score_mod_bwd=None,
    mask_mod=None,
    block_sparse_tensors=None,
    aux_tensors=None,
    aux_scalars=None,
    return_lse: bool = False,
    config=None,
    scales=None,
):
    """MPS twin of flash_attn.cute.interface.flash_attn_varlen_func.

    Supports packed 3D q/k/v with cu_seqlens (optionally capped by seqused_*)
    and batched 4D tensors with seqused_*. Returns (out, lse) with the FA4
    layouts: out like q; lse (nheads, total_q) for packed q, (batch, nheads,
    seqlen_q) for batched q.
    """
    _reject_unsupported(
        config=config,
        scales=scales,
        qv=qv,
        gather_kv_indices=gather_kv_indices,
        page_table=page_table,
        score_mod=score_mod,
        score_mod_bwd=score_mod_bwd,
        mask_mod=mask_mod,
        aux_tensors=aux_tensors,
        aux_scalars=aux_scalars,
        block_sparse_tensors=block_sparse_tensors,
    )
    causal, window = _resolve_window(causal, window_size)
    if (
        q.dim() == 4
        and cu_seqlens_q is None
        and cu_seqlens_k is None
        and seqused_q is None
        and seqused_k is None
    ):
        # No varlen metadata at all: this is dense attention.
        return mps_flash_attn_func(
            q,
            k,
            v,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window,
            softcap=softcap,
            learnable_sink=learnable_sink,
            return_lse=return_lse,
        )
    layout = varlen_layout(q, k, cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k)
    window = _window_ints(window)
    # FA4 treats negative sides other than -1 as offsets. Metal treats
    # every negative side as unbounded. The resolver already removed -1.
    if (
        softcap == 0.0
        and learnable_sink is None
        and not isinstance(softmax_scale, torch.Tensor)
        and all(side is None or side >= 0 for side in window)
        and metal_varlen.can_pack(layout, q, k, v)
        and cu_seqlens_q.dtype in (torch.int32, torch.int64)
        and cu_seqlens_k.dtype in (torch.int32, torch.int64)
    ):
        lengths = metal_varlen.native_lengths(
            layout, causal=causal, window_size=window, need_lse=return_lse
        )
        # Keep PyTorch's saved forward graph when its backward is preferred.
        training = torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v))
        if lengths is not None and training:
            lengths = metal_varlen.native_lengths(
                layout, causal=causal, window_size=window, backward_dim=q.size(-1)
            )
        if lengths is not None:
            options = dict(causal=causal, window_size=window, softmax_scale=softmax_scale)
            out, lse = _PackedMetal.apply(
                q, k, v, cu_seqlens_q, cu_seqlens_k, layout, lengths, options, return_lse
            )
            if out is not None:
                return out, lse
    return mps_flash_attn_varlen(
        q,
        k,
        v,
        _layout=layout,
        seqused_q=seqused_q,
        seqused_k=seqused_k,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window,
        softcap=softcap,
        learnable_sink=learnable_sink,
        return_lse=return_lse,
    )
