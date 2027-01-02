"""Select native packed or grouped dense Metal kernels for packed attention on MPS."""

import os
from typing import NamedTuple

import torch

from flash_attn.mps import metal_backward, metal_forward
from flash_attn.mps.metal_common import narrow_packed_window, window_bounds


# Bound per-call launches. The benchmark includes 32 distinct shapes.
_MAX_GROUPS = 32


class _Spans(NamedTuple):
    """Equal-length slices on the packed token axis, in original batch order."""

    starts: list
    length: int

    def view(self, x):
        start = self.starts[0]
        count = len(self.starts)
        # All spans have positive length, so equality excludes any intervening group.
        if self.starts[-1] - start == (count - 1) * self.length:
            return x.narrow(0, start, count * self.length).unflatten(0, (count, self.length))
        return None

    def gather(self, x):
        view = self.view(x)
        if view is not None:
            return view
        return torch.stack([x.narrow(0, i, self.length) for i in self.starts])

    def store(self, dst, src):
        # Split the destination token axis so strided packed gradients stay views.
        view = self.view(dst)
        if view is not None:
            view.copy_(src)
        else:
            for start, part in zip(self.starts, src.unbind()):
                dst.narrow(0, start, self.length).copy_(part)


def _group_spans(layout):
    """Pair Q and KV by logical sequence, never by independent length sorts."""
    if all(
        lengths.count(lengths[0]) == layout.batch for lengths in (layout.q_fulls, layout.k_fulls)
    ):
        # Uniform batches already supply both complete lists of starts.
        return [
            (_Spans(layout.q_starts, layout.q_fulls[0]), _Spans(layout.k_starts, layout.k_fulls[0]))
        ]

    pairs = {}
    for nq, nk, sq, sk in zip(layout.q_fulls, layout.k_fulls, layout.q_starts, layout.k_starts):
        key = (nq, nk)
        if key not in pairs:
            if len(pairs) == _MAX_GROUPS:
                return None
            pairs[key] = (_Spans([], nq), _Spans([], nk))
        qs, ks = pairs[key]
        qs.starts.append(sq)
        ks.starts.append(sk)
    return pairs.values()


def can_pack(layout, q, k, v):
    return (
        q.device.type == "mps"
        and q.dtype in (torch.float16, torch.bfloat16)
        and q.size(-1) in (64, 128)
        and layout.fully_packed(q, k, v)
    )


def _prefer_native(layout, need_lse, max_q, max_k, *, causal, window_size, backward_dim=None):
    longest = max(max_q, max_k)
    if layout.batch < 8 or longest > 1024:
        return False
    if longest <= 256:
        return len(set(zip(layout.q_fulls, layout.k_fulls))) >= 8

    # For longer sequences only replace the PyTorch path above the group
    # cap. Requested LSE avoids a separate normalizer pass in forward.
    if layout.batch <= _MAX_GROUPS:
        return False
    bounds = window_bounds(max_q, max_k, causal, window_size)
    causal_backward = backward_dim == 64 and causal and longest <= 512
    if not (need_lse or causal_backward or narrow_packed_window(max_q, max_k, bounds)):
        return False
    return len(set(zip(layout.q_fulls, layout.k_fulls))) > _MAX_GROUPS


def native_lengths(layout, *, causal, window_size, need_lse=False, backward_dim=None):
    """Choose native packed dispatch for an eligible layout in either API."""
    direction = "FORWARD" if backward_dim is None else "BACKWARD"
    if os.getenv(f"FLASH_ATTENTION_MPS_METAL_{direction}") == "0":
        return None
    mode = os.getenv(f"FLASH_ATTENTION_MPS_METAL_VARLEN_{direction}", "auto")
    if mode == "0":
        return None
    maxima = max(layout.q_fulls), max(layout.k_fulls)
    if mode == "1" or _prefer_native(
        layout, need_lse, *maxima, causal=causal, window_size=window_size, backward_dim=backward_dim
    ):
        return maxima
    return None


def _groups(layout, q, mode, *, causal, window_size, backward, need_lse=False):
    """Check the whole pass before gathering inputs or launching any group."""
    groups = _group_spans(layout)
    if not groups or mode == "1" or len(groups) == 1:
        # Uniform batches still use the dense kernel's own selection.
        return groups
    for qs, ks in groups:
        nq, nk = qs.length, ks.length
        bounds = window_bounds(nq, nk, causal, window_size)
        left, right, windowed = bounds
        # Avoid padding and the per-batch mask on short mixed self-attention.
        # See bench_varlen.py --mixed. Keep dense thresholds for longer inputs.
        if nq == nk and 128 <= nq < 2048 and (nq <= 1024 or (windowed and left + right + 1 <= 512)):
            continue
        if backward:
            if not metal_backward.use_by_default(nq, nk, q.size(-1), bounds):
                return None
        elif not metal_forward.use_by_default(nq, nk, bounds, need_lse):
            return None
    return groups


def packed_forward(layout, q, k, v, cu_q, cu_k, *, causal, softmax_scale, window_size, need_lse):
    mode = os.getenv("FLASH_ATTENTION_MPS_METAL_FORWARD", "auto")
    if mode == "0" or not can_pack(layout, q, k, v):
        return None
    lengths = native_lengths(layout, causal=causal, window_size=window_size, need_lse=need_lse)
    if lengths is not None:
        result = metal_forward.varlen_forward(
            q,
            k,
            v,
            cu_q,
            cu_k,
            *lengths,
            causal=causal,
            softmax_scale=softmax_scale,
            window_size=window_size,
            need_lse=need_lse,
        )
        if result is not None:
            return result

    groups = _groups(
        layout, q, mode, causal=causal, window_size=window_size, backward=False, need_lse=need_lse
    )
    if not groups:
        return None
    mixed = len(groups) > 1
    out = q.new_empty(q.shape) if mixed else None
    lse = q.new_empty((q.size(1), q.size(0)), dtype=torch.float32) if mixed and need_lse else None
    for qs, ks in groups:
        result = metal_forward.dense_forward(
            qs.gather(q),
            ks.gather(k),
            ks.gather(v),
            causal=causal,
            softmax_scale=softmax_scale,
            window_size=window_size,
            need_lse=need_lse,
            grouped=mixed,
        )
        if result is None:
            return None
        dense_out, dense_lse = result
        # Metal already emits FA2's +inf for fully masked queries.
        if not mixed:
            lse = dense_lse.transpose(0, 1).flatten(1) if need_lse else None
            return dense_out.flatten(0, 1), lse
        qs.store(out, dense_out)
        if need_lse:
            qs.store(lse.T, dense_lse.transpose(1, 2))
    return out, lse


@torch.no_grad()
def packed_backward(
    layout, dout, q, k, v, cu_q, cu_k, destinations, *, causal, softmax_scale, window_size
):
    mode = os.getenv("FLASH_ATTENTION_MPS_METAL_BACKWARD", "auto")
    if mode == "0" or not can_pack(layout, q, k, v):
        return False
    lengths = native_lengths(
        layout, causal=causal, window_size=window_size, backward_dim=q.size(-1)
    )
    if lengths is not None:
        grads = metal_backward.varlen_backward(
            dout,
            q,
            k,
            v,
            cu_q,
            cu_k,
            *lengths,
            causal=causal,
            softmax_scale=softmax_scale,
            window_size=window_size,
        )
        if grads is not None:
            for dst, grad in zip(destinations, grads):
                dst.copy_(grad)
            return True
    groups = _groups(layout, q, mode, causal=causal, window_size=window_size, backward=True)
    if not groups:
        return False
    for qs, ks in groups:
        grads = metal_backward.dense_backward(
            qs.gather(dout),
            qs.gather(q),
            ks.gather(k),
            ks.gather(v),
            causal=causal,
            softmax_scale=softmax_scale,
            window_size=window_size,
            grouped=len(groups) > 1,
        )
        if grads is None:
            # The PyTorch fallback overwrites all three buffers for the entire batch.
            return False
        for spans, dst, grad in zip((qs, ks, ks), destinations, grads):
            spans.store(dst, grad)
    return True
