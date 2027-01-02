# FlashAttention on Apple Silicon (MPS) — Status

The MPS backend tracks upstream `928cdea`. The [installation steps](../../README.md#apple-silicon-metalmps-support)
cover both packages. On macOS the root wheel uses the MPS build of PyTorch
and skips the CUDA extension and submodules.

## December 2026 update

- FA4 accepts `None` or `-1` for an unbounded side of a local window. Other
  negative offsets can select earlier or later keys. An empty interval masks
  every key. The MPS adapter uses the same resolver as the CUDA path.
- FA4 now differentiates the per-head sink logit through both output and
  log-sum-exp (LSE). Each query chunk contributes to an fp32 gradient.
  If a real query has no visible keys, the output is zero and LSE equals the
  sink logit when supplied. Unused query slots always have LSE of `-inf`.
- FA2 and FA4 preserve the gradient connection for empty packed queries.
  FA2 checks the length of `cache_batch_idx` before indexing or writing the cache.
- Explicit FA4 CUDA kernel configs and quantization scales raise
  `NotImplementedError`. Scheduler hints have no effect on MPS.

## What this is

The MPS backend shares a PyTorch implementation across FA2 and FA4 in
`flash_attn/mps/core.py`. FA2 can independently select a
[fused Metal forward](#fused-metal-forward) and [backward](#fused-metal-backward)
for long dense sequences. Mixed-length [packed batches](#mixed-length-packed-batches)
also have native forward and backward kernels. Both passes accumulate in fp32 and use CPU
references for gradient tests in `tests/mps/`.

For standard masks the PyTorch forward computes `out` with PyTorch SDPA and any
requested `lse` in a separate streaming fp32 pass. The PyTorch backward
can differentiate SDPA in query chunks using the same masks and biases as
the forward. The online softmax implementation also handles softcap,
ALiBi in the forward, learnable sinks, fp32 and gradients through LSE.

| Seam                                    | Entry points                                                                                                            | Adapter                                                                                                                                         |
| --------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| **FA2** — what third-party code imports | `from flash_attn import flash_attn_func, flash_attn_varlen_func, flash_attn_qkvpacked_func, …, flash_attn_with_kvcache` | `flash_attn/mps/fa2_backend.py` (implements the five-function `flash_attn_2_cuda` ABI: `fwd`, `bwd`, `varlen_fwd`, `varlen_bwd`, `fwd_kvcache`) |
| **FA4** — the modern API                | `from flash_attn.cute import flash_attn_func, flash_attn_varlen_func`                                                   | `flash_attn/mps/fa4_backend.py` (packed Metal autograd or the differentiable PyTorch driver)                                          |

## The one deliberate behavioral divergence: masked-row `lse`

For rows **without a sink** whose keys are **all masked out** (e.g. causal with
`seqlen_q > seqlen_k`, or a narrow sliding window), the two generations of
CUDA kernels genuinely disagree, and each MPS seam matches _its own_
generation:

| API                                     | `lse` on fully-masked rows | Matches                                                           |
| --------------------------------------- | -------------------------- | ----------------------------------------------------------------- |
| FA2 (`flash_attn.flash_attn_interface`) | **`+inf`**                 | CUDA kernel, non-split path (`csrc/flash_attn/src/softmax.h:180`) |
| FA4 (`flash_attn.cute`)                 | **`-inf`**                 | CuTe kernel (`flash_attn/cute/softmax.py:225`)                    |

The PyTorch core emits `-inf` and the FA2 adapter flips the sign. Packed
Metal writes the requested sign directly. `out` is
exactly `0` on those rows in both seams, gradients are exactly `0`, and no NaN
appears anywhere, forward or backward. Pinned by
`tests/mps/test_fa2_seam.py::test_fa2_lse_masked_rows_plus_inf` and
`tests/mps/test_fa4_seam.py::test_fa4_lse_masked_rows_minus_inf`.

## Feature matrix — FA2 seam (`from flash_attn import …`)

✅ supported (parity-tested) · 🟡 degraded (correct but slow / caveats) · ❌ unsupported (raises `NotImplementedError`)

| Feature                                                                                          | Status | Notes                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| ------------------------------------------------------------------------------------------------ | ------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| forward, fp16 / bf16 / fp32 | ✅ | [Fused Metal](#fused-metal-forward) for eligible fp16/bf16 inputs. The PyTorch fallback uses SDPA and streams fp32 LSE when requested, or runs the chunked core. |
| causal (bottom-right aligned), MHA / GQA / MQA                                                   | ✅     |                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| **backward / training** | 🟡 | [Fused Metal](#fused-metal-backward) on eligible dense and packed inputs, otherwise direct SDPA or Q-chunked recomputation. The backend fills preallocated gradients in place, including the views used by packed variants. Single-key attention preserves exact zero dQ and dK. |
| sliding window / local attention (`window_size`)                                                 | ✅     | FA2 encoding (negative = infinite) translated at the seam                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| softcap                                                                                          | ✅     |                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| ALiBi (`alibi_slopes`, `(h,)` or `(b, h)`)                                                       | ✅     | for causal ALiBi the CUDA kernel uses a row-shifted bias; output and gradients are identical, `lse` differs by a per-row constant                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| custom `softmax_scale`                                                                           | ✅     |                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| head dims: anything ≥ 1 that fits memory                                                         | ✅     | no multiple-of-8 kernel constraint (the interface still pads to 8 before calling; harmless)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| **varlen** (`flash_attn_varlen_func`, `…_qkvpacked_func`, `…_kvpacked_func`) | 🟡 | [Uniform](#uniform-packed-batches) and [mixed-length batches](#mixed-length-packed-batches) can use Metal in both passes. The PyTorch fallback supports `seqused_k` and chooses between a padded batch and a per-sequence loop. FP16/BF16 training skips the separate normalizer pass unless `return_attn_probs=True`. |
| `flash_attn_with_kvcache` (append + attend, `cache_seqlens`, `cache_batch_idx`, `cache_leftpad`) | 🟡     | in-place cache append matches CUDA (vectorized `index_put_`); attention is **one batched call** with per-batch `cache_seqlens`/`cache_leftpad` tail/head masking (Phase 3a — was a per-batch Python loop; 7.7x faster at decode shapes; ragged lengths are faster still). No backward (same as CUDA). Phase 3b: masked-SDPA `out` + streaming fp32 lse. Phase 3c: the lse pass is skipped unless `return_softmax_lse=True` (there is no backward here, so nothing else can read it) — decode b=32/cache-4096/hd128 runs at 1.9 ms uniform / 0.9 ms ragged (was 3.7/4.1 ms in 3b, 6.4 in 3a, 52.4 in Phase 2; raw batched-SDPA bound 0.5 ms)                                        |
| `deterministic`, `num_splits`, `zero_tensors`                                                    | ✅     | accepted and **ignored** — perf/legacy knobs, not semantics. (The math here is deterministic anyway.)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| **dropout (`dropout_p > 0`)**                                                                    | ❌     | raises. FA2's dropout mask comes from the CUDA Philox RNG _inside_ the kernel and is reproduced from `rng_state` in the backward. That RNG cannot be bit-matched on MPS, and a torch-side mask that can't be reproduced exactly in the recompute-based backward would produce **silently wrong gradients** — the exact failure mode this port exists to prevent. Set `dropout_p=0.0`                                                                                                                                                                                                                                                                                               |
| `return_attn_probs` / `S_dmask`                                                                  | ❌     | with `dropout_p == 0` it behaves exactly like CUDA: returns `(out, softmax_lse, empty S_dmask)` — the lse is real (Phase 3c pins this). Actual attention probabilities are never produced (S_dmask is only meaningful with dropout, whose parametrizations raise; the encoding is kernel-internal)                                                                                                                                                                                                                                                                                                                                                                                 |
| paged KV cache (`block_table`)                                                                   | ❌     | raises                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| rotary embedding inside `fwd_kvcache` (`rotary_cos/sin`)                                         | ❌     | raises — apply rotary to q/k _before_ calling. (The in-repo rotary oracle needs triton, which doesn't exist on macOS)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| `leftpad_k` in `varlen_fwd`                                                                      | ❌     | raises (not reachable from the public API; `cache_leftpad` in kvcache **is** supported)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `torch.compile` capture of the `flash_attn::*` custom ops                                        | ❌     | on MPS the interface calls the Python implementations directly, bypassing `torch.ops` — the custom-op layer runs its backend impl below the Autograd dispatch key, which breaks the recompute-based backward. Eager semantics are identical                                                                                                                                                                                                                                                                                                                                                                                                                                        |

## Feature matrix — FA4 seam (`from flash_attn.cute import …`)

| Feature                                                                                                                                                                                       | Status  | Notes                                                                                                                                   |
| --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| forward + backward, fp16 / bf16 / fp32                                                                                                                                                        | ✅ / 🟡 | Eligible packed FP16/BF16 batches use [Metal](#fa4-packed-metal). The PyTorch core covers other inputs. |
| `(out, lse)` 2-tuple contract (also when `return_lse=False` → `(out, None)`)                                                                                                                  | ✅      |                                                                                                                                         |
| causal, GQA/MQA, `window_size` (None or -1 = unbounded, other negative values are offsets) | ✅      |                                                                                                                                         |
| softcap, `learnable_sink`, custom `softmax_scale`                                                                                                                                             | ✅      |                                                                                                                                         |
| gradients through `lse` (dlse)                                                                                                                                                                | ✅      | Both native packed Metal and PyTorch propagate gradients through LSE.                                                       |
| varlen: packed 3D + `cu_seqlens_{q,k}` (± `seqused_{q,k}` caps)                                                                                                                               | 🟡      | Native packed Metal or the PyTorch driver. LSE has shape `(nheads, total_q)`.                             |
| varlen: batched 4D + `seqused_{q,k}`                                                                                                                                                          | 🟡      | rows past `seqused_q` are zero-filled with `lse = -inf`                                                                                 |
| `num_splits`, `pack_gqa`, `deterministic`, `max_seqlen_*`, `min_seqlen_k`                                                                                                                     | ✅      | accepted and ignored (perf hints)                                                                                                       |
| `score_mod` / `mask_mod` / `aux_tensors` / `aux_scalars`                                                                                                                                      | ❌      | raises — these are **cute-typed JIT callables**; they cannot run on torch tensors                                                       |
| block sparsity (`block_sparse_tensors*`)                                                                                                                                                      | ❌      | raises                                                                                                                                  |
| paged KV (`page_table`)                                                                                                                                                                       | ❌      | raises                                                                                                                                  |
| MLA (`qv`, hdim-512 absorption), `gather_kv_indices` / top-k                                                                                                                                  | ❌      | raises                                                                                                                                  |
| fp8                                                                                                                                                                                           | ❌      | not applicable on MPS (no fp8 torch support); dtype never reaches the backend                                                           |

## Uniform packed batches

FA2 checks the actual sequence boundaries in `cu_seqlens_q` and
`cu_seqlens_k`. Each vector must start at zero, span all its tokens and
advance by a constant positive length. Q and KV can use different lengths.
For example, offsets `[0, 4096, 8192]` for Q and `[0, 2048, 4096]` for KV
describe two independent cross-attention problems. The `max_seqlen`
arguments alone cannot establish that the batch is uniform.

FA2 views the packed inputs as dense batches without copying the tokens.
It applies the [forward](#fused-metal-forward) and [backward](#fused-metal-backward)
thresholds independently using **per-sequence** lengths. The same
`FLASH_ATTENTION_MPS_METAL_FORWARD` and `FLASH_ATTENTION_MPS_METAL_BACKWARD`
settings apply. When requested, log-sum-exp returns in packed shape
`(nheads, total_q)`. Backward writes into the original gradient buffers,
including the strided views used by the KV-packed and QKV-packed APIs.

See the [uniform packed benchmarks](BENCHMARKS.md#uniform-packed-batches).

## Mixed-length packed batches

All three FA2 varlen APIs choose forward and backward independently. For
Metal, cumulative offsets must start at zero, cover the entire token buffer
and have positive increments. Empty sequences, keys clipped by `seqused_k`,
ALiBi and softcap use the PyTorch driver. [FA4](#fa4-packed-metal)
shares the native packed kernels and uses its own training selection.

For both passes, a **narrow window** spans at most a quarter of the
smaller of the maximum Q and KV lengths. Count the aligned key in the
span (`left + 1 + right`). Causal attention sets the right radius to zero.
For example, with both maxima at 512, `window_size=(95, 32)` spans 128
keys and qualifies. The kernels apply each document's own mask.

### Native packed forward

The [packed forward kernel](../../flash_attn/mps/metal_forward.py) reads
`cu_seqlens_q` and `cu_seqlens_k` on the GPU. One attention dispatch handles
all sequences, including batches with more than 32 distinct length pairs.
Each grid row covers one sequence and query head. It computes the causal
or window alignment from that sequence's Q and KV lengths. Partial tiles
load only valid tokens and zero-fill the rest. The kernel writes output
and optional log-sum-exp directly in packed order.

The host still reads offsets once per distinct vector for validation and
dispatch. Strided inputs may require contiguous copies. FP16 and BF16 with
padded head dimensions 64 and 128 follow these [measured defaults](BENCHMARKS.md#native-packed-forward).
Lengths are actual maxima across both Q and KV.

| Longest sequence | Distinct (Q length, KV length) pairs | Native forward |
| --- | --- | --- |
| Up to 256 tokens | At least 8 | With or without LSE |
| 257 to 1,024 tokens | At least 33 | When requesting LSE or using a narrow window |

Set `FLASH_ATTENTION_MPS_METAL_VARLEN_FORWARD=0` to skip the native kernel
or `=1` to try it on supported packed inputs regardless of length. The
default is `auto`. The global `FLASH_ATTENTION_MPS_METAL_FORWARD=0` disables
both native and grouped Metal forward. If the native kernel is unavailable
or the batch falls outside its thresholds, FA2 tries the grouped path.

### Native packed backward

For FP16 or BF16 with padded head dimension 64 or 128, FA2 selects
[native packed backward](../../flash_attn/mps/metal_backward.py) for
the following batches. The longest sequence counts both Q and KV.
Requesting LSE only affects forward selection.

| Longest sequence | Distinct (Q length, KV length) pairs | Native backward |
| --- | --- | --- |
| Up to 256 tokens | At least 8 | All supported masks |
| 257 to 512 tokens | At least 33 | Narrow windows, plus causal attention at dimension 64 |
| 513 to 1,024 tokens | At least 33 | Narrow windows |

See the [longer packed benchmarks](BENCHMARKS.md#longer-packed-batches)
for results with local and causal attention.

Two Metal attention dispatches cover the entire batch.

1. The first computes dQ and saves the maximum score, reciprocal softmax
   denominator and gradient correction for each query and head.
2. The second uses those statistics to compute dK and dV. Each KV head
   accumulates all of its query heads' contributions in FP32.

For narrow windows above 256 tokens, backward reads contiguous Q, K, V
and output gradients in their original `[token, head, feature]` layout.
It streams 32 rows at a time for both head dimensions. Other packed
batches store each head's tokens consecutively for repeated reads.
Both passes start at the first eight-row tile that can contribute.

The kernels use offsets to restrict reads and writes to one document,
even on partial tiles. Each sequence gets its own bottom-right mask
alignment. The host validates offsets and makes contiguous copies for
the kernels as needed. Gradients are copied into the original FA2 buffers,
including strided KV and QKV views.
Temporary storage grows with the number of packed tokens.

Use `FLASH_ATTENTION_MPS_METAL_VARLEN_BACKWARD=0` to restore the prior
grouped or PyTorch selection. Set it to `1` to try the native path outside
the measured length thresholds. The default is `auto`.
`FLASH_ATTENTION_MPS_METAL_BACKWARD=0` disables both Metal backward paths.
If the native shader or its lane layout check is unavailable, FA2 tries
grouped backward. See the [training benchmarks](BENCHMARKS.md#native-packed-backward).

### FA4 packed Metal

Use the FA4 function with three packed tensors in `[token, head, feature]`
order. Pass the cumulative document boundaries as keyword arguments.
The result is always a pair. The second element is `None` unless requested.

```python
from flash_attn.cute import flash_attn_varlen_func

out, lse = flash_attn_varlen_func(
    q, k, v, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
    causal=True, return_lse=True,
)
```

The FA4 Metal path supports FP16 and BF16 at head dimensions 64 and 128. All spans
must be positive and fully used. Each KV head may serve multiple query
heads. Inference follows the [native forward table](#native-packed-forward).
Training uses Metal when **both** that table and the
[backward table](#native-packed-backward) select the batch. For example,
eight distinct length pairs up to 256 tokens qualify. Longer batches
with at least 33 distinct pairs qualify through 1,024 tokens with a
narrow window. The same four Metal environment switches apply to both APIs.
Disabling either native pass keeps training on PyTorch.

The two Metal backward launches handle gradients through `out`, `lse`
or both. The log-sum-exp gradient contributes to Q and K only. This
also holds when a query sees exactly one key. Fully masked rows return
zero output, FP32 LSE of `-inf` and zero query gradients. A missing backward
pipeline triggers PyTorch recomputation with both incoming gradients.

The Metal backward computes first derivatives. With `create_graph=True`,
the adapter delegates to PyTorch. On the tested PyTorch 2.16.0 build,
a second derivative through MPS efficient attention raised an error for
`aten::_scaled_dot_product_efficient_attention_backward`.

FA4 keeps the original PyTorch path for dense or batched inputs, clipped
`seqused_q` or `seqused_k`, empty documents, sinks, softcap, negative
window offsets other than the unbounded `-1`, and batches outside the
native policy. Grouped dense dispatch remains specific to FA2.
See the [FA4 benchmarks](BENCHMARKS.md#fa4-packed-metal).

### Grouped forward and backward

[The grouped adapter](../../flash_attn/mps/metal_varlen.py) collects
sequences by the pair `(query length, KV length)`. For example, Q lengths
`[71, 71, 71, 71]` and KV lengths `[49, 83, 49, 83]` form two groups.
The first and third sequences share a launch, each with its own mask.
Adjacent members use views. Interleaved members are gathered. Output,
log-sum-exp and gradients go back to their original token positions.

Every group must qualify for a pass. Uniform inputs keep the dense
thresholds. Mixed inputs also qualify for both passes when Q and KV
lengths match within a group and either of these conditions holds.

- The length is 128 through 1,024 tokens.
- The length is 1,025 through 2,047 tokens and the local window covers at
  most 512 positions, including the aligned key.

Other groups use the dense thresholds for that pass. Setting its Metal
switch to `1` bypasses those performance thresholds. Grouped dispatch is
limited to 32 distinct length pairs. Above that limit, a pass that cannot
use its native packed kernel runs on PyTorch. If any group cannot run,
PyTorch recomputes the whole pass. See the [grouped benchmarks](BENCHMARKS.md#mixed-length-packed-batches).

## Fused Metal forward

The [FA2 forward kernel](../../flash_attn/mps/metal_forward.py) handles dense
fp16 and bf16 inputs with padded head dimension 64 or 128. It supports MHA,
GQA and MQA, including packed tensors, unequal Q and KV lengths, causal masks
and sliding windows. ALiBi, softcap, KV cache and dense FA4 keep their
existing paths.

At head dimension 64 each SIMD group processes eight queries. At dimension
128 it processes sixteen, sharing each loaded key and value across two
eight-row query tiles. At this dimension the dense kernel packs K and V
into contiguous 8 × 8 tiles. Native packed forward reads KV directly.
Callers keep the same tensor layout. Each group visits only KV tiles
intersecting its visible range, using the same bottom-right alignment as
the backward.

The kernel accumulates the running maximum, softmax denominator and weighted
values in fp32. It writes the output in the input dtype and can emit fp32
log-sum-exp (LSE) in the same pass. A fully masked row has zero output and
FA2's positive-infinity LSE. There is no full score matrix or boolean mask.

By default, dense forward requires **at least 2,048 tokens on each side**
and at least one of the following conditions.

- The window spans at most a quarter of the shorter sequence, including
  the aligned key.
- The right radius is zero and Q is at least twice as long as KV. This
  lets the kernel skip a fully masked prefix.
- The caller requests LSE at either supported head dimension.

Causal attention sets the right radius to zero. For the public FA2 functions,
`return_attn_probs=True` requests LSE. This can change the selected kernel
and introduce small rounding differences. Full dense attention without LSE
continues to use PyTorch SDPA. See the [initial forward measurements](BENCHMARKS.md#fused-metal-forward)
and the [head dimension 128 update](BENCHMARKS.md#tuning-head-dimension-128).

Set `FLASH_ATTENTION_MPS_METAL_FORWARD=0` to disable the kernel or `=1`
to try it on any supported shape. If shader compilation or the SIMD layout
check fails, FA2 uses PyTorch. The backward has its own independent switch.

## Fused Metal backward

The FA2 [Metal backward](../../flash_attn/mps/metal_backward.py) supports dense
fp16 and bf16 multi-head, grouped-query (GQA) and multi-query (MQA) attention.
Q and the output gradient must match. K and V must match each other and
share Q's batch size, head dimension, dtype and device. The number of KV
heads must divide the query head count. Q and KV can have any positive
lengths. ALiBi, softcap and dense FA4 use their existing implementations.

For **cross-attention**, the last query aligns with the last key. Query
`i` aligns with key `c = i + kv_length - q_length` before any padding.
With a causal mask, query `i` sees only keys up to and including `c`.
When `c < 0`, the query has zero output and zero dQ and contributes
nothing to dK or dV.

For example, with eight query heads and two KV heads, query heads 0–3 share the
first KV head and query heads 4–7 share the second. The dQ pass reads each group's
K and V directly. The dK/dV pass sums each group's contributions in fp32
before writing one pair of gradients per KV head. This avoids expanding the
KV tensors or storing per-query-head copies of their gradients.

For dense **sliding windows**, Metal runs by default when both sequences have
at least 1,024 tokens and the window spans at most half the shorter length,
at either head dimension. Count the aligned key in the span
(`left + 1 + right`). FA2 treats negative radii as unbounded and
`causal=True` sets the right radius to zero. For example,
`window_size=(256, 0)` admits up to 257 keys per query. A window of `(0, 0)`
admits at most one key, with exactly zero dQ and dK.

The first Metal pass visits blocks intersecting the inclusive range
from `c - left` to `c + right`. The second pass reverses the offsets to find
the queries that contribute to each key. Both passes mask individual
out-of-window positions within the boundary blocks. See the
[sliding-window measurements](BENCHMARKS.md#sliding-windows).

For wider windows and unrestricted attention, the defaults depend on
the original lengths. With **unequal lengths**, Metal runs by default at
padded head dimension 64 when both sequences have at least 2,048 tokens,
with or without a causal mask. At dimension 128, both sequences must
also have at least 2,048 tokens, the right radius must be zero and Q must
be at least twice as long as KV. These defaults reflect the
[cross-attention measurements](BENCHMARKS.md#cross-attention) and
[updated dimension 128 timings](BENCHMARKS.md#tuning-head-dimension-128).

With **equal lengths**, the table below applies. A zero right radius
uses the causal column.

| Padded head dimension | Causal default | Noncausal default |
|---|---|---|
| 64 | From 2,048 tokens | From 4,096 tokens |
| 128 | From 2,048 tokens | Opt in with `FLASH_ATTENTION_MPS_METAL_BACKWARD=1` |

Set `FLASH_ATTENTION_MPS_METAL_BACKWARD=0` to disable this path or `=1` to
try it on any eligible shape, including shorter sequences. With no window
and head dimension 128, noncausal Metal backward used less temporary memory
but took longer at 4,096 tokens
in both [MHA](BENCHMARKS.md#head-dimension-128) and
[GQA](BENCHMARKS.md#grouped-query-attention) benchmarks.

PyTorch compiles and caches the embedded Metal source for each combination
of dtype, head dimension, tile size, partial tiles and window masking.
Changing the radii reuses the same window kernel. The backend checks the
device's SIMD matrix layout on first use. If the compiler or layout is unavailable,
FA2 uses its PyTorch fallback.

The first dispatch computes dQ and three fp32 statistics per query. The
second computes dK and dV. Each gradient element has one writer. Temporary
storage grows linearly with sequence length.

Dense backward rounds Q and KV lengths up independently to match its
streaming block size. Dimension 64 uses 8 × 32 tiles. Dimension 128 packs
its four inputs into contiguous 8 × 8 tiles and streams 64 rows at a time,
including the final partial block. Each pass masks padding before
exponentiation and returns gradients only for the original rows. Aligned
sequences skip padding. Changing the block size can introduce small fp32
rounding differences on partial tiles.

## Performance caveats, stated plainly

- **The PyTorch forward uses SDPA for mask-shaped flags**
  (plain / causal — bottom-right via boolean mask when seqlens differ — /
  GQA / local windows / varlen-`seqused` / kv-cache leftpad, fp16/bf16).
  softcap, ALiBi-in-forward and learnable_sink change the scores or the
  denominator, not just the mask, so they stay on the chunked
  online-softmax core (memory-bounded fp32 torch ops — correct, slower).
- **FA2 training skips the separate LSE pass for fp16 and bf16.**
  Dense, packed and variable-length backward recompute the normalizer, so
  their saved LSE slot can hold an empty tensor. Requesting
  `return_attn_probs=True` or `return_softmax_lse=True` still computes LSE.
  Direct calls to `_flash_attn_forward`, `_flash_attn_varlen_forward` and the
  backend default to `need_lse=True`. Training in fp32 keeps its original
  forward path for numerical parity.
  Measured (M4 Max, fp16 causal, h8 d64): public FA2 inference under
  `torch.no_grad()` went from **6.7×/5.5× of raw SDPA to 1.15×/1.04×**
  (2k/8k); decode b=32/cache-4096/hd128 from 10.4 ms to **1.8 ms**.
  Gate pinned by `tests/mps/test_fa2_seam.py::test_fa2_need_lse_gate`.
- **The PyTorch split forward uses a separate fp32 pass for requested LSE.** `lse` needs QK^T but never V; the pass
  computes it Q-block by Q-block through PyTorch's fused fp32 softmax
  kernel (a hand-materialized broadcast `scores - max` is ~3x slower on
  MPS). Measured (M4 Max, fp16 causal): the lse-demanding forward lands
  **3-7x of raw SDPA** (was 6-25x in Phase 2, and raw SDPA itself cannot
  return lse). The residual gap IS the fp32 discipline: scores for lse are
  computed and reduced in fp32, full stop — a "fast" fp16 lse would be a
  silently-wrong lse.
- **FA2 dense backward on the PyTorch fallback** uses chunks of up to 512 queries for fp16/bf16
  causal and local attention from 1,024 queries onward. It differentiates
  only the visible K/V slices and accumulates overlapping gradients in fp32.
  Softcap, ALiBi and inputs above the direct SDPA budget also enter the
  chunked backward directly, avoiding a redundant full forward. Other dense
  cases still use one SDPA call under autograd, capped at 2^30 score elements.
  See [training measurements](BENCHMARKS.md#phase-3d--fa2-training).
- **fp32 keeps the Phase-1 paths on the lse/backward routes.** fp32's
  parity contract is ulp-referenced to an fp64 oracle and pinned
  cross-device to 4 ulp; Apple's fused kernels are accurate but not
  bit-deterministic across CPU/MPS, so fp32 stays on the hand-rolled fp32
  ops. The perf dtypes on Apple Silicon are fp16/bf16; fp32 attention is
  correct-and-slower (unchanged from Phase 1). The long-shipped no-lse fp32
  SDPA fast paths are unchanged.
- **PyTorch varlen fallback and KV-cache decode.** The varlen driver
  pads to the batch max (zero-copy reshape when the packed
  lengths are uniform — Phase 3b) and makes one per-batch-masked core call;
  a per-sequence loop is kept and auto-selected by a measured cost model
  (`flash_attn/mps/varlen.py`; note the loop's cost scales with the number
  of DISTINCT sequence lengths — MPS caches graph executables per shape).
  `flash_attn_with_kvcache` is one vectorized append plus one batched
  masked attention call. Padded/masked positions contribute exactly zero,
  forward and backward (pinned by `tests/mps/test_batched_paths.py`).
- **Dropout RNG will never bit-match CUDA.** Currently moot because dropout
  raises, but if a future phase implements it, this line stays true.

## torch-MPS landmines found by this port (documented so nobody re-trips)

- Broadcast `masked_fill` with a `(b, 1, sq, sk)` mask is ~6x slower than
  the equivalent `torch.where` (Phase 3a); a broadcast `scores - max`
  materialized by hand is ~3x slower than letting `torch.softmax` do the
  shift internally (Phase 3b).
- **Integer comparisons against 0-dim CPU tensors can be silently WRONG on
  MPS at scale** (torch 2.13): `construct_local_mask` in the FA2 suite
  produced a mask with 178k wrong positions at (2048, 2048) when
  `window_size` was a `torch.randint` tensor — the reference itself was
  wrong on MPS, on CUDA the same code is fine. The suite now coerces the
  drawn window sizes to ints (identical values; the CUDA extension's
  pybind11 signature coerces to int anyway), and the backend coerces
  defensively at every entry (`_window_ints`, which also matters because
  `x[lo:hi]` with a 0-dim tensor bound silently returns the unsliced
  tensor).
- MPS fp16/fp32 SDPA forward and backward measured numerically honest
  against fp64 (errors track the manual fp32 recompute at every seqlen
  tested) — but a phantom-key lse-recovery trick was **rejected**: with
  large-spread logits SDPA's tiny attention weights carry ~30% relative
  error, so lse recovered from them was off by 0.26. Gates work.

## Verification

For FA4 packed Metal, 1,092 focused tests passed on an M4 Max, including
64 cases in `tests/mps/test_fa4_packed_metal.py`. The new cases compare
output, LSE and gradients with CPU references and exercise the PyTorch
fallback when a native pipeline is unavailable.

In an earlier run with the longer packed kernels on an M4 Max, PyTorch 2.16.0 and Python
3.12, all 1,720 CPU/MPS tests passed. A separate selection of 44 upstream
FA2 cases covering packed QKV and zero-length sequences passed with
automatic dispatch and again with both native packed switches set to `1`.

The broader upstream selection below passed all 109 cases in an earlier
run. Run from the repository root after installing both packages and pytest.

```sh
python -m pytest -q tests/mps
FLASH_ATTN_TEST_DEVICE=mps python -m pytest -q \
  tests/test_flash_attn.py::test_flash_attn_zero_seqlen_q \
  tests/test_flash_attn.py::test_flash_attn_zero_seqlen_k \
  tests/test_flash_attn.py::test_flash_attn_kvcache_leftpad_no_seqlens \
  tests/test_flash_attn.py::test_flash_attn_kvcache_cache_batch_idx_length
```

### Earlier verification

- `tests/mps/` totals **948 passed** as of Phase 3c (947 pre-existing +
  the `need_lse` gate pin `test_fa2_seam.py::test_fa2_need_lse_gate`;
  fp16/bf16 route through the split forward and SDPA recompute backward by
  default, so the whole parity grid exercises them; the `float32/lse`
  worst-ratio watch item is unchanged at 1.0000, same worst case —
  re-verified after Phase 3c, `atol=0.000e+00`).
- `tests/mps/test_attention_parity.py` — 792 core parity tests: CPU (fp32/fp64)
  oracle vs the core, all dtypes × causal × GQA × head_dim × seqlen ×
  window/softcap/ALiBi/sink, forward **and** backward, plus fully-masked-row
  NaN hunts.
- `tests/mps/test_fa2_seam.py`, `tests/mps/test_fa4_seam.py` — the seam
  contracts above, through the real public entry points.
- `tests/mps/test_batched_paths.py` (Phase 3a) — the ragged/skewed corners of
  the batched decode and varlen paths: wildly varying `cache_seqlens`
  (including 0) with in-place append, single-token decode, leftpad/batch_idx/
  window/ALiBi over ragged caches, batched-vs-looped varlen strategy parity
  (fwd + bwd), zero-length sequences, fully-masked rows through the masked-
  SDPA path (exact zeros, exact zero grads), and the skew heuristic itself.
- `tests/mps/test_split_paths.py` (Phase 3b) — split-vs-chunked agreement on
  the same device across causal/window/varlen corners fwd+bwd, the fp32
  dtype gate, the SDPA-autograd INT_MAX guard (with gradient parity), the
  `seqlen_k == 1` exact-zero guarantee, and tensor-typed window sizes
  behaving exactly like ints.
- `tests/test_flash_attn.py` — the repo's own FA2 suite, run on MPS via
  `FLASH_ATTN_TEST_DEVICE=mps` (the suite was made device-parametrizable; on
  CUDA it is unchanged). **Phase-3a re-run: 14,180 passed** across
  varlen_causal / causal / varlen_output / output / kvcache / qkvpacked /
  varlen_qkvpacked / deterministic / varlen_deterministic / splitkv / bwd
  corner cases — every path the batching touches. Phase-1 run: a 1592-test
  dropout-free subset
  (output/varlen_output/causal/varlen_causal/kvcache/splitkv/deterministic/
  qkvpacked/bwd-corner-cases across seqlens 113–2048, d 64/128, fp16+bf16
  slice) — all green. **Phase 3c: unsupported features now SKIP with a
  named reason on MPS** (an autouse fixture in `tests/test_flash_attn.py`,
  no-op on CUDA): dropout parametrizations, paged-KV (`block_table`), and
  rotary-in-kvcache — the last used to die confusingly inside the tests'
  own reference code (`apply_rotary_emb` is `None` without triton). A
  bounded deterministic random sample of the 508,774-test suite
  (seed 1337, 1500 node ids): **479 passed, 1021 skipped, 0 failed** in
  100 s. Structural exclusions, stated plainly:
  - `dropout_p > 0` parametrizations skip (the backend raises
    `NotImplementedError` by design — verified explicitly before the skips
    existed: the documented error, not wrong numbers).
  - rotary kvcache cases skip: their oracle imports
    `flash_attn.layers.rotary` → triton (Linux-only).
  - paged-KV (`block_table`) cases skip: the backend raises.
  - `test_flash_attn_race_condition` was run only at small seqlens
    ((1,239)/(239,1)/(97,97)/(128,128), d=64 — all passed): each case loops
    250 fwd+bwd iterations at batch 60 to shake out CUDA races, which takes
    hours on the unfused MPS backward at seqlen ≥ 512. The determinism
    property it checks held everywhere it ran.

## Not supported, not planned here

- Making `flash_attn/cute/` CuTe kernels compile for Metal (impossible).
- Bit-exact parity with CUDA kernels (different hardware, different reduction
  order; parity is defined by the error-budget assertions above).
