# FlashAttention on Apple Silicon — Benchmarks

See [FA4 packed Metal](#fa4-packed-metal) for forward and training results
with gradients through log-sum-exp. See [longer packed batches](#longer-packed-batches),
[native packed backward](#native-packed-backward), [native packed forward](#native-packed-forward),
[grouped](#mixed-length-packed-batches) and
[uniform packed batches](#uniform-packed-batches) for FA2 varlen timings,
[head dimension 128 tuning](#tuning-head-dimension-128) for dense Metal
comparisons and [Phase 3d](#phase-3d--fa2-training) for earlier training results.

> **Phase 3a (2026-07-12) — the two batching wins, landed.** Work items 1
> and 2 of the Phase 3 list below are done; the section
> "[Phase 3a — measured results](#phase-3a--the-two-batching-wins-measured)"
> at the end of this document has the before/after numbers and what they
> honestly mean. Items 3-5 (lse fast path, SDPA-powered backward) are
> Phase 3b and untouched.

**Purpose:** decide what the Phase 3 fast path should be, with numbers. Phase 1
(correctness) is done; nothing is fused. This document benchmarks the four
candidates, gates every number on correctness, and ends with a recommendation.

**TL;DR — the recommendation is at the bottom, but the two sentences are:**
Phase 3 should be a **torch-level fast path built around MPS
`F.scaled_dot_product_attention`** (SDPA-forward + cheap lse, SDPA-powered
chunked backward, batched varlen/decode) — **not MLX and not hand-written
Metal**. MLX's fused kernel is no faster than Apple's own SDPA on forward, its
backward is unfused (O(L²) memory) and its bf16 gradients fail this port's
error budget; upstream `metal-flash-attention` is single-head Swift reference
code with no masking and no Python bridge.

---

## Machine & software

|        |                                                                                 |
| ------ | ------------------------------------------------------------------------------- |
| Chip   | Apple M4 Max, 16-core CPU (12P + 4E), **40-core GPU**                           |
| Memory | 64 GB unified                                                                   |
| OS     | macOS 26.4.1 (25E253)                                                           |
| Python | 3.14.2                                                                          |
| torch  | 2.13.0 (MPS backend)                                                            |
| mlx    | 0.32.0                                                                          |
| Branch | `feature/apple-silicon-mps`, flash_attn/mps as of Phase 1 + this phase's tuning |

Scripts: `benchmarks/mps/` (`bench_attention.py`, `bench_interop.py`,
`bench_chunks.py`, `bench_varlen.py`; tables regenerated with
`make_tables.py`). Run with `PYTHONPATH=. python benchmarks/mps/bench_attention.py --mode fwd --out fwd.csv`.

## Methodology (read before trusting any number)

- **Sync discipline.** `torch.mps.synchronize()` before **and** after every
  timed region — without the trailing sync you time kernel _launch_, not
  execution. MLX regions `mx.eval(...)` their outputs, which blocks until the
  GPU work completes. (Empirical footnote: calling `mx.synchronize()` right
  after `mx.eval` on graphs consuming `mx.from_dlpack`-imported torch-MPS
  buffers **deadlocks** in mlx 0.32.0; `mx.eval` is already a completion
  barrier, so the benchmarks rely on that.)
- **Warmup** 2–3 iterations (MPS and MLX both JIT-compile on first use), then
  up to 10 timed iterations (min 3, per-config time budget); tables report the
  **median**; IQRs are in the CSVs.
- **Peak memory.** torch.mps has no `max_memory_allocated`, and the driver
  high-water does not reset reliably within a process, so a background thread
  samples `torch.mps.current_allocated_memory()` at ~0.2 ms during the run
  (MPS ops allocate buffers eagerly on the calling thread, so transient peaks
  are visible). MLX candidates add `mx.get_peak_memory()` after a reset.
  Treat values as lower bounds with single-buffer resolution; "0" means
  below sampling resolution (< ~32 MiB), which for the fused SDPA forward is
  real: it is genuinely memory-light.
- **Correctness gates every number.** Before timing, every candidate ×
  dtype × causal × GQA config must reproduce the CPU fp32 oracle within the
  repo's own error budget (candidate error ≤ 2× the same math in the test
  dtype — the assertion style of `tests/cute/test_flash_attn.py`), on outputs
  **and, for training mode, on dq/dk/dv**. Candidates that fail are excluded
  and reported, not benchmarked. **This fired twice for real** (see
  "Correctness findings").
- **Shapes.** Constant token count `batch × seqlen = 16384` so throughput is
  comparable across rows: (32×512), (16×1024), (8×2048), (4×4096), (2×8192),
  (1×16384). Heads 8/8 (MHA) and 8/2 (GQA), head_dim 64/128, fp16 full grid,
  bf16 spot checks, causal and non-causal. TFLOP/s uses the flash-attention
  convention (fwd `4·b·h·s²·d`, ×0.5 causal; fwd+bwd = 3.5× fwd).

## Candidates

| name         | what it is                                                                                                                                                                                                                 |
| ------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `core`       | the Phase 1 backend as shipped: `mps_flash_attn_func` with `return_lse=True` — chunked online-softmax fwd, recompute bwd, fp32 accumulation everywhere. This is the path the FA2 seam always takes (the ABI requires lse). |
| `sdpa`       | plain `F.scaled_dot_product_attention` on MPS (`enable_gqa=True`), autograd backward. No lse. The torch-level ceiling.                                                                                                     |
| `mlx_bridge` | MLX `mx.fast.scaled_dot_product_attention`, paying the torch↔MLX DLPack bridge on every call.                                                                                                                              |
| `mlx_native` | same MLX kernel, arrays already resident in MLX (kernel-only; the "whole model lives in MLX" number).                                                                                                                      |

`metal-flash-attention` was assessed by reading the repo (see below) — it was
**not** benchmarked because upstream cannot express our problem (single-head,
no causal mask) and the only Python packaging of it is an unaudited
third-party fork; per the ground rules, nothing unverified gets a number.

---

## Results — forward (inference), fp16

Head 8/8, causal:

| batch × seqlen | core ms | core TFLOP/s | sdpa ms  | sdpa TFLOP/s | mlx_bridge ms | mlx_native ms | mlx_native TFLOP/s |
| -------------- | ------- | ------------ | -------- | ------------ | ------------- | ------------- | ------------------ |
| 32 × 512       | 11.6    | 0.74         | **0.9**  | 9.40         | 2.2           | 0.9           | 9.78               |
| 16 × 1024      | 19.5    | 0.88         | **1.6**  | 11.03        | 2.8           | 1.5           | 11.31              |
| 8 × 2048       | 36.8    | 0.93         | **2.9**  | 11.99        | 4.1           | 2.8           | 12.27              |
| 4 × 4096       | 71.5    | 0.96         | **5.5**  | 12.49        | 6.7           | 5.4           | 12.76              |
| 2 × 8192       | 144.4   | 0.95         | **10.7** | 12.85        | 12.0          | 10.6          | 12.96              |
| 1 × 16384      | 282.4   | 0.97         | **22.0** | 12.47        | 23.3          | 22.6          | 12.19              |

Head 8/8, head_dim 128, causal (same pattern):

| batch × seqlen | core ms | sdpa ms | mlx_native ms |
| -------------- | ------- | ------- | ------------- |
| 8 × 2048       | 45.7    | 6.1     | 6.3           |
| 1 × 16384      | 330.5   | 54.4    | 53.5          |

Peak memory, forward: `core` 1.5–2.1 **GiB** (fp32 chunk traffic); `sdpa`
**< 32 MiB**; `mlx` 32–160 MiB. GQA 8/2 and non-causal tables (CSVs / `make_tables.py`)
show the same shape; bf16 forward is within ~5 % of fp16 at 2048 and ~1.5×
slower at 8192 (both sdpa and mlx).

**What this says:**

1. **torch SDPA and the MLX fused kernel are the same speed** (~10–13
   TFLOP/s at every shape, both dtypes). Apple's MPS SDPA forward is already
   flash-class; MLX buys nothing on forward.
2. **The Phase 1 core is 6–25× off the ceiling**, and the reason is
   structural: the FA2 ABI always demands lse, which forces the chunked fp32
   path even for plain causal attention. The SDPA fast path exists in
   `core.py` but is unreachable from the FA2 seam.
3. The MLX bridge costs ~0.7–3 ms per call regardless of sequence length
   (details below) — irrelevant at 16k, ~2× at small shapes.

## Results — forward + backward (training), fp16

Head 8/8, head_dim 64, causal:

| batch × seqlen | core ms | core TFLOP/s | core peak | sdpa ms   | sdpa TFLOP/s | sdpa peak    | mlx_native ms | mlx TFLOP/s | mlx peak     |
| -------------- | ------- | ------------ | --------- | --------- | ------------ | ------------ | ------------- | ----------- | ------------ |
| 32 × 512       | 52.6    | 0.57         | 0.8 GiB   | 23.5      | 1.28         | 0.8 GiB      | **9.2**       | 3.26        | 0.6 GiB      |
| 16 × 1024      | 101.9   | 0.59         | 1.6 GiB   | 39.7      | 1.52         | 1.5 GiB      | **18.7**      | 3.22        | 0.9 GiB      |
| 8 × 2048       | 216.7   | 0.55         | 2.2 GiB   | 69.6      | 1.73         | 3.0 GiB      | **33.7**      | 3.57        | 1.7 GiB      |
| 4 × 4096       | 443.9   | 0.54         | 2.2 GiB   | 130.7     | 1.84         | 6.0 GiB      | **71.3**      | 3.37        | 3.2 GiB      |
| 2 × 8192       | 868.9   | 0.55         | 1.7 GiB   | 245.8     | 1.96         | **12.0 GiB** | **162.7**     | 2.96        | 6.4 GiB      |
| 1 × 16384      | 1739.1  | 0.55         | 2.2 GiB   | **FAIL**¹ | —            | —            | **370.8**     | 2.59        | **12.9 GiB** |

¹ `MPSGraph does not support tensor dims larger than INT_MAX`: torch SDPA's
backward materializes the `b·h·s²` attention matrix, and at s=16384 that is
2.1 G elements. **Plain SDPA training hard-fails at 16k context on MPS**, in
every configuration tested. This is the flash-attention memory argument,
verbatim, on Apple hardware.

Head 8/8, head_dim 128, causal:

| batch × seqlen | core ms | sdpa ms | mlx_native ms |
| -------------- | ------- | ------- | ------------- |
| 8 × 2048       | 311.6   | 105.6   | **59.9**      |
| 2 × 8192       | 1191.0  | 379.8   | **260.1**     |
| 1 × 16384      | 2231.7  | FAIL¹   | **551.3**     |

GQA 8/2 (causal, hd64) exposes a `core` own-goal: 0.32–0.38 TFLOP/s vs 0.55
for 8/8 — the chunked path materializes `repeat_interleave` copies of K/V per
chunk, so GQA is currently _slower_ than MHA. sdpa/mlx do grouped attention
natively and don't pay this.

**What this says:**

1. **MLX is the fastest correct fp16 training path measured**: 4–8× over
   `core`, 1.5–2.3× over sdpa-autograd — _even though its backward is
   unfused_ (verified in MLX source: the Metal fused-attention VJP is "NYI"
   and MLX deliberately uses the unfused path for training; the fused forward
   is even skipped under grad).
2. **But it is not memory-bounded**: O(s²) activations, 12.9 GiB at 16k and
   b=1. At 32k it would need >50 GiB — dead on this machine. `core` is the
   only candidate whose training memory is flat (~2 GiB at every length).
3. **sdpa-autograd training is 2.5–3.5× faster than `core`** up to 8k, then
   dies at 16k (INT_MAX). Its gradients passed the error-budget gate in both
   fp16 and bf16.
4. bf16 training: core and sdpa behave like fp16 (~5–20 % slower). **MLX was
   excluded — see below.**

## Correctness findings (the gates earned their keep)

- **MLX bf16 backward gradients fail the port's error budget.** dq error =
  4.63e-3 vs budget 2 × 2.17e-3 (ratio ≈ 2.14; the suite allows 2.0) on a
  plain causal 8/8 hd64 shape. fp16 gradients pass but land at ratio
  1.4–2.01 — right at the edge. Outputs (forward) are excellent in both
  dtypes (ratio 0.4–0.8). Interpretation: MLX's unfused VJP accumulates in
  the compute dtype somewhere torch accumulates in fp32. **Any Phase 3 MLX
  training path would need fp32-upcast Q/K/V (halving its speed advantage)
  or a fused kernel with fp32 accumulation to meet this port's correctness
  bar.** A fast wrong answer is worth zero: the bf16 MLX training numbers
  were therefore not recorded.
- **Zero-copy interop is a live race.** MLX reading a `from_dlpack`-shared
  buffer before torch's producing op completes returns garbage (caught by
  the gate as errors up to 1.9 absolute on the first harness draft; fixed by
  a `torch.mps.synchronize()` between the torch-side write and the MLX
  read). torch's MPS stream and MLX's stream are not ordered with respect to
  each other — any real bridge must own this synchronization.
- `mx.synchronize()` after `mx.eval` on dlpack-fed graphs can **deadlock**
  (mlx 0.32.0) — see Methodology.
- MLX's `mask="causal"` is **bottom-right aligned** for `seqlen_q ≠
seqlen_k` (verified empirically) — it matches flash-attention's
  convention, unlike torch SDPA's top-left `is_causal`. One fewer
  integration hazard than feared.

## The MLX bridge, isolated (`bench_interop.py`)

| leg                                                         | 48 MiB q+k+v (8×2048×8×64) | 96 MiB (1×16384×8×128) |
| ----------------------------------------------------------- | -------------------------- | ---------------------- |
| torch `transpose+contiguous` ×3 (layout fix)                | 1.37 ms                    | 1.86 ms                |
| `mx.from_dlpack` ×3 (**zero-copy**, verified shared memory) | **4 µs**                   | **4 µs**               |
| `mx.array` ×3 (copying import, for contrast)                | 1.64 ms                    | 2.36 ms                |
| MLX causal sdpa kernel alone                                | 2.83 ms                    | 49.87 ms               |
| `torch.from_dlpack(out)` (zero-copy)                        | **2 µs**                   | **2 µs**               |
| whole bridged call                                          | 4.23 ms                    | 58.64 ms               |

The DLPack exchange itself is free (µs, both directions, `kDLMetal` device).
The real bridge cost is the torch-side layout copy to row-major (b,h,s,d)
plus one hard sync — **~1.4–3 ms per attention call**, independent of
sequence length. It does _not_ eat the kernel win at training shapes (the
kernel is tens of ms there), but it doubles small-shape forward calls. The
"interop kills MLX" hypothesis is **rejected** — MLX dies on other grounds
(no fused backward, bf16 gradient accuracy, forward parity with SDPA).

## The known-pathological paths (`bench_varlen.py`)

| workload                                                         | Phase 1 path                  | batched alternative                                 | gap      |
| ---------------------------------------------------------------- | ----------------------------- | --------------------------------------------------- | -------- |
| varlen fwd, 32 packed seqs (64–1024 tokens, 17.3k total), causal | 53.9 ms (per-seq Python loop) | 2.98 ms (padded dense SDPA, incl. wasted pad FLOPs) | **18×**  |
| varlen fwd+bwd, same                                             | 187.0 ms                      | 75.5 ms (padded SDPA autograd)                      | 2.5×     |
| kvcache decode, b=32, sq=1, cache 4096, 8/2 hd128                | 53.9 ms (per-batch loop)      | 0.44 ms (one batched SDPA)                          | **123×** |

The decode number is the worst in this document: 32 tiny per-batch calls cost
two orders of magnitude over one batched launch. Anyone serving a model
through `flash_attn_with_kvcache` on MPS hits this every token.

## Chunk-size sweep (`bench_chunks.py`) — the cheap win, measured

Forward `kv_chunk_size`: latency is **flat within ±10 %** from 256 to
full-sequence while peak memory scales linearly (0.6 GiB at 256 → 17 GiB
unchunked at 16k). The default 1024 is already on the flat part; **no
latency win is available from forward chunk tuning** — the forward's problem
is dispatch+fp32 traffic, not chunk granularity.

Backward `q_chunk_size` (causal fp16, median of 5):

| shape         | 128     | 256 (old default) | **512 (new default)** | 1024    | 2048    |
| ------------- | ------- | ----------------- | --------------------- | ------- | ------- |
| 4×4096 hd64   | 513 ms  | 468 ms            | **438 ms**            | 429 ms  | 425 ms  |
| 4×4096 hd128  | 650 ms  | 579 ms            | **525 ms**            | 513 ms  | 507 ms  |
| 1×16384 hd64  | 1820 ms | 1714 ms           | **1647 ms**           | 1617 ms | 1616 ms |
| 1×16384 hd128 | 2127 ms | 1974 ms           | **1901 ms**           | 1845 ms | 1810 ms |

512 is 4–9 % faster than 256 with flat-or-lower peak memory; beyond 512 the
gains shrink while memory grows. **Landed:** `_Q_CHUNK_SIZE_BWD = 512`.
Also landed: the SDPA fast path now uses `enable_gqa=True` instead of
materializing `repeat_interleave` K/V copies — **on MPS only**: the parity
suite caught CPU's grouped-backward dv accumulation landing 1.26× outside the
fp32 error budget, so the CPU path keeps the materialized copies (that catch
is `tests/mps/test_attention_parity.py::test_sdpa_fast_path[True-fp32-cpu]`).
Both changes re-validated against the full `tests/mps` parity suite.

## metal-flash-attention (read, not benchmarked)

Upstream (`philipturner/metal-flash-attention`): a Swift package that
JIT-generates MSL at runtime. Has forward **and** a two-kernel backward
(designed to avoid fp32 atomics), fp16/bf16(emulated)/fp32, head dims to 256,
~83 % ALU utilization on M1 Max. But: **single-head only, no causal masking
(feature request closed "not planned"), no GQA, no sliding window, no varlen,
Swift API only, no Python bridge (open issue unanswered), dormant since
Sept 2024.** The production lineage lives in Draw Things' C++ port (ccv),
not upstream. Integrating it here means writing the missing mask/multi-head/
GQA kernel logic ourselves plus a torch extension — that is "write our own
Metal backend using MFA as reference", weeks of work, not an integration.
There is a young pip-packaged fork (`mps-flash-attn`, claims fwd+bwd, causal,
GQA, sliding window, torch custom ops; ~15 stars, one maintainer, claims
unaudited) — worth an eyes-open evaluation someday, but not a foundation this
port should stand on today, and installing unaudited native code was out of
scope for this phase. Relevant upstream motion: MLX PR #3241 proposes fused
Metal attention VJP kernels; if merged, MLX's training story changes and the
MLX question should be reopened.

---

## Recommendation for Phase 3

**Build the fast path on torch MPS SDPA. Skip MLX. Write no Metal yet.**

The evidence, compressed:

- Forward ceiling: SDPA **is** the ceiling (10–13 TFLOP/s); MLX's hand-fused
  kernel merely ties it. Our core is 6–25× below, purely because of plumbing
  (lse forces the chunked path; varlen/decode loop per sequence).
- Training: MLX leads (1.5–2.3× over sdpa-autograd) but with O(s²) memory,
  edge-of-budget fp16 gradients, **over-budget bf16 gradients**, a new
  dependency, and demonstrated cross-runtime sync hazards. sdpa-autograd is
  2.5–3.5× over core out of the box and its gradients pass the budget in both
  dtypes — and a chunked-recompute backward that calls **SDPA per Q-chunk**
  (differentiable, additive-bias mask for bottom-right causal/window/ALiBi)
  keeps memory flat while capturing most of that speedup at any length,
  including 16k+ where plain SDPA autograd hard-fails on INT_MAX.

### Phase 3 work list, in payoff order

1. **Decode/kvcache batching** — replace the per-batch loop with one batched
   SDPA + `cache_seqlens` masking. Measured gap: **123×**. Effort: ~a day.
2. **Varlen batching** — pad-and-mask (or bucket) instead of the per-sequence
   loop; measured gap **18×** fwd, 2.5× train. Effort: ~a day or two.
3. **SDPA forward + separate chunked lse** when the ABI demands lse: SDPA for
   `out` (< 32 MiB, 10–13 TFLOP/s) plus a chunked QKᵀ logsumexp pass (~half
   the forward FLOPs, no O(s²) memory). Expected: inference through the
   public APIs lands within ~2× of the SDPA ceiling instead of 6–25× off.
   Effort: days, including parity tests.
4. **SDPA-powered backward**: keep the Q-chunked recompute structure, but
   compute each chunk with SDPA (additive fp32 bias expresses bottom-right
   causal, window, ALiBi; softcap/sink stay on the fp32 manual path).
   Expected: training 2.5–4× faster than today with memory still flat;
   validated by the existing 888-test parity harness. Effort: ~a week.
5. **Fix GQA in the remaining chunked paths** via `enable_gqa`/broadcast
   instead of `repeat_interleave` (the 8/2 < 8/8 inversion above).

Expected end state: inference near Apple's ceiling, training ~3–4× today's,
all pathologies gone, **zero new dependencies, zero Metal, zero new
correctness surface beyond what the parity harness already pins.**

### When to reopen the other options

- **MLX**: if PR #3241 (fused Metal attention VJP) merges _and_ its fp32
  accumulation passes our gradient gates, MLX becomes a genuine 2×+ training
  kernel behind a bridge we now know is nearly free. Re-run
  `bench_attention.py --mode fwd_bwd` against it — the harness is ready.
- **Own MSL (bitsandbytes-shape)**: only if, after item 4, the SDPA-hybrid
  training number (~2–4 TFLOP/s) is still the bottleneck for Eric's actual
  training runs. The upside over the hybrid is maybe 2–3× (MLX's unfused 3–8
  TFLOP/s is a floor for what a fused kernel could do), and the backward is
  the hard, weeks-scale part — exactly the part MFA upstream doesn't solve
  for our feature set either.

---

## Phase 3a — the two batching wins, measured

**Landed 2026-07-12** (branch `feature/apple-silicon-mps`). Scope: work items
1 and 2 only — batch the kv-cache decode path and batch varlen. No lse fast
path, no backward changes (Phase 3b). Same machine and methodology as above
(`torch.mps.synchronize()` before and after every timed region; medians).
All numbers reproducible with `benchmarks/mps/bench_varlen.py` (and
`--skew` for the strategy sweep).

### What changed

- `flash_attn/mps/core.py`: the mask/ALiBi builders and both forwards accept
  per-batch `seqused_q` / `seqused_k` / `key_leftpad` (padded-varlen /
  kv-cache formulation, bottom-right diagonal aligned to each batch
  element's _effective_ lengths); GQA in the chunked forward now uses
  grouped einsums over native KV heads instead of `repeat_interleave`
  copies (work item 5, forward half — it was load-bearing for the decode
  win); score masking uses `torch.where` instead of `masked_fill`
  (broadcast `masked_fill` is ~6x slower on MPS — measured, and it was most
  of the first batched prototype's cost); a masked-SDPA fast path for
  ragged shapes when no lse is demanded (boolean mask, fully-masked rows
  forced to exact 0 with exact-0 grads).
- `flash_attn/mps/fa2_backend.py::fwd_kvcache`: vectorized in-place cache
  append (`index_put_`) + ONE batched masked attention call. No Python loop.
- `flash_attn/mps/varlen.py`: pad -> one batched call -> repack by default,
  per-sequence loop kept and auto-selected by a measured skew heuristic.

### Headline before/after (the Phase 2 pathology table, re-run)

Same script, same shapes, same machine; "before" re-measured on the Phase-2
code immediately before the change, "after" is the final committed state.

| workload (same shapes as Phase 2)                           | before (loop) | after (Phase 3a) | speedup  | raw batched-SDPA bound  |
| ----------------------------------------------------------- | ------------- | ---------------- | -------- | ----------------------- |
| kvcache decode, b=32, sq=1, cache 4096, 8/2 hd128           | 52.4 ms       | **6.8 ms**       | **7.7x** | 0.47 ms                 |
| kvcache decode, same but ragged `cache_seqlens`             | (loop, 53 ms) | **5.9 ms**       | ~9x      | —                       |
| varlen fwd, 32 packed seqs (64-1024 tok), causal, FA2 (lse) | 52.8 ms       | **45.2 ms**      | 1.2x     | 3.2 ms                  |
| varlen fwd, same, no lse (FA4 `return_lse=False`)           | 3.4 ms¹       | **3.3 ms**       | 1.0x     | 3.2 ms                  |
| varlen fwd+bwd, same, FA2 seam through autograd             | 227.9 ms      | **140.8 ms**     | **1.6x** | 79.5 ms (padded SDPA)   |
| varlen fwd (lse), 256 seqs x 32 tokens (launch-bound)       | 66.5 ms       | **8.3 ms**       | **8.0x** | —                       |
| varlen fwd (lse), 64 seqs x 128 tokens                      | 34.1 ms       | **6.4 ms**       | **5.3x** | —                       |
| varlen fwd (lse), 512 seqs x 32 tokens                      | 132.9 ms      | **10.2 ms**      | **13x**  | —                       |
| varlen fwd (lse), 1 x 8192 + 63 x 64 (extreme skew)         | 68 ms         | **68 ms** (loop) | 1.0x     | batched would be 15.6 s |

¹ The Phase-1 loop already hit the per-sequence SDPA fast path when no lse
was demanded; that case was never slow. The Phase-2 "18x" line compared the
FA2 entry point (which must return lse) against raw SDPA (which cannot) —
so part of that "18x" was never a batching gap at all.

### Honest accounting vs the Phase 2 headroom

- **Decode: 7.7x of the 123x, and the other 16x is not a batching problem.**
  The loop is gone (one vectorized append + one batched attention call);
  what remains is that `fwd_kvcache` must return `softmax_lse`, which SDPA
  does not expose, so the attention itself still runs on the fp32 chunked
  core (fp32 K/V traffic + manual online softmax) instead of Apple's fused
  fp16 SDPA (0.47 ms). That last ~14x is exactly Phase 3b work item 3
  (SDPA forward + a separate cheap lse pass), deliberately out of scope
  here. Ragged `cache_seqlens` cost nothing extra — they are _faster_
  (5.9 ms), because the batch's max post-append length is below the full
  cache.
- **Varlen: the "18x" number was mostly an lse problem wearing a batching
  costume.** It compared the FA2 entry point (obliged to return lse, hence
  the fp32 chunked core) against raw SDPA (which cannot return lse) — so
  most of that gap was never reachable by batching. Batched: at the
  Phase-2 benchmark shape the padded batch's wasted FLOPs nearly cancel the
  loop's launch overhead in the lse forward (52.8 -> 45.2 ms, 1.2x). The
  batching win is real and large exactly where launches dominate — **5-13x
  for many-short-sequence batches** (64x128: 5.3x; 256x32: 8.0x; 512x32:
  13x), which is the packed-training shape that motivates varlen in the
  first place — and **1.6x on the FA2 fwd+bwd path** (227.9 -> 140.8 ms:
  the recompute backward is now one masked-SDPA autograd call instead of
  32). The rest of the gap to 3.2 ms is, again, lse -> Phase 3b.
- **Skew is handled, not hidden.** A padded batch does `batch x max_len²`
  work; at 1x8192+63x64 that is 15.6 _seconds_ vs the loop's 68 ms. The
  driver picks per call with measured constants (three regimes documented
  in `flash_attn/mps/varlen.py`; sweep: `bench_varlen.py --skew`), and the
  extreme-skew row above shows the heuristic choosing the loop.

### Correctness (nothing moved)

`tests/mps/`: **911 passed** (890 pre-existing — zero tolerance changes,
worst error-budget ratios unchanged including the documented
`float32/lse = 1.0000` watch item — plus 21 new ragged/skew regression
tests in `tests/mps/test_batched_paths.py`). Repo FA2 suite on MPS
(`FLASH_ATTN_TEST_DEVICE=mps`): **14,180 passed**, dropout-free subset
across `varlen_causal` (960), `causal` (960), `varlen_output` (1920),
`output` (1152), `kvcache` (1920), `qkvpacked` (384), `varlen_qkvpacked`
(1440), `deterministic` (960), `varlen_deterministic` (960), `splitkv`
(3456), and the bwd corner cases (68) — every path this change touches,
with zero failures. Padded/masked positions contribute exactly zero
(forward and backward) by construction and by test.

---

## Phase 3b — the lse split + the SDPA-powered backward, measured

**Landed 2026-07-13** (branch `feature/apple-silicon-mps`). Scope: work
items 3 and 4 of the Phase-3 list — the last two. Same machine and
methodology (`torch.mps.synchronize()` before and after every timed region;
medians; "before" measured on the committed Phase-3a code via a detached
worktree, not from memory). The prototype sweeps lived in `agent_space/`
(disposable lab notes, not committed); the public benches
(`benchmarks/mps/bench_attention.py`, `bench_varlen.py [--skew]`) cover the
same paths and reproduce the tables.

### What changed

- **Split forward** (`flash_attn/mps/core.py`): when the flags are
  mask-shaped (no softcap/ALiBi/sink; causal, local windows, varlen
  `seqused`/leftpad all count as mask-shaped now) and the dtype is
  fp16/bf16, `out` comes from one fused-SDPA call (`_sdpa_out` — boolean
  mask built by the same `_build_score_mask` as everything else,
  bottom-right aligned, fully-masked rows unmasked-then-zeroed) and `lse`
  from `_lse_forward`: a streaming fp32 pass over Q blocks that computes
  QK^T (grouped einsum over native KV heads — MPS matmul collapses on
  skinny decode blocks, einsum does not: 2.2 vs 7.3 ms), masks only the
  diagonal strips, truncates K to the causally visible range (with a
  global `max(seqused_k - seqused_q)` bound for varlen, one small sync,
  amortized above 256 query rows), and reduces via
  `lse = amax(scores) - log(amax(softmax(scores)))` — the shifted exp/sum
  runs inside PyTorch's fused fp32 softmax kernel because a
  hand-materialized broadcast `scores - max` is ~3x slower on MPS. lse
  numerics verified against fp64 to the same error as the chunked core,
  including a large-logit stress test.
- **SDPA-powered backward** (`_attention_backward_chunked`): the Q-chunked
  recompute now differentiates SDPA per chunk on fp32 leaves for fp16/bf16
  (boolean keep-mask; ALiBi becomes an additive fp32 bias from the same
  `_alibi_bias` the forward uses), with the manual differentiable core kept
  for softcap, learnable_sink, gradients-through-lse, `seqlen_k == 1`
  (single-key softmax: dq/dk exactly 0 must stay exactly 0) and fp32.
- **INT_MAX guard**: direct SDPA autograd (the no-lse paths) is capped at
  2^30 score elements; past it the recompute backward takes over.
  **Before this, 16k-context training hard-crashed on MPS in every
  configuration** (`MPSGraph does not support tensor dims larger than
INT_MAX`) — reconfirmed on the Phase-3a code before the fix. Now:
  1x16384 h8 d64 FA2 fwd+bwd completes in 402 ms.
- **fp32 dtype gate**: fp32 keeps the Phase-1 chunked/manual paths on the
  lse-producing and backward routes. Its parity budgets are ulp-referenced
  to fp64 AND pinned cross-device (CPU vs MPS agree to 4 ulp); Apple's
  fused kernels are accurate (verified vs fp64) but not bit-deterministic
  across devices. fp16/bf16 — the dtypes anyone trains or serves with on
  this hardware — get all of the speed; no shipped fp32 fast path was
  regressed.
- **Varlen driver** (`flash_attn/mps/varlen.py`): uniform packed lengths
  now pad by zero-copy reshape (the differentiable gather/index_put
  padding costs ~5 ms at 8x2048 — MPS advanced indexing is slow); the
  batched-vs-looped heuristic was re-measured and regime 1 is now a cost
  model with a per-DISTINCT-length term (the lse pass compiles/caches MPS
  graph executables per shape: 32 all-distinct lengths loop at 111 ms
  where 2 distinct lengths of the same area loop at 14.5 ms).

### Dense forward, `return_lse=True` (the FA2 `fwd` obligation) — fp16 causal

| shape           | Phase 3a | Phase 3b     | speedup | raw SDPA (no lse) | 3b / SDPA |
| --------------- | -------- | ------------ | ------- | ----------------- | --------- |
| 32x512 h8 d64   | 10.3 ms  | **6.9 ms**   | 1.5x    | 0.98 ms           | 7.1x      |
| 16x1024 h8 d64  | 17.7 ms  | **10.7 ms**  | 1.7x    | 1.59 ms           | 6.7x      |
| 8x2048 h8 d64   | 33.5 ms  | **19.6 ms**  | 1.7x    | 2.89 ms           | 6.8x      |
| 4x4096 h8 d64   | 64.6 ms  | **38.2 ms**  | 1.7x    | 5.52 ms           | 6.9x      |
| 2x8192 h8 d64   | 128.4 ms | **60.0 ms**  | 2.1x    | 10.70 ms          | 5.6x      |
| 1x16384 h8 d64  | 254.7 ms | **103.9 ms** | 2.5x    | 21.37 ms          | 4.9x      |
| 8x2048 h8 d128  | 41.6 ms  | **25.6 ms**  | 1.6x    | 5.64 ms           | 4.5x      |
| 8x2048 8/2 d64  | 33.0 ms  | **19.1 ms**  | 1.7x    | 2.87 ms           | 6.7x      |
| 1x16384 h8 d128 | 302.6 ms | **133.9 ms** | 2.3x    | 42.88 ms          | 3.1x      |

The honest sentence about the target: the goal was "within ~2x of raw
SDPA"; the landing is **3-7x**. The residual is the fp32 lse pass itself —
QK^T recomputed and reduced in fp32 (the discipline this port does not
trade), on hardware where the fp32 score traffic + exp is 3-5x the cost of
the whole fused fp16 attention. Getting closer than this means either fp16
lse scores (a silently-wrong lse — rejected), trusting SDPA internals to
reconstruct lse (a phantom-key trick was built, measured, and **rejected**:
0.26 lse error under a large-logit stress test), or a fused Metal kernel
(out of scope by the Phase-2 decision).

### Dense forward+backward (training, lse path) — fp16 causal

| shape          | Phase 3a  | Phase 3b     | speedup | vs Phase-2 core      |
| -------------- | --------- | ------------ | ------- | -------------------- |
| 32x512 h8 d64  | 44.4 ms   | **25.2 ms**  | 1.8x    | 52.6 -> 2.1x         |
| 8x2048 h8 d64  | 157.4 ms  | **63.1 ms**  | 2.5x    | 216.7 -> 3.4x        |
| 4x4096 h8 d64  | 311.1 ms  | **114.1 ms** | 2.7x    | 443.9 -> 3.9x        |
| 2x8192 h8 d64  | 618.1 ms  | **203.6 ms** | 3.0x    | 868.9 -> 4.3x        |
| 1x16384 h8 d64 | 1204.8 ms | **367.1 ms** | 3.3x    | 1739.1 -> 4.7x       |
| 8x2048 h8 d128 | 191.6 ms  | **86.8 ms**  | 2.2x    | 311.6 -> 3.6x        |
| 8x2048 8/2 d64 | 205.0 ms  | **89.4 ms**  | 2.3x    | (GQA inversion gone) |

Memory stays flat (Q-chunked recompute) — this is the path that trains 16k+
context where plain SDPA autograd cannot. FA2-seam roundtrip (fwd + explicit
`bwd`): 8x2048 99.4 -> 83.0 ms; 2x8192 377.5 -> 316.1 ms; 1x16384
**crash -> 402.3 ms**.

### Decode (`flash_attn_with_kvcache`, b=32, sq=1, cache 4096, 8/2 hd128)

| variant                 | Phase 2 | Phase 3a | Phase 3b    |
| ----------------------- | ------- | -------- | ----------- |
| uniform `cache_seqlens` | 52.4 ms | 6.41 ms  | **3.71 ms** |
| ragged `cache_seqlens`  | ~53 ms  | 6.22 ms  | **4.10 ms** |

14x cumulative from Phase 2. The no-lse batched-SDPA bound is ~0.5 ms; the
gap is the fp32 lse pass over the whole effective cache (dominated by the
one-time fp32 cast of K and a skinny einsum), which is what `fwd_kvcache`'s
ABI obliges us to produce every token.

### Varlen (strategy sweep highlights, fp16 causal, h8 d64)

| workload                  | 3a (auto)  | 3b (auto)   | note                                     |
| ------------------------- | ---------- | ----------- | ---------------------------------------- |
| 32 x 64..1024 ragged, lse | 45.2 ms    | **36.9 ms** | batched; K-truncation via global bound   |
| 64 x 128 uniform, lse     | 6.4 ms     | **2.9 ms**  | batched via zero-copy reshape            |
| 256 x 32 uniform, lse     | 8.3 ms     | **4.4 ms**  | batched via zero-copy reshape            |
| 256 x 32 uniform, no lse  | —          | **0.96 ms** | was 8.8 ms batched at 3a                 |
| 8 x 2048 uniform, no lse  | 4.31 loop  | **3.7 ms**  | batched now wins (reshape, no gathers)   |
| 1x8192 + 63x64 skew, lse  | 68 ms loop | **45.9 ms** | loop (heuristic; batched would be ~25 s) |

### Correctness (what the gates caught this phase)

- `tests/mps/`: **945 passed** (911 pre-existing + 34 new split-path /
  heuristic regression tests in `tests/mps/test_split_paths.py` and
  `test_batched_paths.py`). **Zero tolerance changes.** The
  `float32/lse = 1.0000` watch-item ratio is unchanged, same worst case
  (it lives on the eager-impl grid, untouched by the split paths).
- The parity grid rejected two would-be regressions during development,
  exactly as designed: (1) a grouped-einsum GQA rewrite of the _reference_
  core moved fp32 MQA dk error to ~3x the in-dtype baseline — reverted
  (the perf-bearing paths use `enable_gqa` SDPA instead; the reference
  keeps the oracle's own repeat formulation); (2) SDPA-recompute for fp32
  broke the 4-ulp cross-device pins — hence the fp32 dtype gate.
- The FA2 suite caught a real torch-MPS bug: integer comparisons against
  0-dim CPU tensors are silently wrong at (2048, 2048) scale on MPS, which
  made the suite's own `construct_local_mask` reference produce 178k wrong
  mask positions whenever `window_size` came from `torch.randint` (and had
  been silently matching this backend's equally-affected pre-Phase-3b mask
  arithmetic). The suite now coerces drawn windows to ints (identical
  values — the CUDA extension's pybind coerces anyway); the backend
  coerces at every entry (`_window_ints`) and pins the equivalence in
  `tests/mps/test_split_paths.py::test_tensor_window_sizes_match_ints`.

## Phase 3c — don't compute the lse when nothing can read it, measured

**Landed 2026-07-13** (branch `feature/apple-silicon-mps`). Same machine
and methodology (sync before and after every timed region; medians;
"before" measured on the committed Phase-3b code in this worktree
immediately prior to the change). The after-numbers reproduce with the
committed bench `benchmarks/mps/bench_fa2_inference.py` (which also
re-asserts that every lse-observable path returns a real, finite lse);
decode and varlen re-run with `benchmarks/mps/bench_varlen.py [--skew]`.

### The observation

Phase 3b made the mandatory `lse` cheap-er (a streaming fp32 pass instead
of the whole chunked forward), but the FA2 ABI made it _mandatory_: `fwd`
always returned an lse, so public FA2 **inference** under `torch.no_grad()`
paid 5-7× a raw SDPA call for a tensor that — with no backward and no
`return_attn_probs` — **nothing could ever read**.

### What changed

- The six FA2 autograd Functions and `flash_attn_with_kvcache` now pass a
  keyword-only, MPS-only `need_lse` hint down to the backend
  (`_need_lse_kwargs` in `flash_attn_interface.py`):
  `need_lse = is_grad or return_softmax`, where `is_grad` is the
  interface's own "will a backward run" bit (grad mode captured at the
  public function + any input requires grad) and `return_softmax` is the
  **user's** `return_attn_probs` — the public flag, not the
  `return_softmax and dropout_p > 0` value the backend receives, because
  `return_attn_probs=True` surfaces `softmax_lse` to the caller even with
  `dropout_p == 0`. For kvcache the gate is `return_softmax_lse` alone
  (no backward exists).
- When `need_lse=False` the backend (`flash_attn/mps/fa2_backend.py`)
  skips the lse pass entirely and puts a **0-element placeholder** in the
  lse slot — never garbage values; any rogue reader fails loudly on shape.
- On CUDA the kwarg dict is empty and the calls are unchanged; the
  torch.ops custom-op schemas are pinned byte-identical by registration
  shims (`_flash_attn_forward_op_impl`, `_flash_attn_varlen_forward_op_impl`).
- Direct callers of `_flash_attn_forward` / `_flash_attn_varlen_forward` /
  the backend ABI (ring-attention-style third-party code reads
  `softmax_lse` from those) default to `need_lse=True`: real lse, always.
- The FA4 seam already gated on `return_lse` and needed nothing.

### Public FA2 inference under `torch.no_grad()` — fp16 causal, h8 d64

| shape  | raw SDPA | 3b (before)      | 3c (after)           | before → after ratio |
| ------ | -------- | ---------------- | -------------------- | -------------------- |
| 8×2048 | 2.89 ms  | 19.21 ms (6.65×) | **3.32 ms (1.15×)**  | 5.8× faster          |
| 2×8192 | 10.73 ms | 59.42 ms (5.54×) | **11.15 ms (1.04×)** | 5.3× faster          |

Training (grad on, fwd+bwd, same shapes): 81.3→81.2 ms and 294.7→294.3 ms —
**unchanged**, as designed (with grad enabled the lse is still computed and
saved for the backward, exactly as before).

### Decode (`flash_attn_with_kvcache`, b=32, sq=1, cache 4096, 8/2 hd128)

| variant                 | Phase 2 | Phase 3a | Phase 3b | Phase 3c    |
| ----------------------- | ------- | -------- | -------- | ----------- |
| uniform `cache_seqlens` | 52.4 ms | 6.41 ms  | 3.71 ms  | **1.88 ms** |
| ragged `cache_seqlens`  | ~53 ms  | 6.22 ms  | 4.10 ms  | **0.87 ms** |

(raw batched-SDPA decode bound: 0.51 ms. `return_softmax_lse=True` still
pays the 3b price, and still gets a real, verified lse.)

### Varlen (public `flash_attn_varlen_func` fwd under no_grad, 32×64..1024 ragged, h8 d64)

4.52 ms auto (was ~37 ms when the seam demanded lse unconditionally) — the
driver now sees `return_lse=False` at inference and regime 2/3 of the
Phase-3b heuristic applies unmodified. The `--skew` sweep was re-run in
full: auto picks the winning strategy (or ties within noise) in every case,
including both adversarial skews (batched there would be 384 ms / 22 s;
auto loops at 12.7 / 45.3 ms with lse, 3.1 / 8.9 ms without). **No
constants needed retuning.**

### The exactness argument (why no fabricated lse can escape)

`softmax_lse` from the dense/varlen forward is observable in exactly two
ways: (1) returned to the user when `return_attn_probs=True` — gate keeps
`need_lse=True`; (2) saved for backward and passed to `bwd`/`varlen_bwd` —
gate keeps `need_lse=True` whenever a backward can run (and the MPS
recompute backward ignores the lse anyway). From `fwd_kvcache` it is
observable only via `return_softmax_lse=True` — gated on precisely that.
Everything else receives a bare `out`; the skipped-lse slot is a 0-element
tensor, so any unforeseen reader crashes on shape instead of consuming
wrong numbers. Pinned by
`tests/mps/test_fa2_seam.py::test_fa2_need_lse_gate` (skips at inference,
computes when observable, real values equal to the always-computed path,
defaults preserved for direct/third-party callers).

### Test-suite hygiene (Task 2 of this phase)

`tests/test_flash_attn.py` now skips unsupported features on MPS with a
named reason (autouse fixture, no-op on CUDA): dropout (the backend raises
by design), paged-KV `block_table` (raises), rotary-in-kvcache (the test's
own oracle needs triton). Deterministic 1500-test random sample of the
508,774-test suite (seed 1337): **479 passed, 1021 skipped
(271 dropout + 435 paged-KV + 315 rotary), 0 failed, 100 s.**

## Phase 3d — FA2 training

On the M4 Max with PyTorch 2.16.0, I compared the public FA2 API at
`3e3bcea` with the chunked backward changes. Each run used fp16, eight heads,
head dimension 64 and a fixed random output gradient. Backward reuses the
forward graph. Training includes a fresh forward and backward. Neither case
includes an optimizer step.

The table shows the range of two run medians in milliseconds, rounded to
one decimal. The first run timed the baseline first with nine iterations,
then the second reversed the order with 15 iterations. Both used three
warmups and synchronized MPS around each measurement.

| Batch × tokens | Attention | Backward before | Backward after | Training before | Training after | Extra backward MiB before → after |
|---|---|---:|---:|---:|---:|---:|
| 2 × 1024 | causal | 14.6–14.8 | 15.2–15.4 | 21.5–25.0 | 14.1–16.1 | 166–168 → 117 |
| 2 × 2048 | causal | 47.9–53.9 | 31.5–33.3 | 54.8–69.1 | 40.6–40.9 | 592–600 → 222 |
| 1 × 4096 | causal | 103.1–104.1 | 67.0–85.5 | 103.0–137.8 | 69.7–81.5 | 1092–1112 → 221–229 |
| 1 × 4096 | causal, left window 256 | 115.4–122.9 | 23.4–27.7 | 157.0–164.2 | 31.9–32.3 | 1128 → 91–92 |
| 2 × 2048 | noncausal | 19.4–54.4 | 47.0–56.0 | 30.3–73.1 | 48.2–51.1 | 608–609 → 608–612 |

The clearest benefit is local attention. Only visible K/V slices participate
in each chunk's backward. At 1,024 tokens backward alone was slightly slower,
while the full step benefited from skipping the unrequested LSE pass. The
noncausal control uses the same direct SDPA backward in both versions.
Timings varied substantially under load, especially for that control, so
these results do not establish a speedup for noncausal attention. Memory
figures sample live PyTorch allocations above the start of the operation
and can miss brief peaks. They exclude Metal driver and allocator caches.

Run the same script against each checkout, setting `PYTHONPATH` to its root.

```sh
PYTHONPATH=. python benchmarks/mps/bench_backward.py --iters 15
```

## Fused Metal backward

On an M4 Max with PyTorch 2.16.0, I compared the public FA2 API using
fp16, batch size 1, eight heads and head dimension 64. Each cell shows
the range of two run medians in milliseconds, or the range of sampled
extra memory in MiB. Each run used three warmups and 11 synchronized
iterations. I reversed the order in the second run. The training column
includes the forward and backward passes and excludes the optimizer.

| Tokens | Attention | PyTorch backward | Metal backward | PyTorch training | Metal training | Extra backward MiB, PyTorch → Metal |
|---|---|---:|---:|---:|---:|---:|
| 2048 | causal | 16.0–23.6 | 8.4–11.1 | 18.6–22.7 | 14.0–15.2 | 113 → 22–30 |
| 4096 | causal | 72.3–77.9 | 32.8–34.0 | 70.1–78.7 | 34.0–41.6 | 221–229 → 36 |
| 4096 | noncausal | 88.1–92.3 | 62.8–71.0 | 77.7–87.0 | 64.7–69.9 | 1092 → 36–44 |

Memory savings were more consistent than latency improvements. The live
allocation sampler can miss short-lived tensors and excludes driver caches.
Timing varied substantially with system load. In a separate five-iteration
run, causal backward at 4,096 tokens took 27.2 ms with PyTorch and 32.0 ms
with Metal. At 2,048 tokens noncausal backward took 5.9 ms with PyTorch and
9.8 ms with Metal in that run. The default cutoffs prioritize memory on long
sequences. The one-time shader build and layout check are outside the timings.

Run both orders from the repository root. Add `--bf16` for bfloat16.
The comparison forces the Metal path even below the automatic cutoffs.

```sh
PYTHONPATH=. python benchmarks/mps/bench_backward.py --compare-metal baseline-first --iters 11
PYTHONPATH=. python benchmarks/mps/bench_backward.py --compare-metal metal-first --iters 11
```

### Head dimension 128

The same M4 Max and PyTorch 2.16.0 setup used fp16, batch size 1 and eight
heads. Each run used three warmups and nine synchronized iterations. The
table shows the range of the two medians in milliseconds, with the order
reversed between runs. Extra memory is sampled live allocation above the
start of backward, in MiB. The sampler can miss short-lived allocations.

| Tokens | Attention | PyTorch backward | Metal backward | PyTorch training | Metal training | Extra backward MiB, PyTorch → Metal |
|---|---|---:|---:|---:|---:|---:|
| 2048 | causal | 30.4–38.3 | 16.0 | 33.3–40.0 | 22.0–23.2 | 156–164 → 12–16 |
| 4096 | causal | 95.2–97.4 | 87.1–102.2 | 99.7–101.5 | 79.6–88.1 | 302–318 → 72–104 |
| 4096 | noncausal | 81.5–134.7 | 165.3–204.7 | 114.0–133.6 | 157.8–168.7 | 1160–1232 → 40–88 |

At 2,048 tokens the causal path was faster in both runs. At 4,096 tokens
causal backward timings overlapped, while the combined forward and backward
took less time in both runs. The noncausal path saved over 1 GiB of sampled
temporary memory at 4,096 tokens but was slower in both runs. It remains
opt-in for this head dimension.

```sh
PYTHONPATH=. python benchmarks/mps/bench_backward.py --head-dim 128 --compare-metal baseline-first --iters 9
PYTHONPATH=. python benchmarks/mps/bench_backward.py --head-dim 128 --compare-metal metal-first --iters 9
```

### Grouped-query attention

On an M4 Max with PyTorch 2.16.0, eight query heads shared two KV heads.
The public FA2 backward used fp16 and batch size 1. Each run used three
warmups and seven synchronized iterations. The table gives the range of
median times from two runs in opposite orders. The memory columns sample
extra live PyTorch allocations and can miss brief peaks.

| Head dimension | Tokens | Attention | PyTorch ms | Metal ms | PyTorch MiB | Metal MiB |
|---|---:|---|---:|---:|---:|---:|
| 64 | 2048 | causal | 14.5–14.9 | 8.0–8.5 | 102 | 3–17 |
| 64 | 4096 | causal | 54.9–63.6 | 15.4–25.8 | 197–207 | 16–18 |
| 64 | 4096 | noncausal | 79.7–95.6 | 39.0–42.8 | 1086–1109 | 18–24 |
| 128 | 2048 | causal | 23.4–32.7 | 16.1–17.0 | 134–136 | 12–24 |
| 128 | 4096 | causal | 33.6–103.5 | 38.0–58.2 | 255 | 32–48 |
| 128 | 4096 | noncausal | 31.5–127.0 | 84.1–167.1 | 1148–1172 | 20–32 |

Results varied under load, especially at head dimension 128. At 4,096
tokens with 128-wide heads, causal backward was faster in one run and
slower in the other. Noncausal backward used over 1 GiB less sampled
memory but was slower in both runs, so it remains opt-in at that width.
The [dispatch thresholds](MPS_STATUS.md#fused-metal-backward) apply to MHA,
GQA and MQA.

To repeat these runs, use the following commands from the repository root.
Use `--kv-heads 1` to measure multi-query attention or omit the option for
eight independent KV heads.

```sh
for dim in 64 128; do
    for order in baseline-first metal-first; do
        PYTHONPATH=. python benchmarks/mps/bench_backward.py --head-dim "$dim" \
            --kv-heads 2 --compare-metal "$order" --iters 7
    done
done
```

### Partial tiles

The previous implementation (`ede6c20`) used PyTorch for 2,049 and 4,097
tokens and the aligned Metal kernel for 4,096. The new implementation
uses Metal at all three lengths. I compared the two implementations in the
same process on an M4 Max using PyTorch 2.16.0, causal fp16 attention,
batch size 1, eight query heads and two KV heads. Each cell shows the two
run medians in milliseconds, sorted from low to high. Each run used three
warmups and seven synchronized iterations. The second run reversed the order.

| Head dimension | Tokens | Previous backward | New backward | Previous forward + backward | New forward + backward |
|---|---:|---:|---:|---:|---:|
| 64 | 2049 | 23.23–24.06 | 7.84–7.97 | 24.39–24.85 | 8.05–10.50 |
| 64 | 4096 | 16.02–16.99 | 15.36–16.10 | 21.75–24.03 | 23.97–23.98 |
| 64 | 4097 | 77.02–102.50 | 15.96–18.35 | 70.14–76.11 | 23.94–23.99 |
| 128 | 2049 | 24.29–31.95 | 15.98–16.04 | 34.85–40.02 | 17.01–23.06 |
| 128 | 4096 | 52.01–55.97 | 56.11–56.64 | 64.01–64.98 | 64.49–68.65 |
| 128 | 4097 | 88.07–122.91 | 51.89–54.86 | 88.46–119.73 | 55.89–62.93 |

At both head dimensions the partial tiles improved backward time in both
runs. The aligned control was slightly slower at head dimension 128. System
load varied, so these measurements do not establish a general change in
aligned performance.

Use `--lengths` to compare the PyTorch fallback and the current Metal path
around a boundary. The command forces Metal even below the default cutoffs.
For aligned lengths its baseline is PyTorch, whereas the table above uses
the previous Metal implementation as the aligned control.

```sh
PYTHONPATH=. python benchmarks/mps/bench_backward.py --head-dim 64 --kv-heads 2 \
    --compare-metal baseline-first --lengths 2049 4095 4096 4097 --iters 7
```

### Sliding windows

The FA2 backward skips blocks outside each window in both passes. The
comparison used the existing chunked PyTorch backward as the baseline.
On an M4 Max with PyTorch 2.16.0, the inputs were fp16, batch size 1,
eight query heads and two KV heads. Each cell gives the range of medians
in milliseconds from two runs in opposite orders. Each run used three
warmups and seven synchronized iterations. The causal run used 256 earlier
tokens and the current token. The two-sided run also included up to 63
later tokens.

| Head dimension | Tokens | Window | PyTorch backward | Metal backward | PyTorch forward + backward | Metal forward + backward |
|---|---:|---|---:|---:|---:|---:|
| 64 | 1024 | (256, 0) | 7.98–8.96 | 1.32–2.36 | 7.51–7.75 | 6.42–7.04 |
| 64 | 1024 | (256, 63) | 7.23–8.59 | 1.37–2.92 | 8.41–8.97 | 6.41–6.62 |
| 64 | 4096 | (256, 0) | 23.24–23.95 | 6.94–8.92 | 33.18–40.61 | 12.60–16.17 |
| 64 | 4096 | (256, 63) | 28.93–30.71 | 7.96–7.97 | 33.09–39.36 | 22.63–31.97 |
| 128 | 1024 | (256, 0) | 11.14–11.29 | 6.55–6.64 | 6.28–21.94 | 7.97–8.03 |
| 128 | 1024 | (256, 63) | 10.48–14.86 | 6.89–7.57 | 15.24–15.94 | 8.00–9.87 |
| 128 | 4096 | (256, 0) | 37.60–40.11 | 12.16–15.01 | 38.41–55.08 | 25.04–32.90 |
| 128 | 4096 | (256, 63) | 24.62–38.68 | 14.14–16.16 | 53.91–79.59 | 29.42–43.15 |

Metal reduced backward time in both orders at both head dimensions.
Full-step timings were more variable. The forward pass still uses the
existing PyTorch mask path. The [automatic dispatch rule](MPS_STATUS.md#fused-metal-backward)
uses a window span of at most half the sequence as a heuristic. Wider
windows keep the existing dense thresholds.

The benchmark also covers 2,049 tokens to exercise a partial tile.
The causal run sets the second radius to zero.

```sh
for order in baseline-first metal-first; do
    for dim in 64 128; do
        PYTHONPATH=. python benchmarks/mps/bench_backward.py --head-dim "$dim" \
            --kv-heads 2 --window-size 256 63 --lengths 1024 2049 4096 \
            --compare-metal "$order" --iters 7
    done
done
```

### Cross-attention

These results predate the [dimension 128 update](#tuning-head-dimension-128).

On an M4 Max with PyTorch 2.16.0, we compared the public FA2 backward
with and without Metal. Inputs were fp16 with batch size 1, eight query
heads and two KV heads. Times are medians in milliseconds over seven
synchronized iterations after three warmups. Ranges cover both execution
orders. Q and KV are token counts.

| Q | KV | Head dimension | Mask | PyTorch backward | Metal backward |
|---:|---:|---:|---|---:|---:|
| 2048 | 4096 | 64 | Causal | 10.77–10.94 | 7.34–7.38 |
| 2048 | 4096 | 64 | None | 9.96–10.41 | 9.74–9.80 |
| 4096 | 2048 | 64 | Causal | 4.62–4.81 | 3.31 |
| 4096 | 2048 | 64 | None | 10.85–11.20 | 9.43–9.48 |
| 4096 | 2048 | 128 | Causal | 7.80–7.93 | 8.76–8.77 |
| 4096 | 2048 | 128 | None | 15.68–15.98 | 35.00–35.28 |
| 4096 | 2049 | 64 | Window (256, 63) | 3.31–3.39 | 1.37–1.41 |
| 4096 | 2049 | 128 | Window (256, 63) | 5.30–5.37 | 2.88 |

At dimension 64 with 4,096 queries, 2,048 keys and no mask, sampled
extra backward memory fell from 581–583 MiB to 15 MiB. Sampling can miss
short-lived allocations. Forward plus backward took 10.73–10.91 ms with
Metal and 12.31–12.32 ms with PyTorch. For the same lengths at dimension
128, the original dense Metal backward was slower. The tuned kernel now
runs automatically for this causal shape. See the
[updated measurements](#tuning-head-dimension-128).

```sh
for order in baseline-first metal-first; do
    PYTHONPATH=. python benchmarks/mps/bench_backward.py --head-dim 64 \
        --kv-heads 2 --lengths 2048 --kv-length 4096 --compare-metal "$order" --iters 7
    for dim in 64 128; do
        PYTHONPATH=. python benchmarks/mps/bench_backward.py --head-dim "$dim" \
            --kv-heads 2 --lengths 4096 --kv-length 2048 --compare-metal "$order" --iters 7
        PYTHONPATH=. python benchmarks/mps/bench_backward.py --head-dim "$dim" \
            --kv-heads 2 --lengths 4096 --kv-length 2049 --window-size 256 63 \
            --compare-metal "$order" --iters 7
    done
done
```

### Fused Metal forward

These timings compare the public FA2 forward with the Metal forward disabled
and forced. Each range covers two runs in opposite orders on an M4 Max with
PyTorch 2.16.0. Each run used three warmups and seven synchronized iterations.
Times are medians in milliseconds for fp16, batch size 1, eight query heads
and two KV heads. Q and KV are token counts.

| Q | KV | Head dimension | Mask | LSE requested | PyTorch | Metal |
|---:|---:|---:|---|---|---:|---:|
| 4096 | 4096 | 64 | None | No | 2.90–2.93 | 4.03–4.04 |
| 4096 | 4096 | 64 | Causal | No | 1.74–1.76 | 2.28–2.30 |
| 4096 | 4096 | 64 | Causal | Yes | 9.30–9.34 | 2.32–2.33 |
| 4096 | 4096 | 128 | Causal | Yes | 11.90–11.97 | 8.00 |
| 4096 | 2048 | 64 | Causal | No | 1.97–2.00 | 0.90–0.91 |
| 4096 | 2048 | 128 | Causal | No | 3.39–3.54 | 2.24–2.25 |
| 4096 | 4096 | 64 | Window (256, 63) | No | 3.91–3.97 | 0.54–0.55 |
| 4096 | 4096 | 128 | Window (256, 63) | No | 6.66–6.68 | 1.59 |
| 8192 | 8192 | 64 | Window (256, 0) | No | 14.93–14.96 | 0.83–0.84 |
| 8192 | 8192 | 64 | Window (256, 63) | No | 15.75–15.77 | 0.92–0.94 |
| 8192 | 8192 | 128 | Window (256, 63) | No | 25.78–27.78 | 3.02–3.05 |

The [automatic selection rules](MPS_STATUS.md#fused-metal-forward) keep
ordinary dense attention on SDPA. Metal can skip most tiles for narrow
windows or fully masked prefixes. It can also compute the requested LSE
while processing the values, saving a separate pass over Q and K.

With the existing Metal backward active in both runs, forward plus backward
at 4,096 tokens, head dimension 64 and window (256, 63) took 5.90–5.93 ms
with PyTorch forward and 2.45–2.93 ms with Metal forward. Causal attention
with 4,096 queries and 2,048 keys took 4.95–4.97 ms and 3.88–3.98 ms
respectively.

Run each command again with `--metal-first` to reverse the order. Use
`--bf16` for bfloat16 and `--kv-heads 8` for multi-head attention.

```sh
export PYTHONPATH=.
for dim in 64 128; do
    python benchmarks/mps/bench_forward.py --head-dim "$dim" --lengths 4096 8192 --window-size 256 63
    python benchmarks/mps/bench_forward.py --head-dim "$dim" --lengths 8192 --window-size 256 0 --causal
    python benchmarks/mps/bench_forward.py --head-dim "$dim" --lengths 4096 --causal --lse
    python benchmarks/mps/bench_forward.py --head-dim "$dim" --lengths 4096 --kv-length 2048 --causal
done
```


### Tuning head dimension 128

The forward kernel now reuses each KV fragment across sixteen queries.
Both kernels pack the inputs they stream into contiguous 8 × 8 tiles.
The timings include packing, padding and the public FA2 interface.

We compared the merged kernels at `4f89119`, the tuned kernels and the
PyTorch fallback in the same process on an M4 Max with PyTorch 2.16.0.
Inputs were fp16, batch size 1, eight query heads and two KV heads. Q and
KV are token counts. Each range gives the medians in milliseconds from
two runs in opposite orders, each with three warmups and five synchronized
iterations. We forced each path to isolate the change. Automatic dispatch
selects forward and backward independently.

| Workload | Q | KV | Previous Metal | Tuned Metal | PyTorch |
|---|---:|---:|---:|---:|---:|
| Full forward | 4096 | 4096 | 22.08–24.72 | 9.51–10.97 | 5.76–6.50 |
| Full forward with LSE | 4096 | 4096 | 21.97–26.01 | 10.32–10.53 | 14.45–14.59 |
| Full backward | 4096 | 4096 | 81.59–83.62 | 49.47–52.04 | 29.90–30.74 |
| Causal backward | 4096 | 4096 | 39.60–40.21 | 24.62–25.92 | 30.08–30.92 |
| Causal cross-attention forward | 4096 | 2048 | 2.36–2.38 | 1.70–1.72 | 3.41–3.56 |
| Causal cross-attention backward | 4096 | 2048 | 9.02–10.01 | 6.53–6.56 | 7.67–7.85 |
| Causal cross-attention forward + backward | 4096 | 2048 | 11.05–11.26 | 7.97–8.08 | 11.00–11.83 |
| Window (256, 63) forward + backward | 4096 | 4096 | 9.20–9.94 | 5.89–6.31 | 16.17–17.10 |

PyTorch still wins full attention without LSE. Requesting LSE changes
the comparison because Metal computes it during the forward pass.
At 8,192 tokens, a separate full forward comparison with LSE took
46.22–46.33 ms on Metal and 52.97–56.10 ms on PyTorch. For causal
cross-attention, a long prefix of fully masked queries lets the Metal
kernels skip work in both directions. See the
[dispatch rules](MPS_STATUS.md#fused-metal-forward).

With both switches set to `auto`, a separate forward-plus-backward
comparison used seven iterations per run, again in opposite orders.
These figures include the normal choice of kernel for each pass.

| Mask | Q | KV | Previous default (ms) | Tuned default (ms) |
|---|---:|---:|---:|---:|
| Causal | 4096 | 4096 | 43.82–44.18 | 28.67–28.78 |
| Causal | 4096 | 2048 | 9.91–9.93 | 7.85–7.87 |
| Window (256, 63) | 4096 | 4096 | 9.07–10.07 | 5.77–5.87 |
| None | 4096 | 4096 | 35.98–36.05 | 34.13–36.17 |

To compare revisions, run the commands below from each checkout. Add
`--metal-first` to the forward commands and use `--compare-metal metal-first`
for backward to reverse the order. The backward benchmark toggles only
backward, so compare the baseline row with forward disabled to the Metal
row with forward enabled for the full training comparison.

```sh
export PYTHONPATH=.
python benchmarks/mps/bench_forward.py --head-dim 128 --lengths 4096 --iters 5
python benchmarks/mps/bench_forward.py --head-dim 128 --lengths 4096 8192 --lse --iters 5
python benchmarks/mps/bench_forward.py --head-dim 128 --lengths 4096 --kv-length 2048 --causal --iters 5
bench_hd128_backward() {
    python benchmarks/mps/bench_backward.py --head-dim 128 --kv-heads 2 \
        --lengths 4096 --iters 5 --compare-metal baseline-first "$@"
}
for mode in 0 1; do
    FLASH_ATTENTION_MPS_METAL_FORWARD="$mode" bench_hd128_backward
    FLASH_ATTENTION_MPS_METAL_FORWARD="$mode" bench_hd128_backward --kv-length 2048
    FLASH_ATTENTION_MPS_METAL_FORWARD="$mode" bench_hd128_backward --window-size 256 63
done
```

### Uniform packed batches

On an M4 Max with PyTorch 2.16.0, two 2,048-token sequences with a
`(256, 63)` window and head dimension 64 took about **3.1 ms** for forward
and backward with automatic dispatch, down from **16.3 ms** with both
Metal kernels disabled.

These timings cover the public `flash_attn_varlen_func` call, including
reading sequence offsets. Inputs were FP16 with two sequences, eight query
heads and two KV heads. Q and KV lengths are per sequence. Forward requests
log-sum-exp (LSE) with `return_attn_probs=True`. Training runs forward and
`torch.autograd.grad` without requesting LSE. Each cell shows the median
time in milliseconds over seven iterations after three warmups, with the
range spanning two runs in opposite order.

| Head dim | Q | KV | Mask | PyTorch fwd + LSE | Auto fwd + LSE | PyTorch train | Auto train |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 64 | 2048 | 2048 | causal | 5.56–5.69 | 1.67–2.32 | 13.65–13.73 | 8.00–8.05 |
| 64 | 2048 | 2048 | (256, 63) | 5.73–5.85 | 0.91–0.96 | 16.20–16.36 | 3.03–3.30 |
| 64 | 4096 | 2048 | causal | 10.27–10.33 | 1.76–2.01 | 30.86–30.97 | 8.72–9.04 |
| 128 | 2048 | 2048 | causal | 6.76–6.99 | 3.30–3.36 | 19.05–19.09 | 16.38–16.89 |
| 128 | 2048 | 2048 | (256, 63) | 8.04–8.69 | 1.61–1.65 | 23.64–24.07 | 6.49–7.56 |
| 128 | 4096 | 2048 | causal | 14.96 | 3.69–4.63 | 45.70–48.11 | 19.00–19.87 |

Automatic [dispatch](MPS_STATUS.md#uniform-packed-batches) selected SDPA
forward and Metal backward for square causal training. The windowed and
cross-attention training cases used Metal for both passes. The older
`--skew` sweep measures the PyTorch driver's batching heuristic.

```sh
PYTHONPATH=. python benchmarks/mps/bench_varlen.py --uniform
PYTHONPATH=. python benchmarks/mps/bench_varlen.py --uniform --auto-first
```

### Mixed-length packed batches

On an M4 Max, grouping four interleaved sequences of lengths 2,048, 3,072,
2,048 and 3,072 reduced sliding-window forward and backward from **48.33 ms**
to **6.38–6.54 ms** at head dimension 64. Each pair of matching lengths
shared one dense call per pass. Even with 32 different lengths, running
each sequence separately took **15.39–15.68 ms** against **52.91–53.60 ms**
for the PyTorch driver.

The public `flash_attn_varlen_func` timings include offset readback, grouping
and restoring the original order. The setup matched the uniform benchmark
above with PyTorch 2.16.0, FP16, eight query heads and two KV heads.
Each cell reports median milliseconds over seven synchronized iterations
after three warmups, with the range spanning opposite measurement orders.
PyTorch disables both Metal switches. Auto uses the
[per-pass selection rules](MPS_STATUS.md#mixed-length-packed-batches).
Forward requests LSE. Training runs forward and backward without requesting LSE.

| Lengths | Head dim | Mask | PyTorch fwd + LSE | Auto fwd + LSE | PyTorch train | Auto train |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Interleaved | 64 | causal | 15.95–16.56 | 4.05–4.06 | 61.76–63.63 | 21.14–23.46 |
| Interleaved | 64 | local | 18.19–18.37 | 1.65–1.70 | 48.33 | 6.38–6.54 |
| Cross | 64 | causal | 33.33–33.70 | 4.83–4.86 | 92.30 | 23.03–24.43 |
| Interleaved | 128 | causal | 20.54–21.01 | 10.52–11.86 | 90.83–92.41 | 53.94–57.21 |
| Interleaved | 128 | local | 24.71–25.70 | 3.27–3.30 | 71.13–71.76 | 15.25–15.81 |
| Cross | 128 | causal | 46.56–47.11 | 11.77–11.81 | 138.84–140.37 | 62.78–65.99 |
| Interleaved | 128 | full | 25.49–25.69 | 17.54–17.69 | 94.92–95.27 | 96.53–98.18 |
| Adjacent | 64 | local | 18.49–19.27 | 1.46–1.72 | 48.28–48.91 | 6.55–6.60 |
| 1,024 and 1,536 alternating four times | 64 | local | 10.20–10.24 | 1.71–1.78 | 27.36–28.31 | 6.68–6.70 |
| 4 distinct, 2,048–2,981 | 64 | local | 17.18 | 1.76–1.79 | 44.44–46.10 | 6.46–6.80 |
| 8 distinct, 179–1,013 | 64 | local | 9.79–10.02 | 1.29–1.32 | 22.77–24.48 | 4.94–5.30 |
| 32 distinct, 257–784 | 64 | local | 20.51–21.41 | 3.08–3.13 | 52.91–53.60 | 15.39–15.68 |

Local uses `window_size=(256, 63)`. Adjacent puts the two 2,048-token
sequences first. Cross doubles the query lengths in the interleaved case
and keeps the KV lengths unchanged. Full attention at head dimension 128
keeps both training passes on PyTorch. Forcing both kernels in a separate
trial increased training time from 98.21 to 112.95 ms.

In a separate experiment with the group limit raised, 64 distinct lengths
from 128 through 191 took 15.00–15.12 ms for local training versus
14.79–15.73 ms on PyTorch. The grouped adapter caps dispatch at 32 groups to
bound launch overhead. For many short, distinct lengths the native packed
kernels below use one forward and two backward attention dispatches.

```sh
PYTHONPATH=. python benchmarks/mps/bench_varlen.py --mixed
PYTHONPATH=. python benchmarks/mps/bench_varlen.py --mixed --auto-first
```

### Native packed forward

On an M4 Max, causal forward for 64 sequences of 128 through 191 tokens
at head dimension 64 fell from **4.42–4.58 ms to 1.23–1.26 ms**. With
16 sequences of 128 through 143 tokens, the new kernel replaced 16 grouped
calls and reduced forward time from **1.02–1.09 ms to 0.64–0.71 ms**.

These are **forward-only** timings of `flash_attn_varlen_func`, including
offset readback and dispatch. PyTorch 2.16.0, FP16, eight query heads, two
KV heads. Each row uses one sequence per integer length in the range.
Cross-attention reverses the KV lengths. Local uses `window_size=(256, 63)`.
Each cell gives the range of two medians in milliseconds, with seven
synchronized calls after three warmups in each measurement order.

| Head dim | Q lengths | Mask | LSE | PyTorch | Previous | Native auto |
| ---: | --- | --- | --- | ---: | ---: | ---: |
| 64 | 1–64 | Full | No | 2.71–2.76 | 2.64–2.85 | 0.61–1.21 |
| 64 | 128–143 | Causal | No | 1.03–1.08 | 1.02–1.09 | 0.64–0.71 |
| 64 | 128–191 | Causal | No | 4.37–4.56 | 4.42–4.58 | 1.23–1.26 |
| 64 | 128–191 | Local | Yes | 6.17–6.23 | 6.08–6.14 | 1.52–1.60 |
| 64 | 128–191 | Causal cross | Yes | 5.98–6.11 | 6.15–6.20 | 1.24–1.30 |
| 64 | 400–463 | Local | Yes | 19.37–19.60 | 19.35–19.53 | 4.64–4.76 |
| 128 | 1–64 | Full | No | 2.70–3.39 | 2.67–3.44 | 0.58–1.15 |
| 128 | 128–143 | Causal | No | 1.37–1.49 | 2.06–2.08 | 0.91–0.92 |
| 128 | 128–191 | Causal | No | 6.85–6.99 | 6.85–6.87 | 2.03–2.07 |
| 128 | 128–191 | Local | Yes | 9.19–9.22 | 9.10–9.16 | 2.50–2.87 |
| 128 | 128–191 | Causal cross | Yes | 9.06–9.48 | 9.10–9.45 | 2.11–2.17 |
| 128 | 400–463 | Local | Yes | 28.71–31.23 | 28.36–28.53 | 8.58–8.77 |

PyTorch disables both Metal forward paths. Previous disables only the
native kernel, so the 16-sequence cases use grouped Metal and the
64-sequence cases use PyTorch. Native auto uses the
[default policy](MPS_STATUS.md#native-packed-forward). For longer inputs
without LSE, SDPA can be faster. In an exploratory run for 64 distinct
lengths from 400 to 463 at head dimension 128, forcing native full
attention took 13.11 ms compared with 7.84 ms for PyTorch. Those shapes
stay on the existing path.

```sh
PYTHONPATH=. python benchmarks/mps/bench_varlen.py --native
PYTHONPATH=. python benchmarks/mps/bench_varlen.py --native --auto-first
```

### Native packed backward

For 64 documents of 128 through 191 tokens on an M4 Max, FP16 causal
attention at head dimension 64 took **6.31–8.40 ms** for forward and
backward together. The same forward with PyTorch backward took
**13.23–16.59 ms**. FA2 used one attention dispatch for forward and two
for backward. The timings include packing, reading offsets and copying
gradients into the destination buffers.

The benchmark calls `flash_attn_varlen_func` and `torch.autograd.grad`
with eight query heads and two KV heads on PyTorch 2.16.0. Each integer
length in the range occurs once. Cross-attention reverses the KV lengths.
Local uses `window_size=(32, 8)`. Both modes use the same native forward
without requesting LSE. Previous disables only native backward, so the
16-document case uses grouped Metal backward and the 64-document cases
use PyTorch backward. Auto uses the [new selection rules](MPS_STATUS.md#native-packed-backward).

Each range spans the medians of two runs in opposite measurement orders.
Each run used three warmups and seven synchronized calls. Times are in
milliseconds.

| Head dim | Type | Q lengths | Mask | Previous | Auto |
| ---: | --- | --- | --- | ---: | ---: |
| 64 | FP16 | 128–143 | Causal | 5.62–5.96 | 2.80–6.06 |
| 64 | FP16 | 128–191 | Causal | 13.23–16.59 | 6.31–8.40 |
| 64 | FP16 | 128–191 | Local | 12.26–13.91 | 4.06–4.41 |
| 64 | BF16 | 128–191 | Causal cross | 13.45–13.85 | 5.22–5.27 |
| 64 | BF16 | 1–64 | Full | 4.94–5.10 | 1.72–1.81 |
| 128 | FP16 | 128–143 | Causal | 9.38–9.67 | 3.80–3.91 |
| 128 | FP16 | 128–191 | Causal | 24.22–25.39 | 13.54–14.25 |
| 128 | FP16 | 128–191 | Local | 26.47–28.29 | 14.25–14.53 |
| 128 | BF16 | 128–191 | Causal cross | 32.59–33.54 | 17.97–21.08 |
| 128 | BF16 | 1–64 | Full | 9.98–10.54 | 4.23–4.59 |

The 16-document FP16 case at dimension 64 was slower in one run.
In a follow-up with 31 paired measurements alternating the order,
native backward won all 31 pairs, with medians of 2.24 ms versus 4.96 ms.
Longer sequences can favor PyTorch. For 64 lengths from 320 to 383,
forcing native backward on FP16 full attention at dimension 128 took
69.23 ms versus 53.41 ms with the previous path. Automatic selection
keeps the previous path there.

```sh
PYTHONPATH=. python benchmarks/mps/bench_varlen.py --native-backward
PYTHONPATH=. python benchmarks/mps/bench_varlen.py --native-backward --auto-first
```

A separate training check included a linear projection from 32 features,
four query heads, one KV head, causal attention, a squared-error loss and
an SGD update. Both runs started from identical weights and used the same
64 documents of 128 through 191 tokens. Over ten steps the loss decreased
at every step and gradients stayed finite. Median step time after three
warmups fell from 12.03 to 6.77 ms for FP16 self-attention at dimension 64
and from 16.04 to 9.89 ms for BF16 cross-attention at dimension 128.

### Longer packed batches

On an M4 Max with PyTorch 2.16.0, the largest gains came from narrow
sliding windows. For 40 documents of 985 through 1,024 tokens, the
packed kernels skip masked tiles and can read contiguous inputs without
transposing them for backward. At head dimension 128, backward streams
32 rows per block for these windows, halving the number of score and
score-gradient tiles held at once.

The table measures `flash_attn_varlen_func` and `torch.autograd.grad`
together, with eight query heads and two KV heads, without LSE. Each
integer Q length occurs once. FP16 uses matching KV lengths. BF16
cross-attention reverses the KV lengths. Local uses `window_size=(64, 8)`.
Causal uses the entire visible prefix. Previous disables both native
packed passes, giving PyTorch for these batches above the group cap.
Automatic uses Metal for both local passes and only for backward in
the causal rows.

Times are milliseconds. Each range spans two medians from runs that
started in opposite orders. Each run alternated the order of paired calls
on identical inputs, with three warmups and seven synchronized measurements
per mode. Other workloads were active on this Mac, so use the paired
comparisons within each row. The script also reports interquartile ranges.

| Head dim | Type | Q lengths | Mask | Previous | Automatic |
| ---: | --- | --- | --- | ---: | ---: |
| 64 | FP16 | 473–512 | Local | 75.86–76.75 | 15.52–17.66 |
| 64 | FP16 | 985–1,024 | Local | 243.92–253.49 | 39.14–41.99 |
| 64 | FP16 | 473–512 | Causal | 63.41–64.72 | 31.36–43.13 |
| 64 | BF16 | 473–512 | Local | 71.37–72.70 | 13.95–19.00 |
| 64 | BF16 | 985–1,024 | Local | 222.82–261.71 | 46.02–46.18 |
| 64 | BF16 | 473–512 | Causal | 69.95–76.34 | 42.41–43.88 |
| 128 | FP16 | 473–512 | Local | 126.52–129.86 | 33.49–38.95 |
| 128 | FP16 | 985–1,024 | Local | 407.36–424.08 | 71.32–74.80 |
| 128 | BF16 | 473–512 | Local | 128.61–146.25 | 38.21–39.45 |
| 128 | BF16 | 985–1,024 | Local | 414.74–427.25 | 72.85–73.89 |

For wider masks, the gain shrank or disappeared. In an exploratory run
with 33 distinct FP16 lengths ending at 1,024, forcing causal backward
at dimension 128 increased combined time from 292.98 to 323.84 ms.
At dimension 64 the change was small (176.08 to 171.36 ms).
[Automatic selection](MPS_STATUS.md#native-packed-backward) keeps the
previous path for both cases.

```sh
PYTHONPATH=. python benchmarks/mps/bench_varlen.py --long
PYTHONPATH=. python benchmarks/mps/bench_varlen.py --long --auto-first
```

A separate **optimizer-step check** used a linear projection from 32
features, four query heads, one KV head, the same local window, a
squared-error loss and SGD. Both modes started with identical weights
and used the same 40 documents of 985 through 1,024 tokens. Loss fell at
each of ten steps and gradients stayed finite. Median step time after
three warmups fell from 68.87 to 15.49 ms for FP16 self-attention at
dimension 64 and from 124.04 to 35.68 ms for BF16 cross-attention at
dimension 128.

### FA4 packed Metal

On an M4 Max with PyTorch 2.16.0, a ten-step FA4 training check used
40 documents of 128 through 167 tokens, four query heads, one KV head
and causal attention. The model projected 32 input features and optimized
a squared-error loss on the output plus 0.01 times the mean LSE with
fully masked rows zeroed. Both runs used identical initial weights, data
and SGD settings. Gradients stayed finite and the loss fell every step.

| Optimizer step | PyTorch | Automatic Metal |
| --- | ---: | ---: |
| FP16 self-attention, head dimension 64 | 8.94 ms | 2.88 ms |
| BF16 cross-attention, head dimension 128 | 11.40 ms | 4.62 ms |

These are medians of the last seven steps. The benchmark below measures
**attention only** through `flash_attn.cute.flash_attn_varlen_func` with
eight query heads and two KV heads. Each of the 40 documents has a
different integer Q length. FP16 uses matching KV lengths and BF16
reverses them. The shorter batches are causal. Longer batches use
`window_size=(64, 8)`.

Inference requests LSE under `torch.no_grad()`. Training measures forward
and `torch.autograd.grad`, either without requesting LSE or with gradients
on both outputs. The PyTorch baseline disables both native packed passes.
[Automatic selection](MPS_STATUS.md#fa4-packed-metal) uses one Metal
attention launch for forward and two for backward.

Each cell spans the medians from two runs in milliseconds. The runs
began in opposite orders and alternated the order of paired calls, with
three warmups and seven synchronized measurements per mode. Timing
varied with machine load. The script prints interquartile ranges too.

| Type | Head dim | Q lengths | Workload | PyTorch | Automatic Metal |
| --- | ---: | --- | --- | ---: | ---: |
| FP16 | 64 | 128–167 | Inference with LSE | 4.57–4.71 | 1.01–1.04 |
| FP16 | 64 | 128–167 | Train on output | 9.32–17.07 | 2.89–2.96 |
| FP16 | 64 | 128–167 | Train on both | 30.88–37.12 | 2.85 |
| FP16 | 64 | 473–512 | Inference with LSE | 20.44–23.52 | 1.81–1.92 |
| FP16 | 64 | 473–512 | Train on output | 66.50–70.71 | 7.88–12.83 |
| FP16 | 64 | 473–512 | Train on both | 129.67–152.33 | 7.91–8.18 |
| BF16 | 128 | 128–167 | Inference with LSE | 6.99–8.21 | 1.56–1.68 |
| BF16 | 128 | 128–167 | Train on output | 18.28–18.93 | 7.30–7.66 |
| BF16 | 128 | 128–167 | Train on both | 42.09–44.66 | 6.85–8.02 |
| BF16 | 128 | 473–512 | Inference with LSE | 39.34–39.35 | 3.48–3.51 |
| BF16 | 128 | 473–512 | Train on output | 92.99–101.49 | 33.24–41.35 |
| BF16 | 128 | 473–512 | Train on both | 213.60–216.92 | 30.13–34.63 |

```sh
PYTHONPATH=. python benchmarks/mps/bench_varlen.py --fa4
PYTHONPATH=. python benchmarks/mps/bench_varlen.py --fa4 --auto-first
```
