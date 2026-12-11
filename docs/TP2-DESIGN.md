# True TP2+EP2 on the 150 engine: design and measured upside

Status: design note, 2026-12-04. Port step 0 done: `tp_comm` (allreduce primitive) compiled into
`strata_kernels` (`src/kernels/cuda/tp_comm.cu`, `include/strata/core/tp_comm.hpp`, copied from the
ampère tree). Nothing is wired yet.

## What the ampère tree calls "TP2" (and why it only gives +5-25%)

The ampère engine (`0.1.60.1`, STRATA_TP2=1) loads the **full dense weights on both cards**
(`tp1->wt.load(o.pack, ...)` skips only experts), partitions the *profiled experts* between the two
cards (Thue-Morse 4-way, `generate.cpp:7684-7695`), splits only the **output head** (`tp2_head_split`),
and allreduces each layer's output (`verify.cpp:2071/2514/2976`, `tp_->allreduce_add(bo_+tb*N, ...)`).

So per card it does: **all 48 layers of dense** + half the experts. The layer split per card does:
**24 layers of dense** + those layers' experts. TP2 duplicates the dense work, which is why its
measured advantage over its own single-card mode is only +5-25%:

| setup (same request, warm) | decode |
|---|---:|
| ampère TP2=0 (single card, fast card) | ~44-45 |
| ampère TP2=1 | ~47-58 |
| our 0.1.66 single card (fast card) | 56.2 |
| our 0.1.66 layer split 25/26 | 91.4 / 92.2 |

## What true TP2+EP2 would be

Split the dense work *by tensor* so neither card duplicates it:

* **QSA attention (12 of 48 layers)**: 24 query heads and 2 KV heads split 12/1 per card; each card
  computes its heads' attention and its share of the output projection; one allreduce of the
  attention output per layer. GQA means the KV heads are the constraint: 2 KV heads split as 1+1, or
  replicate the 2 KV heads (128 KB/layer of KV work) and split only the query heads.
* **GDN (36 of 48 layers)**: split the recurrence's heads/rows the same way, allreduce the output.
* **Shared expert + FFN rows**: split by output rows; allreduce the partial sums.
* **Routed experts (EP)**: split by expert; each card computes its experts' rows for every token of
  every layer, so the rows cross once per layer (≈10 experts × T rows × 2560 floats ≈ 40 KB), or the
  routes are all-to-all'd. The ampère's expert partition (Thue-Morse over the profile) is reusable.
* Allreduce volume per layer: 2 × [T, 2560] floats ≈ 40 KB → 48 layers ≈ 2 MB per window; at
  NVLink 46 GB/s ≈ 43 µs, i.e. free. (`tp_comm` is already compiled in and the P2P probe measured
  22.7 µs per exchange on this box.)

## Measured upside

Window decomposition of the current layer split (engine profile, ms/window):

| item | stage 0 (24 layers, fast card) | stage 1 (24 layers, slow card) |
|---|---:|---:|
| dense/attention/fusion (gemv, out-proj, z, hc0/hc1, router, shared, QSA) | ~15 | ~12 |
| VRAM-hit experts | ~6 | ~5 |
| head | — | ~2.4 |
| waits (host pool / flags) | ~9 | ~4 |
| **total** | **~38** | **~26** |

The two stages run **serially per window** (~64 ms, ~39 ms effective with the speculative pipeline).
True TP2 makes both cards work on every layer: per card ≈ (dense_all/2 ≈ 13.5) + (experts_all/2 ≈ 5.5)
+ shared waits ≈ **24-26 ms**, i.e. a window ~1.5-1.6× shorter → **decode ~140-160 tok/s** (from the
current 92), before the pipeline's rollback overhead.

## Port plan (files)

1. `tp_comm` — done (compiled; `allreduce_add`, `allreduce_add_large`, `tp_allreduce_bf16_reg_kernel`).
2. **Weight loading**: per card, load row slices of q/k/v/o and FFN for TP ranks 0/1 (extend the
   stage loader; KV heads 2 → 1 each, query heads 24 → 12 each).
3. **Verify kernels**: pass per-card head counts / row ranges into the QSA, GDN, shared-expert and
   out-projection calls; add the two allreduces per layer behind `--tp 2`.
4. **Experts**: reuse the ampère's Thue-Morse profile partition + per-card expert tiers (the 150
   engine already has a per-card expert cache and a P2P path in `peer_experts`).
5. **Serve plumbing**: TP2 replaces the layer split (`--layer-split` and `--tp 2` are exclusive); the
   KV cache splits by KV head (1 per card); conversation checkpoints save both cards' KV.
6. Validation: bitwise greedy equality against the single-card run (the ampère's AR kernels claim
   bit-exactness), then the request-D warm replay A/B.

Effort: the AR primitive and the design are done; the kernel/weight-split work is the bulk
(estimated several days of focused work), with correctness verified by greedy-hash equality.
