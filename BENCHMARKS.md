# Detailed Benchmark & Experimental Log (`tuboshu-strata-sm75`)

**English** | [中文](BENCHMARKS.zh-CN.md) · [Back to README](README.md)

Every measurement in this document comes strictly from our own 4-phase experimental campaign (`2026-12-05` to `2026-12-08`) on the same 2× RTX 2080 Ti 22 GB machine, backed by saved `engine.log`, `summary.json`, `pl_trace.txt`, and `gpu_telemetry.csv` artifacts. No extrapolated or third-party claims are included.

---

## 1. Reference Platform & Model Configuration

| Component | Specification |
|---|---|
| **GPUs** | 2× NVIDIA GeForce RTX 2080 Ti 22 GB (Turing `sm_75`), NV2 NVLink P2P bridge |
| **PCIe Topology** | **Asymmetric**: `CUDA0` (`0000:2B:00.0`) on PCIe 3.0 x16 (`~13.1 GB/s`), `CUDA1` (`0000:04:00.0`) on PCIe 3.0 x4 (`~2.9 GB/s`) |
| **CPU** | AMD Ryzen 5 5600X (6C/12T, 32 MiB L3, **AVX2**, no AVX-512) |
| **System RAM** | 128 GiB DDR4 (`121 GiB` usable Linux) |
| **Software** | NVIDIA Driver `595.112.07`, CUDA `13.5` (`V13.5.37`), Linux x86_64 |
| **Model** | `Qwen3.8-Flash-Next-UD-Q4_K_XL` (Unsloth GGUF + native pack; 48 layers: 36 GDN + 12 QSA, 512 MoE experts/layer, top-10 active) |
| **Context & Features** | Native `262,144` (256K), `int8` KV with `--kv-resident 131072` (streamed past 128K), `--vision` (CPU mmproj), MTP drafter (`Q2_0 S2`, `--mtp-q4 head`), ESP control vector (`layers 4–44, scale 1.0`), `--layer-split 24`, `--pipeline-windows 2` |
| **Resident Expert Cache** | `~10,664 / 24,576` slots (`43.4%` VRAM coverage: `5,443–5,535` slots on `CUDA0` + `5,129` slots on `CUDA1`) |

---

## 2. Phases 1–3: Engine-Level SM75 + AVX2 + Dual-Link NVLink Relay (`2026-12-05` to `12-06`)

All `request-D` numbers below are engine self-reported `generated in ... (X tok/s)` on `request-D` (`45,835` prompt tokens, 38 messages, 32 tools, prefix-cache warm replays, `STRATA_SUFFIX_CACHE=0` during isolated A/B). `live64` is a 3-trial real 64K multi-turn coding agent benchmark with automated functional assertions.

### 2.1 `request-D` (`45.8K`) & `live64` (`64K`) Progression

| Phase / Arm | What Changed | `request-D` Warm Decode Median | `request-D` Range | `45.8K` Cold Prefill | `live64` (`64K` Agent) Median / Trials | `260K` (`259,951 tok`) Cold Prefill |
|---|---|---:|---|---:|---|---:|
| **Phase 0**: `1205` Unoptimized Base | `TAIL_SKIP=0`, stock SM75 path | `72.0 tok/s` (`n=4`) | `58.7 – 80.9` | — | `54.76 tok/s` (`49.8 / 54.8 / 54.9`, 2/3) | — |
| **Phase 0**: `1205` Config-Only Cap | Handover baseline (`TAIL_SKIP=7`, `33.43 ms/w`) | `91.5 tok/s` (`n=12`) | `75.8 – 105.6` | `1,182 tok/s` | `67.64 tok/s` (`66.6 / 92.3 / 67.6`, 3/3) | `2,108.2 tok/s` (`123.3 s`) |
| **Phase 1**: `base-clean` → `arm-C2` | First SM75 kernels (QSA/GDN/MMVQ/HC-GR) | `96.0 → 116.2 tok/s` | `93.7 – 120.2` | `1,245 tok/s` | — | — |
| **Phase 2**: `arm1b_gpu_clean` → `arm3_split24_full` | Full SM75 pack + `Q8_INPLACE` (+0 MiB) + `EXPERT_V2K` + `24/24` split | `115.6 → 116.5 tok/s` (`n=10`) | `94.7 – 130+` | `1,280.0 tok/s` | **`96.55 tok/s`** (`96.6 / 79.3 / 98.3`, 3/3) | `2,211.5 tok/s` (`117.5 s`) |
| **Phase 3 (TS0)**: `t0_ts0_base` → **`s23_arena_v3_ts0`** | Dual-link NVLink relay (`+18%` x4 stripe) + `KQ256` + `S1_POOL_PRIO` + `DHP_SKIP_WAITB` + `NO_ARENA_THP` (`TAIL_SKIP=0`) | `99.4 →` **`107.6 tok/s`** (`n=6`) | `87.4 – 115.4` | **`1,398.4 tok/s`** (`+18.3%`) | **`105.52 tok/s`** (`105.5 / 111.0 / 79.6`) | **`2,328.5 tok/s`** (`111.6 s`, `+10.5%`) |
| **Phase 3 (TS7)**: `ts7_base_s23` → **`ts7_d_nowaitb_hcq8`** | Same stack with `TAIL_SKIP=7` + `--mtp-max-t 3` | `119.3 →` **`122.8 tok/s`** (`n=6`) | `96.1 – 148.1` | **`1,396.6 tok/s`** | **`131.22 tok/s`** (`145.9 / 92.9 / 131.2`, 3/3) | — |
| **Phase 3 (TS7)**: **`ts7_e_mtp4_verify`** | Same stack with `--mtp-max-t 4` (verified peak on short `request-D`) | **`132.6 tok/s`** (`n=6`) | `115.0 – 147.3` | `1,383.1 tok/s` | `120.99 tok/s` (`91.0 / 121.0 /` **`162.7`**) | **`2,315.1 tok/s`** (`112.3 s`) |

> **Key Phase 3 Insight**: Moving from single-burst `request-D` (`132.6 tok/s` at `--mtp-max-t 4`) to a real 81-turn HTML coding session revealed that `--mtp-max-t 4` inflated rollback rates on long Thinking/HTML turns (`76.2%` of real decode time). That finding motivated Phase 4's deterministic workload-calibrated benchmark (`bench_dsh_v2`).

---

## 3. Phase 4: Workload-Calibrated Long-Context Agent Suite (`bench_dsh_v2`, `64K → 154K`, `2026-12-07` to `12-08`)

Calibrated directly from a real 81-turn HTML agent session (`10.8K → 144.1K`, `124,279` generated tokens, 93% decode / 7% prefill), running deterministically (`temperature=0, seed=42`, `STRATA_SUFFIX_CACHE=0` for isolated A/B):

- **`M1` (Long-Gen HTML + Thinking, 76% decode weight)**: `M1a` at `63.7K` (`1,382` output tok) + `M1b` at `135.0K` (`1,382` output tok, past `131,072` so KV streaming is active).
- **`M2` (High-T Suffix Code Edits, 24% decode weight)**: 6 consecutive `135K–136.5K` suffix-heavy JSON code edits (`320` output tok each), reproducing Thinking → Edit cache cold-shock and `138–266 tok` tool-result prefills.
- **`M3` (`136K–154K` Incremental Prefill Ladder)**: `p64` (`56` tok), `p1300` (`1,317` tok), `p2400` (`2,380` tok), `p12000` (`14,255` tok).
- **Composite Wall-Clock Metric**: `Sim-10K-s = 7600/M1_tps + 2400/M2_tps + (6*p64 + 1.0*p1300 + 0.5*p2400 + 0.3*p12000)` (lower is better).

### 3.1 TS7 Pipeline & Short-Read Ablation (2026-12-07, Idle Morning Baseline)

| Arm | Key Changes vs. `dsh_b0_ts7` | `Sim-10K-s` ↓ | Weighted Decode ↑ | `M1` (`64K+135K`) | `M1` `ms/w` (`a / b`) | `M2` (`135K` 6×) | `M2.2–M2.6` Prefill ↓ | `M3` Prefill Score ↓ |
|---|---|---:|---:|---:|---|---:|---:|---:|
| `dsh_b0_ts7` | Phase 3 TS7 (`mtp=4, lazy=0, sr=64`) | `132.47 s` | `83.03 t/s` | `77.51 t/s` | `26.97 / 24.52` | `107.18 t/s` | `7,133 ms` | `12.03 s` |
| `p0_1_mtp3` | `--mtp-max-t 3` | `127.86 s` | `86.50 t/s` | `80.62 t/s` | `24.34 / 23.54` | `112.47 t/s` | `7,032 ms` | `12.24 s` |
| `p0_2_lazy` | `+ STRATA_PIPELINE_LAZY_CHAIN=1` | **`124.34 s`** | **`89.14 t/s`** | `84.09 t/s` | `23.45 / 21.69` | `110.10 t/s` | `7,195 ms` | `12.16 s` |
| `p2_2_short_read` | `+ --short-read 256` (+ `PIN=0.15`) | `125.62 s` | `88.03 t/s` | `82.43 t/s` | `23.43 / 22.04` | `112.14 t/s` | `5,011 ms` (-29.7%) | `12.01 s` |
| `p2_3_sr384_nopin` | `+ --short-read 384` (`PIN=0`) | **`124.55 s`** | `88.78 t/s` | **`84.14 t/s`** | `23.69 / 21.55` | `107.54 t/s` | `4,359 ms` (-38.9%) | **`11.90 s`** |
| **`dsh_final_ts7`** | Same + full `M4` Gate (`Vision` + `260K`) | `126.02 s` | `87.71 t/s` | `82.62 t/s` | `23.91 / 21.80` | `108.99 t/s` (peak `143.6`) | **`4,191 ms` (-41.2%)** | `12.01 s` |

> **Analytical `--short-read` Crossover**: Measured `short_read` latency scales as `160 + 3.85·N ms` (`56 tok → 373 ms`, `138 tok → 710 ms`, `252 tok → 1,133 ms`), whereas batched prefill scales as `1,100 + 1.50·N ms` (`138 tok → 1,390 ms`, `622 tok → 2,005 ms`) due to borrowing/refilling ~7,000 VRAM expert slots. The exact crossover is **`N ≈ 400` tokens**, placing `--short-read 384` right at the optimum.

### 3.2 Second-Wave Env Tuning & GPU Undervolt (2026-12-08, Direct `engine.log` Unshifted Parse)

`c0`–`c4` ran back-to-back in the same hour (active desktop load ~3.6); `c5_uv_oc` ran with unlocked GPU core clocks and voltage-curve undervolt (idle desktop, load 0.36).

| Arm | Settings | `Sim-10K-s` ↓ | Weighted Decode ↑ | `M1` | `M2` (`ms/w`) | `M1` 135K Prefill ↓ | `p64` / `p1300` / `p2400` / `p12000` ↓ | `M3` Prefill ↓ |
|---|---|---:|---:|---:|---|---:|---|---:|
| `c0_base_now` | `NT=8, ADAPT_BETWEEN=0` (same-hour base) | `132.17 s` | `83.22 t/s` | `77.82 t/s` | `106.66` (`21.74`) | `75.52 s` | `391 / 3,315 / 4,810 / 13,120 ms` | `12.00 s` |
| `c1_share_nt32` | `STRATA_PREFILL_CPU_SHARE_NT=32` | `135.46 s` | `80.87 t/s` | `75.29 t/s` | `105.66` (`22.00`) | `75.17 s` | `414 / 3,177 / 4,516 / 12,960 ms` | `11.81 s` |
| `c2_adapt32_trace` | `ADAPT_BETWEEN=32` + `NT=64` | `125.61 s` | `87.72 t/s` | **`83.34 t/s`** | `105.23` (`22.69`) | `75.32 s` | `385 / 3,151 / 4,440 / 13,111 ms` | `11.61 s` |
| `c4_nt128_adapt32` | `ADAPT_BETWEEN=32` + `NT=128` | `127.32 s` | `86.55 t/s` | `81.82 t/s` | `105.93` (`21.68`) | `77.31 s` | `409 / 3,124 / 4,420 / 13,280 ms` | `11.77 s` |
| **`c5_uv_oc`** | **Same as `c4` + GPU undervolt/unlock** | **`125.26 s`** | **`87.85 t/s`** | **`82.74 t/s`** | **`109.24` (`21.43`)** | **`74.40 s`** | **`376 / 3,102 / 4,377 / 12,956 ms`** | **`11.43 s`** |

- **`STRATA_PREFILL_CPU_SHARE_NT`**: monotonic speedup (`8 → 32 → 64 → 128`) with `+0` VRAM slot cost (`5,443` vs `5,440` slots) — `p1300 +6.1%` (`424.6 t/s` in `c5`), `p2400 +8.8%` (`543.8 t/s` in `c5`).
- **`STRATA_ADAPT_BETWEEN_REQUESTS=32`**: runs only in true idle gaps (`8.0–11.6 ms` off critical path, 32 hot swaps), lifting same-hour `M1` average from `76.56 → 82.58 tok/s` (`+7.9%`).

### 3.3 TS0 (Lossless, `STRATA_ROUTE_TAIL_SKIP=0`) Ablation

| Arm | Settings | `Sim-10K-s` ↓ | Weighted Decode ↑ | `M1` (`64K+135K`) | `M2` (`135K` 6×) | `M2.2–M2.6` Prefill ↓ | `M3` Prefill ↓ | `M4` Gate |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `dsh_b0_ts0` | Phase 3 TS0 (`mtp=3, lazy=0, sr=64`) | `140.06 s` | `78.53 t/s` | `76.03 t/s` | `87.69 t/s` | `7,225 ms` | `12.72 s` | — |
| `dsh_final_ts0_sr384` | Same-binary control (`lazy=0, sr=384`) | `149.70 s` | `73.04 t/s` | `69.39 t/s` | `87.62 t/s` | `5,215 ms` | `12.78 s` | PASS ✅ |
| **`dsh_final_ts0`** | **`mtp=3, lazy=1, sr=384`** | **`141.09 s`** | **`77.76 t/s`** | **`74.01 t/s`** (`+6.7%` vs `lazy=0`) | **`92.62 t/s`** (`+5.6%`) | **`4,913 ms` (-32.0%)** | **`12.49 s`** | **PASS ✅** |

---

## 4. Correctness Gate (`M4`: Vision + 260K Needle + VRAM Headroom)

| Check | TS7 (`dsh_final_ts7`) | TS0 (`dsh_final_ts0`) | Notes |
|---|---|---|---|
| **Vision (`32×32` blue PNG)** | `"Blue"` (`1.84 s`) ✅ | `"Blue"` (`1.82 s`) ✅ | CPU `strata-vision` mmproj (`gpu: false`) |
| **260K Needle (`260,004 tok`)** | `"MARBLE-7149"` ✅ (`112.5 s`, **`2,310.8 tok/s`**) | `"MARBLE-7149"` ✅ (`112.1 s`, **`2,319.1 tok/s`**) | Full 260K context with KV streaming |
| **KV Streaming (>131K)** | `99.22%` VRAM hit (`M1b`) | `99.24%` VRAM hit (`M1b`) | `99.86%–99.92%` in 13.6h production log |
| **Real Errors / Non-Finite** | `0` ✅ | `0` ✅ | Also `0` in `c5_uv_oc` under undervolt |
| **Live Serving VRAM Free** | GPU 0 `690 MiB`, GPU 1 `569–570 MiB` | Healthy (`>512 MiB` both) | 256K + Vision loaded |

---

## 5. Production Endurance Telemetry & Microsecond Pipeline Anatomy

### 5.1 Real-World Production Run (Dec 7–8, TS7 Final Config)

Measured across **`4,009` consecutive real agent requests** (`48,997 s` = `13.6` active engine hours):

- **Active time split**: Decode `37,026 s` (`75.6%`) + Prefill `11,971 s` (`24.4%`).
- **Decode windows (`1,457,267` total)**:
  - Aggregate: `avg T = 3.13`, `2.56 tok/window`, **`25.47 ms/window`** (`GPU-reach wait 13.89 ms`, `per-layer host 8.18 ms [jobs 2.10 ms, CPU 10.10 ms]`, `stage 0.56 ms`).
  - **Speculative (on-path)**: `768,464` windows, **`19.6 ms/window`**, `2.74 tok/window` (~`140 tok/s`).
  - **Fresh (serial)**: `688,803` windows, **`31.9 ms/window`**, `2.37 tok/window`.
- **Suffix drafting**: `162,679` windows (`10.9%`), **`78%`** acceptance (`809,376 / 1,038,202`).
- **Microsecond pipeline trace (`pl_trace.txt`, `19,606` events)**:
  - `Stage 0` (`CUDA0`, layers 0–23): median `12.76 ms/window`.
  - `Stage 1` (`CUDA1`, layers 24–47 + LM Head): median `13.10 ms/window` + **`3.48 ms`** co-located MTP chain = **`16.58 ms`** total on `CUDA1`.
  - Confirmed **no CUDA stream priority inversion** (`CL1→CD` without `L1` overlap = `3.31 ms` vs with `L1` overlap = `3.48 ms`); the `3.48 ms` MTP chain on `CUDA1` is the exact physical source of the `chain late` Stage 0 bubble (`med 4.24 ms`, `5.7%` of decode wall clock).

### 5.2 GPU Undervolt & Clock Telemetry (`c5_uv_oc`, 1 Hz `nvidia-smi` Active Samples `≥ 80 W`)

| GPU | Core Clock (Med / Max) | Mem Clock (Med / Max) | Power (Med / Max) | Temp (Med / Max) | Throttle (`0x0` None / `0x4` SW Power Cap) |
|---|---:|---:|---:|---:|---|
| **GPU 0** (`CUDA1`, x4) | `1770 / 1785 MHz` | `6800 / 7000 MHz` | `170.3 / 264.1 W` | `60 / 67 °C` | `66%` None / `34%` Power Cap (big prefills) |
| **GPU 1** (`CUDA0`, x16) | `1785 / 1800 MHz` | `6800 / 6800 MHz` | `180.9 / 265.2 W` | `65 / 74 °C` | `66%` None / `34%` Power Cap (big prefills) |

> Under CUDA workloads, NVIDIA's P2 state drops GDDR6 from `7000 MHz` to `6800 MHz`. Because prefill is compute-bound while decode is ~85% VRAM-bandwidth-bound, unlocking core clocks delivered `+2–4%` on prefill (`M1 135K prefill 74.40 s`, `p12000 1,100.3 t/s`) and `+1–3%` on decode (`M2 21.43 ms/w`); further hardware decode gains require raising GDDR6 memory clock.

---

## 6. Tested & Rejected Experiments (Negative Results)

| Experiment | Measured Outcome | Root Cause |
|---|---|---|
| `--mtp-q4 all` (quantizing MTP dense projections to Q4_0) | `Sim-10K-s`: `125.61 → 137.89 s` (`M1 83.3 → 75.5`, `M2 105.2 → 95.6`) | Only shaved `0.13 ms` off `CL1→CD` (`3.48 → 3.35 ms`) while degrading draft acceptance |
| `STRATA_S1_POOL_SLICE=2` (slicing Stage 0 CPU pool for Stage 1) | `124.34 → 128.14 s` | Halved `M2 jobs` wait (`1.41 → 0.78 ms`), but extra pool wakeups slowed Stage 0 (`gw +1.5 ms`) |
| `STRATA_CACHE_PIN_FRAC=0.15` | 3-run avg `M1a hit%` fell `90.3% → 89.4%` | Pinning 1,600 generic profile experts stole dynamic adaptation slots from domain-specific experts |
| `STRATA_PREFILL_RELAY_STAGED=1` (x4 striping on `<3072` staged ring) | `p1300 +141 ms`, `p2400 +138 ms` slower | Shallow `STAGE_GRP` ring stalled compute waiting on slow `2.9 GB/s` x4 blobs |
| `STRATA_PREFILL_STREAM_MIN=1024` | `p1300 +1,950 ms`, `p2400 +833 ms` slower | Streamed all `8,742` uncached experts (`27.4 GB`) when only `2,797–4,215` were routed |
| `--layer-split 25` / `26` | `124.34 → 127.72 s` (`split 25`) | Raised `gw` by `+1.5 ms` and dropped `M2` (`110.1 → 102.5 t/s`); `24/24` is optimal |
| `--spec-min-p 0.60 + HIT_MIN=0.20` / `SPEC_LOW_P=0.55` | `127.69 s` / `124.81 s` (vs `124.34 s`) | Clipped high-acceptance `M1b` and suffix `M2` windows |
| `STRATA_MTP_STAGE0=1` | Regressed decode (`ts7_b_mtp0 108.1` vs `119.3 t/s`) | Stole `816 MiB` (~380 expert cache slots) from `CUDA0` |
| `STRATA_QFUSE_HC=1`, `STRATA_CVEC_FUSE=1`, `STRATA_POOL_LPT=1` | Neutral or regressed on SM75/5600X | Rejected in Phase 1–3 micro & end-to-end ablations |
