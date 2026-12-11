# tuboshu-strata-sm75

**English** | [中文](README.zh-CN.md) · [Detailed Benchmarks (EN)](BENCHMARKS.md) | [详细实测成绩 (中文)](BENCHMARKS.zh-CN.md)

A **Turing (`sm_75`) specialization fork of [Strata](https://github.com/Niko1221/Strata)** engineered for **2× RTX 2080 Ti 22 GB on an asymmetric PCIe topology** (one card on PCIe 3.0 x16, one card on PCIe 3.0 x4) bridged by **NVLink (NV2) P2P** — codename **"tuboshu"**.

It preserves Strata's upstream defaults and OpenAI/Anthropic-compatible serving layer, while adding an **opt-in** stack of SM75 CUDA kernels, AVX2 CPU-assist fast paths, dual-link NVLink expert/prefill relay, and real-agent speculative pipeline & cache tuning verified across four structured experimental phases and `13.6` hours (`4,009` requests) of live production traffic.

Two validated operating points are shipped:

| Mode | Policy | Best For |
|---|---|---|
| **TS0 (Lossless)** | `STRATA_ROUTE_TAIL_SKIP=0` | 100% of routed experts computed; zero quality approximation |
| **TS7 (Fast)** | `STRATA_ROUTE_TAIL_SKIP=7` | Skips uncached low-rank tail experts during decode for maximum speed |

Both modes run **`int8` KV cache**, **256K native context** (`--kv-resident 131072` with KV streaming past 128K), **MTP speculative decoding**, **multimodal vision (`--vision`)**, and **ESP control vector** (`layers 4–44, scale 1.0`) on the same 2× RTX 2080 Ti 22 GB box.

---

## Headline Measured Results

**Reference Box**: 2× RTX 2080 Ti 22 GB (Turing `sm_75`, NV2 NVLink; `CUDA0` PCIe 3.0 x16 `~13.1 GB/s`, `CUDA1` PCIe 3.0 x4 `~2.9 GB/s`), AMD Ryzen 5 5600X (6C/12T, 32 MiB L3, AVX2, no AVX-512), 128 GiB DDR4 (`121 GiB` usable), NVIDIA Driver `595.112.07`, CUDA `13.5` (12.8+ supported), Model `Qwen3.8-Flash-Next-UD-Q4_K_XL` (48 layers: 36 GDN + 12 QSA, 512 MoE experts/layer, top-10 active).

### 1. End-to-End Speedup Across Our 4-Phase Campaign (Same Machine & Model)

| Benchmark & Workload | Starting Baseline (`1205` / Pre-Opt) | **TS0 (Lossless)** | **TS7 (Fast)** | Gain |
|---|---|---|---|---|
| **`request-D`** (`45.8K` warm replay, engine median, `SUFFIX_CACHE=0`) | `72.0 tok/s` (`91.5` config-only) | **`107.6 tok/s`** (`87.4–115.4`) | **`132.6 tok/s`** (`115.0–147.3`) | **`+49%` TS0 / `+84%` TS7** vs `72.0` |
| **`request-D` 45.8K Cold Prefill** | `1,182 tok/s` | **`1,398.4 tok/s`** | **`1,396.6 tok/s`** | **`+18.3%`** |
| **`live64`** (Real 64K Multi-Turn Coding Agent, 3-trial median) | `54.76 tok/s` (`67.64` config-only) | **`105.52 tok/s`** (`79.6–111.0`) | **`131.22 tok/s`** (peak **`162.69`**) | **`1.93×` TS0 / `2.40×` TS7** |
| **260K Cold Prefill + Needle** (`259,951–260,004 tok`, `MARBLE-7149`) | `2,108.2 tok/s` (`123.3 s`) | **`2,319.1–2,328.5 tok/s`** (`111.6–112.1 s`) ✅ | **`2,310.8–2,315.1 tok/s`** (`112.3–112.5 s`) ✅ | **`+10.5%`** (`-11.7 s`) |
| **Vision Gate** (`32×32` PNG → `"Blue"`) | `4.22 s` | **`1.82 s`** ✅ | **`1.84 s`** ✅ | PASS (both modes) |

### 2. Real-Agent Long-Context Suite (`bench_dsh_v2`, `64K → 154K`, `temperature=0, seed=42`)

Designed directly from an 81-turn real HTML/coding agent session (`M1` = `63.7K` + `135.0K` long HTML+Thinking with KV streaming active, `M2` = 6 consecutive `135K` suffix-heavy code edits, `M3` = `56 / 1,317 / 2,380 / 14,255` incremental prefill ladder, `Sim-10K-s` = weighted wall-clock seconds for a 10K-output multi-turn session):

| Configuration | `Sim-10K-s` ↓ | Weighted Decode ↑ | `M1` (`64K+135K`) | `M2` (`135K` 6× Edits) | Short-Edit Prefill (`M2.2–M2.6`) ↓ | `M3` `1.3K / 2.4K / 14.3K` Prefill ↓ |
|---|---:|---:|---:|---:|---:|---|
| TS7 Pre-DSH Tuning (`mtp=4, lazy=0, sr=64`) | `132.47 s` | `83.03 tok/s` | `77.51 tok/s` | `107.18 tok/s` | `7,133 ms` | `3,351 / 4,805 / 13,077 ms` |
| **TS7 Final (`mtp=3, lazy=1, sr=384, adapt32, nt128`)** | **`125.26 s`** | **`87.85 tok/s`** | **`82.74 tok/s`** | **`109.24 tok/s`** (peak `143.6`) | **`3,924–4,191 ms` (-41.2%)** | **`3,102 / 4,377 / 12,956 ms`** (`425 / 544 / 1,100 t/s`) |
| **TS0 Final (`mtp=3, lazy=1, sr=384`, Lossless)** | **`141.09 s`** | **`77.76 tok/s`** | **`74.01 tok/s`** (`+6.7%` vs `lazy=0`) | **`92.62 tok/s`** (`+5.6%`) | **`4,913 ms` (-32.0%)** | **`3,356 / 4,794 / 13,211 ms`** |

### 3. Production Endurance Telemetry (`4,009` Consecutive Real Requests / `13.6` Engine Hours)

- **`1,457,267` decode windows** (`37,026 s` decode + `11,971 s` prefill): aggregate **`25.47 ms/window`** (`avg T = 3.13`, `2.56 tok/window`); on-path speculative windows **`19.6 ms/window`** (`2.74 tok/window`, ~`140 tok/s`).
- Suffix draft acceptance **`78%`** (`809,376 / 1,038,202`); KV streaming VRAM block hit rate **`99.86%–99.92%`** at 130K+ context.
- Serving VRAM headroom (256K + Vision): GPU 0 **`690 MiB`** free, GPU 1 **`569–570 MiB`** free; **0 errors / 0 non-finite** across all gates and undervolt stress tests.

> Full phase-by-phase ablations, microsecond pipeline trace anatomy, GPU undervolt telemetry, and rejected negative experiments are documented in [BENCHMARKS.md](BENCHMARKS.md).

---

## Four Optimization Pillars (All Opt-In)

1. **SM75 GPU Kernels & Zero-VRAM In-Place Dense/Head Packing**
   - `STRATA_Q8_INPLACE=1` + `STRATA_Q8_FAST=1`: packs 180 dense `Q8_0` matrices (`2.76 GiB` across 2 GPUs) in-place with `+0 MiB` VRAM overhead (`540–550 GB/s` LM Head GEMV).
   - `STRATA_SELECT_SM75_TC=1`, `STRATA_GDN_TC=1`, `STRATA_QSA_SPLIT_ATTN=1`, `STRATA_MMVQ_IL_WIDE_SM75=1`, `STRATA_PA_V2T=1`, `STRATA_EXPERT_V2K=1`, `STRATA_LFUSE=1`, `STRATA_QFUSE=1`, `STRATA_FUSE_HEAD_GR=1`, `STRATA_GR_Q8_UP_COLS=16`, `STRATA_MTP_HC_Q8=1`, `STRATA_PLE_COMPACT=1`.
2. **Asymmetric-PCIe NVLink Relay & Full-Range Prefill Acceleration**
   - `STRATA_LOCAL_PREFILL_RELAY=1` (`6 × 4 MiB` slots) + `STRATA_PREFILL_RELAY_DIRECT_PCT=18`: relays pinned experts over fast x16 (`CUDA0`) → NVLink → `CUDA1` while striping 18% directly over `CUDA1`'s x4 link (`45.8K` prefill `+18.3%`, `260K` prefill `+10.5%`); `STRATA_ADAPT_RELAY=1` + `STRATA_P2P_HANDOFF=1` extend NVLink relay to adaptive swaps and stage handoffs.
   - `--short-read 384`: hits the exact `~400 tok` analytical crossover between pipelined verify windows and batched prefill — cutting `138–315 tok` tool-result prefills by **`32%–41%`** while avoiding 7,000-slot VRAM loan/refill churn.
   - `STRATA_PREFILL_CPU_SHARE_NT=128`: expands CPU-assisted expert sharing on `400–3,072 tok` staged prefills (`1.3K +6.1%`, `2.4K +8.8%`, `+0` VRAM slots).
3. **AVX2 CPU-Assist & Agent-Tuned Expert Cache Scheduling**
   - `STRATA_KQ256=1`, `STRATA_S1_POOL_PRIO=1`, `STRATA_DHP_SKIP_WAITB=1`, `STRATA_POOL_FUSE_HQ=1`, `STRATA_DEP_PAR_ACTQ=1`, `STRATA_VERIFY_QDEDUP=1`, `STRATA_NO_ARENA_THP=1`.
   - `STRATA_ADAPT_BETWEEN_REQUESTS=32` + `STRATA_PREFILL_PREWARM=1` (`96` swaps) + `STRATA_ADAPT_COLD_BURST=1`: warms 32 hot experts in true idle inter-request gaps (`~8.5 ms` off critical path, `+7.9%` same-hour `M1`).
4. **Dual-GPU Speculative Pipeline (`--layer-split 24 --pipeline-windows 2`)**
   - `--mtp-max-t 3` + `STRATA_PIPELINE_LAZY_CHAIN=1`: lazily extends the CUDA1 MTP chain only as needed (`ch 6.4 → 3.4`), cutting rollback rate by `10–13%` and window latency by `~3 ms/window` (and `-8.61 s` on TS0 vs `LAZY=0`).
   - `STRATA_PIPELINE_PARTIAL_PREFIX=1`, `STRATA_PIPELINE_REUSE_STAGE0_STATE=1`, `STRATA_PIPELINE_LOOKUP_RUN=1`, `STRATA_SUFFIX_CACHE=1`.

---

## Repository Layout

```text
engine/              Strata C++/CUDA/CPU engine sources (sm_75 opt-in fast paths)
terminal/            serve/server.py (OpenAI/Anthropic-compatible API + /api-monitor) & CLI
tools/               Build checks, capability/spill/link guards, benchmark helpers
configs/             Shipped TS0 & TS7 launcher configs (paths sanitized to /home/agent)
launchers/           Bash systemd --user launchers (start, stop, status, monitor)
desktop/             Linux .desktop entries for TS0 (Lossless) and TS7 (Fast)
docs/                Dec 6 engine optimization handover, multi-GPU notes, experimental TP2 doc
README.md            English overview (this file)
README.zh-CN.md      Chinese overview
BENCHMARKS.md        Full English benchmark & telemetry report
BENCHMARKS.zh-CN.md  Full Chinese benchmark & telemetry report
```

---

## Build (Linux, CUDA)

Requirements: CUDA 12.8+ (tested on CUDA 13.5 / driver 595.112.07), CMake 3.24+, Ninja, C++17 compiler.

```bash
cmake -S engine -B build75 -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_ARCHITECTURES=75 \
      -DSTRATA_ENABLE_CUDA=ON \
      -DSTRATA_NATIVE_EXPERTS=ON
cmake --build build75 -j "$(nproc)"
```

The built engine binary will be at `build75/strata`.

---

## Quick Start

1. Edit `configs/1206-ts7-8081.json` (Fast) or `configs/1206-ts0-8081.json` (Lossless) to replace `/home/agent/...` placeholders with your local paths (`exe`, `--pack`, `--native`, `--mtp`, `--ple-gguf`, `--expert-profile`, `tokenizer`, `vision.*`).
   - Ensure `"gpu": [1, 0]` with `"gpu_order": "as_given"` maps your **fast PCIe x16 card to `CUDA0`** and your **narrow PCIe x4 card to `CUDA1`**.
2. Install the launchers:
   ```bash
   install -m 755 launchers/strata-1206-ts7 ~/.local/bin/
   install -m 755 launchers/strata-1206-ts0 ~/.local/bin/
   ```
3. Start serving (OpenAI API at `:8081/v1`, monitor at `:8081/api-monitor`):
   ```bash
   strata-1206-ts7            # start Fast TS7 mode and open monitor
   strata-1206-ts7 --no-open  # start headless
   strata-1206-ts7 stop       # stop service
   ```

Expected model layout:

```text
<models>/packs/unsloth-ud-q4_k_xl/                                         # expert pack + tokenizer
<models>/models/.../Qwen3.8-Flash-Next-UD-Q4_K_XL-0000{1..4}-of-00004.gguf # native GGUF shards
<models>/models/UD-Q4-K-XL-Q8-ENGRAM/...-00004-of-00004.gguf               # PLE shard
<models>/mtp/rt/                                                           # MTP drafter runtime
```

---

## Privacy & Sanitization

This release archive has been sanitized prior to distribution: personal usernames, hostnames, LAN IPs, and home paths were replaced with `/home/agent`, `strata-host`, and `127.0.0.1` / `0.0.0.0`. No model weights, API keys, service logs, or user prompts are included. Literal placeholder strings such as `sk-secret` in `terminal/tests/` originate from upstream Strata's unit tests.

## License

MIT — inherited from upstream Strata (see [LICENSE](LICENSE)).  
Upstream project: [Niko1221/Strata](https://github.com/Niko1221/Strata).
