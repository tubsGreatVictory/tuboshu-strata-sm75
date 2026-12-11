# tuboshu-strata-sm75

A **Turing (sm_75) specialization fork of [Strata](https://github.com/Niko1221/Strata)** for
**2× RTX 2080 Ti 22 GB on an *asymmetric* PCIe topology** (one card on a narrow x4 link, one on x16)
plus **NVLink P2P** — the "tuboshu" fork.

It keeps Strata's engine and serving shape, and adds a validated set of opt-in SM75/AVX2 fast paths,
an expert-cache warmup policy tuned for real agent traffic (short tool-call turns), and two shipped
operating points:

| Mode | What it is | Best for |
|---|---|---|
| **TS0 (lossless)** | `STRATA_ROUTE_TAIL_SKIP=0` — every routed expert computed | maximum fidelity; still fast |
| **TS7 (fast)** | `STRATA_ROUTE_TAIL_SKIP=7` — low-rank cold experts of a window are skipped | maximum decode speed |

Both run `int8` KV, MTP speculative decoding, 256K context and vision on the same 2×2080 Ti box.

## Measured on the reference box

Reference machine: 2× RTX 2080 Ti 22 GB (NV2 NVLink, x4 + x16 PCIe), AMD Ryzen 5 5600X (AVX2, no AVX-512),
121 GiB RAM, driver 595.112.07, CUDA 13.0, `Qwen3.8-Flash-Next-UD-Q4_K_XL`, 256K context, int8 KV.

Protocol: a real agent request (`request-D`: 38 messages, 32 tools, 45,835-token prompt), warm replay
(prefix cache hit), 12 runs, engine self-reported `generated in … (X tok/s)` and client timing.

| Build | Decode median | Range |
|---|---:|---|
| Stock Strata `0.1.70` (upstream local build, same box/model) | **85.9 tok/s** | 62.5 – 184.4 |
| **This fork, TS0 (lossless)** | **124.5 tok/s** | 77.2 – 192.5 |
| **This fork, TS7 (fast)** | **150.9 tok/s** | 102.9 – 265.5 |

That is **+45 % (TS0)** and **+76 % (TS7)** over the stock baseline on the same machine and model.
Long-context behaviour: ~128K-token prompts prefill at ≈1.9–2.1 K tok/s (256K cold prefill measured
at 1,908 tok/s) and decode in the 70–90 tok/s band depending on content and acceptance rate.

> Numbers are from one machine and one model. Reproduce with your own traffic before trusting them.

## What is in the fork (highlights)

- **Asymmetric-PCIe expert transport**: expert blobs are moved over the *fast* card's link and relayed
  to the narrow-link card over NVLink (P2P push + VRAM flags), instead of each card paying its own
  x4/x16 asymmetry; prefills relay pinned expert weights too.
- **NVLink P2P collective path** (`STRATA_TP_AR_P2P`, `STRATA_TP_AR_VRAM_FLAG`) for the split stages.
- **SM75 kernel fast paths** (all opt-in, defaults untouched): INT8 tensor-core QSA split attention,
  fused GDN scan, GR Q8 up-columns, expert tails, dense tuned/rows variants, HC/GR fusions, PLE
  compact/copy-stream, MTP head in Q8.
- **Agent-tuned expert cache**: `--adapt-every/--adapt-swaps`, `STRATA_ROUTE_TAIL_SKIP` (0…7),
  MTP window cap (`--mtp-max-t`), lookup/suffix draft tuning, pipeline windows for the layer split.
- **Vision** in-engine (`--vision`), 256K context, int8 KV with `--kv-resident` streaming.

## Layout

```
engine/        the Strata engine sources (CUDA/CPU), sm_75 build
terminal/      serve/server.py (OpenAI/Anthropic-compatible API + monitor page) and control code
cmake/ tools/  build support
configs/       the two shipped operating points (ts0 / ts7), sanitized paths
launchers/     bash launchers (systemd --user units, monitor, stop)
desktop/       .desktop entries for the two modes
docs/          engine optimisation handover, TP2 design notes, multi-GPU notes
```

## Build (Linux, CUDA)

```bash
cmake -B build75 -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_ARCHITECTURES=75 -DSTRATA_ENABLE_CUDA=ON \
      -DSTRATA_NATIVE_EXPERTS=ON
cmake --build build75 -j "$(nproc)"
```

Requirements: CUDA 12.8+ (13.0 tested), a C++17 toolchain, and the model files below.

## Run

1. Edit `configs/1206-ts0-8081.json` (or `ts7`): `exe`, `--pack`, `--native`, `--mtp`, `--ple-gguf`,
   `--expert-profile`, tokenizer path. Paths in the shipped configs use `/home/agent/...`
   placeholders after sanitisation.
2. Copy `launchers/strata-1206-ts0` to `~/.local/bin/`, adjust `HOME`-relative paths if needed.
3. `strata-1206-ts0` → serves on `0.0.0.0:8081` (LAN), monitor at `/api-monitor`,
   OpenAI API at `/v1`. `strata-1206-ts0 stop` stops it.

Model layout expected by the configs:

```
<models>/packs/unsloth-ud-q4_k_xl/                      # tokenizer + expert pack
<models>/models/.../Qwen3.8-Flash-Next-UD-Q4_K_XL-0000{1..4}-of-00004.gguf
<models>/models/UD-Q4-K-XL-Q8-ENGRAM/…-00004-of-00004.gguf   # PLE shard
<models>/mtp/rt/                                         # MTP drafter
```

## Privacy

This package was sanitised before publishing: usernames, hostnames, LAN IPs and home-directory
paths were replaced with `/home/agent`, `strata-host`, `127.0.0.1`. No model weights, API keys,
server logs or user content are included. Test fixtures that contain literal strings such as
`sk-secret` come from the upstream test-suite and are not credentials.

## License

MIT, inherited from upstream Strata — see `LICENSE`.
Upstream engine: [Niko1221/Strata](https://github.com/Niko1221/Strata).
