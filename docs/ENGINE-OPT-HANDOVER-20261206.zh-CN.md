# 引擎级 decode 优化移交说明（质量中立）

日期：2026-12-06。对象：接手做「1205 26/22 生产服务 decode 提速」的后续 agent。
当前成绩：配置层已到顶（request-D 中位 **72.0 → 91.5–93.8 tok/s**，即 **+27–30%**，峰值 106.4＝+48%；live64 真实 64K Agent 基准 54.76 → 67.64＝+23.5%，最好一轮 +68%）。
**目标 +50% 稳定达成需要改引擎代码**，本文把环境、口径、已排除项、代码位置和验收方法全部交接。

---

## 1. 生产状态（不要破坏）
| 项 | 值 |
|---|---|
| 服务 | `strata-1205`（`~/.local/bin/strata-1205`）→ systemd `strata-1205-8081.service` |
| 配置 | `~/.config/strata/launchers/1205-8081.json`（备份 `.before-night-opt-20261206`） |
| 引擎二进制 | `~/.local/state/strata-1205/strata-7602e0800527`（md5 `a12e0274e1c8801a1a356e34f97e42e7`；与 `~/.local/state/strata-agent-q4/strata-7602e0800527` 完全相同） |
| 源码树 | `/home/agent/apps/strata-sm75-decode-150`（含 codex 与本次的未提交改动） |
| 源码构建 | `build-sm75-w16/strata`（比 pinned 二进制新：支持 `--draft dflash2` 等；**生产仍用 pinned 二进制**） |
| 端口 | 0.0.0.0:8081；LAN `http://127.0.0.1:8081/v1`；监控 `/api-monitor` |
| 上下文 | native 262144（256K）；KV int8，`--kv-resident 131072` |
| 关键参数 | 层拆分 26/22、MTP `--spec 6 --mtp-max-t 3`、`--lookup-max-t 16 --lookup-sizes 12,16 --suffix-draft 4`、`--mtp-q4 head --mtp-hnorm stream`、`--pipeline-windows 2`、`--prefill auto:32768 --prefill-pipe 1`、`--vision`、control vector（`experimental-speed-projection`，layers 4–44，scale 1.0） |
| 关键 env | `STRATA_ROUTE_TAIL_SKIP=7`、`STRATA_PIPELINE_PARTIAL_PREFIX=1`、`STRATA_PIPELINE_HIT_MIN=0.15`、`STRATA_PIPELINE_REUSE_GATED_DRAFT=1`、`STRATA_PIPELINE_REUSE_STAGE0_STATE=1`、`STRATA_ADAPT_BETWEEN_REQUESTS=0`、`STRATA_DECODE_TIMING=1`、`STRATA_DRAFT_LOG=1`、`STRATA_PROFILE_RANK_HEAT=1`、`STRATA_KV_PREFETCH=1`、`STRATA_SM75_PERF=1`、`STRATA_GRAPH_PRIO=1` |
| 质量护栏 | **不得**改：`--kv` 精度、采样参数、control vector、`STRATA_ROUTE_TAIL_SKIP` >7；改动必须在下面 §7 验收下"语义不变" |

驱动：内核模块 580.196.07 与系统用户态已匹配；若再出现 "forward compatibility / driver mismatch"，内核还是 580.178 时可用 `~/.local/state/strata-agent-q4/driver-compat`（`LD_LIBRARY_PATH`），内核 580.196 时**不要**用那套旧库。

---

## 2. 基线数据（对比用）
所有数字为引擎自报 `generated in ... (X tok/s)`，request-D（45,835 prompt）暖回放（第 2 次起）。

| 配置 | n | decode 中位 | 范围 |
|---|---:|---:|---|
| 基准（tail skip 0，无 partial-prefix，mtp-max-t 4，lookup 8,12,16，无 hnorm） | 4 | **72.0** | 58.7–80.9 |
| 当前生产（最终配置） | 12 | **91.5** | 75.8–105.6 |
| 当前生产（另一批 8 次） | 8 | 93.8 | 79.2–106.4 |
| live64（真实 64K Agent）基准 | 3 | **54.76** | 49.77 / 54.76 / 54.91（质量 2/3） |
| live64 当前生产 | 3 | **67.64** | 66.55 / 92.29 / 67.64（质量 **3/3**） |
| 128K 冷 prefill | — | ~2,090 tok/s | 259,951 token / 124 s |

+50% 目标 ⇒ request-D 中位 **≥108**，或 live64 中位 **≥82**。

---

## 3. 测试方法（必须按这个口径）
1. **停生产**：`systemctl --user stop strata-1205-8081`，等 5 s（显存互斥，否则新引擎 OOM）。
2. **起实验服务**：用 `serve.server` + 配置副本（host 127.0.0.1、端口 18087、`model_name` 改成请求里的模型名）。参考 `/tmp/bench-1205*.sh`。
3. **回放**：
   `python3 /home/agent/strata-research/agent-100tok-20261203/replay.py <tag> <request.json> --port 18087 --engine-log <engine.log>`
   - 请求 model 必须等于服务的 served name，否则 404；对 1205 生产是 `qwen3.8-flash-next-unsloth-ud-q4_k_xl`（`/tmp/ampere-D-1205.json` 是改好名的副本）。
4. **取数**：`grep 'generated in' <engine.log>` 自报 tok/s；暖回放 ttft < 1 s 的记录才算；冷 prefill 那条忽略。
5. **质量**：`live64.py`（`/home/agent/strata-research/tp2-agent-110-20261205.fz8THnyO/live64.py`，64K 真实工具任务 + checks，`--trials 3`）；`~/.local/state/strata-1205/verify-1205.py image|context`。
6. **恢复生产**：`strata-1205`（会等就绪并打印监控地址）。

---

## 4. 时间去哪了（这是优化的靶子）
引擎日志原文（当前配置）：
```
strata decode timing: 627 windows, avg T 2.70, 2.14 tokens/window, 33.43 ms/window =
  verify 33.43 (GPU-reach wait 15.93 + per-layer host 11.33 [plan 0.34 actq 0.10 jobs 0.08 CPU 15.22]
  + stage 0.65) + commit/emit 0.00 + draft 0.00;
  per layer-window: CPU experts 2.26 (2.89 entries), VRAM hits 26.60, PCIe 0.23; adapt wait 0.00 join 0.00, 4.0 swaps/window
```
- 每窗 33–40 ms，只有 2.1–3.5 token ⇒ 单 token 10–19 ms。
- **GPU-reach wait ≈ 48%**，**per-layer host ≈ 34%**，两者相加 ≈ 78%。
- 代码入口：
  - 统计打印：`src/program/generate.cpp` 约 23460 行（`GPU-reach wait` / `per-layer host` 格式化）与 16821 行（DecSnap 采样）。
  - 累加点：`src/core/verify.cpp` 约 4137、5523、5745 行（`ms_wait += (b-a)`、`ms_pool += ms_since(b)`）。
  - 层循环与门铃/flag：`src/core/verify.cpp` 层循环（`*flag = want`、`raise_flag_b_ordered`、`release_gpu_waits`），`src/core/host_graph_launch.hpp`（`STRATA_VERIFY_HGL`，CUDA 有效）。
  - `STRATA_VERIFY_ASYNC_LAUNCH=1`：helper 线程发射窗图、主线程服务门铃（gfx1151 默认开；CUDA 上是 opt-in）——已试，无显著增益（§6），但它是"host/GPU 重叠"的现成机制，值得在其上做深。

---

## 5. 已排除的配置项（不要重复浪费时间）
裁剪档 0/6/7、MTP 窗口 2/3/4/5/6、`--spec` 4/5/6/8/10、lookup sizes(12,16/16)、lookup-chain 2/4、`--lookup-max-t`、suffix 2/5/6/8/12、草稿器 DFlash2（K8 / cap12 / conf0.3 / `--draft auto`）、流水窗 1/2/3、`STRATA_PIPELINE_HIT_MIN` 0.05/0.10/0.15、拆分比 25/26/27、`STRATA_SPLIT_CPU_SHARE=0`、`--adapt-every` 2/4/8、`STRATA_ADAPT_BETWEEN_REQUESTS=1`、hot/vram/ram 组合、`STRATA_FUSE_WAIT` 0/1、`STRATA_COLD_OVERLAP=8`、`STRATA_VERIFY_ASYNC_LAUNCH=1`。
**全部落在 86–96 的噪声带或更低**，没有一项稳定超过当前生产配置。

---

## 6. 建议的引擎级方向（按收益/风险排序）
1. **per-layer host（11–14 ms/窗）**：
   - 目标：把每层的主机工作（plan/actq/jobs 之外的 13ms 级开销，含门铃/flag 服务、指针更新）移到 helper 线程，与 GPU 计算重叠——`STRATA_VERIFY_ASYNC_LAUNCH` 已是雏形（threaded_launch + `release_gpu_waits` 回调），可以把它默认化或在 sm75 上做更细的流水。
   - 或缓存 per-layer 的计划/参数（T 相同的窗口复用），减少每窗重复计算。
2. **GPU-reach wait（~16 ms/窗，48%）**：
   - 方向 A：更细粒度的 stage handoff（参考 prefill 的 `STRATA_HANDOFF_PIPE` 把 chunk 分行传的做法），让 stage1 在 stage0 的层完成时就开始，而不是等整个 stage0 窗口。
   - 方向 B：解码层面的"跨窗重叠"——投机窗口已经流水（`--pipeline-windows 2`），可试更深（>3 已试过更差，但配合 partial-prefix 的细化可能有空间）。
3. **窗口结构（2.1–3.5 token/窗）**：MTP 接受率已 ~85%（296/348），限制在 T；增加 T 需要更强草稿或更长的接受链（DFlash2 已试更差）。
4. **注意**：引擎不是 run-to-run bit-exact（自适应缓存/异步 swap），所以"精确等价"要用**同配置多次统计 + 语义检查**判断，不能只看单次输出哈希。

---

## 7. 验收标准（质量中立）
- **质量**：`live64.py --trials 3` 全部通过（工具调用 + 断言）；`verify-1205.py image` 返回 Blue、`context` 检索到 MARBLE-7149；人工抽查看输出语义与基线一致。
- **性能**：request-D 12 次中位 ≥108 或 live64 中位 ≥82；若只做到部分提升，报告实际值与瓶颈分解（用 §4 的 5 个分量）。
- **不许**：改 KV 精度、采样、control vector、tail skip >7、任何改变最终 token 的改动。

---

## 8. 工程坑（踩过）
- 一次只能一个引擎（显存 22 GB×2）；不先停 8081 会 OOM（曾误判为引擎 bug）。
- 不要用 `pkill -f` 模式杀进程（会匹配到自己的 bash 或 8081）；用 `fuser -k <port>/tcp` + `pgrep -P <pid>`。
- 69,632 上下文需要 `FNX_EP2_HOT_GIB`/`HOT` 类预算收紧（1205 是 layer-split，长上下文用 `--kv-resident` 即可）；sFNX（EP2）另一路径与本文无关。
- 8081 服务输出在 journal（`journalctl --user -u strata-1205-8081 -n 200`），引擎日志在 `~/.local/state/strata-1205/engine.log`。
- 构建：`cmake` 在 `/home/agent/apps/2080ti/.venv/lib/python3.12/site-packages/cmake/data/bin/cmake`；nvcc `/usr/local/cuda-13.0/bin/nvcc`；`-DCMAKE_CUDA_ARCHITECTURES=75 -DSTRATA_ENABLE_CUDA=ON`。

---

## 9. 文件索引
- 生产配置：`~/.config/strata/launchers/1205-8081.json`（备份 `.before-night-opt-20261206`）
- 当前成绩与全部臂数据：`/home/agent/strata-research/agent-100tok-20261203/REPORT.zh-CN.md`（提交 `3a87bd9` 及更早）、`raw/b1205-*`、`/tmp/bench-1205-*.engine.log`
- 夜间记录：`~/.local/state/strata-1205/NIGHT-OPT-20261206.zh-CN.md`
- 质量脚本：`~/.local/state/strata-1205/verify-1205.py`、`/home/agent/strata-research/tp2-agent-110-20261205.fz8THnyO/live64.py`
- 源码：`/home/agent/apps/strata-sm75-decode-150/engine/src/core/verify.cpp`、`src/program/generate.cpp`、`src/core/host_graph_launch.hpp`

---

## 10. 参考项目 Mokrn/strata-turing 的可移植清单（2026-12-06 补充）

> **重要**：本节 10.1 #1/#2 与 10.2 的结论已被 §12 修订（基于 engine.log×源码交叉核对），动手前先读 §12。

背景：[Mokrn/strata-turing](https://github.com/Mokrn/strata-turing) 是 strata-ampere(0.1.60.1) 的 Turing fork，README 声称同机 111.8 tok/s 短对话 / 107.6 agent decode / 2,360 tok/s 32K prefill。
**本机隔离实测（副本 + 自编译）只有 69.9–71.8 tok/s（request-D 12 次中位），远低于本树 1206 版的 109.6–112.5。**
根因：它的加速很大一部分在**主机侧**（`STRATA_KQ512` AVX-512BW 专家池、72 GiB 2MB 大页、iommu=pt），本机 Ryzen 5 5600X 只有 AVX2、无大页，它自己就退化成 `CPU expert kernels: AVX-2`。

### 10.1 值得移植（GPU 侧，与 AVX2/层拆分兼容）
| # | 能力 | fork 开关 / 文件 | 本树现状 | fork 声称 | 移植成本 |
|---|---|---|---|---|---|
| 1 | SM75 3×FP16 Tensor Core `qsa_select` | `STRATA_SELECT_SM75_TC`，`src/kernels/cuda/qsa_select.cu`（SM75 默认 1） | 有同名文件（4024 行），但 Turing 上走**非 TC 回退**（文件注释 "prompt calls on cards without the tensor-core scorer (Turing)"） | 9–12.5×，0–0.009% cell diff、0% top-k 分歧 | 两文件 diff 仅 **45 hunks**，最优先 |
| 2 | 合并访存 INT8 TC Q8 GEMV | `STRATA_Q8_FAST`/`Q8_TC`/`Q8_FAST_HEAD`，`src/kernels/cuda/q8_sm86_fast.cuh`（355 行自包含头，included in `native_mmvq.cu`） | **完全缺失该文件** | 1.35–2.56×（dense 投影） | 复制头文件 + 接调用点 |
| 3 | 门铃/GDN/commit/PLE 重叠 | `STRATA_BELL_OVERLAP`、`STRATA_COMMIT_GDN_OVERLAP`、`STRATA_PLE_OVERLAP`、`STRATA_PIPE_ASYNC_BELL`（`src/core/verify.cpp`，6 文件引用） | 无 | 未量化；直击本机 16 ms/窗 GPU-reach 等待（占 48%） | 补丁级（两边都有 verify.cpp） |
| 4 | MTP 条件图 | `STRATA_MTP_COND`，`src/core/mtp.cpp` | 无 | 减少每窗主机开销 | 小 |
| 5 | HC mid 快路径 / 单波 BF16 matvec | `STRATA_HC_MID_FAST`（`fused_gr.cu`）、`STRATA_MMVF_1WAVE`（`native_bf16.cu`） | fused_gr 有 GR_FAST 系列但无 HC_MID_FAST | decode matvec | 中 |
| 6 | prefill 预热 | `STRATA_PREFILL_PREWARM`（3 文件） | 无 | 部分贡献其 2.3k prefill | 小 |

### 10.2 不要移植（硬件/架构不匹配）
- `STRATA_KQ512`、`KQ256`、`HC_Q8_*`（DP4A/AVX-512 主机专家内核）、`POOL_WEIGHTED`、`MEGA_*`、`EMB_STAGE`、`KQ_*`：需要 AVX-512BW，本机没有；
- `STRATA_MTP_HEAD_TP2`、`STRATA_TP2_PF_R0_PCT`/`STREAM_R0_PCT`、`PARK_TP2_PAR`：TP2 专用，1206 是层拆分；
- `STRATA_DRAFT_*`：DFlash2，本树已有等价物（DF2 系列）。

### 10.3 移植顺序与验证
1. #2（Q8 GEMV 头）→ #1（qsa_select TC）→ #3（overlap 家族）→ #4/#5/#6；
2. 每项都做成 **env 默认关** 的 opt-in 开关（参考 fork 的做法），便于 A/B 和回滚；
3. 验证：先跑本树 parity/一致性测试对齐数值，再按 §3 口径跑 request-D 12 次 + live64 3 次；质量按 §7；
4. 预期：按 fork 自报倍数与内核占比打折，合计有望 +10~25%（109.6 → 120–135）。

### 10.4 隔离副本位置（只读参考，别在里面改）
- 源码：`/home/agent/strata-research/strata-turing-test-20261206/repo`（commit `03e596e`，Wave 9=`a9adaef`；已打 3 处 CUDA 13 `cudaGraph*` 兼容补丁 + `-DSTRATA_MMQ=ON`）
- 可执行：`repo/build75/strata`；配置：`turing-test.json`；实测结果：`RESULTS.zh-CN.md`

---

## 11. 真实负载信号（2026-12-06 中午 DSH HTML 任务）——两条最高性价比方向

> **重要**：§11.2 的归因已被 §12.1 修订（不是 KV 带宽，而是窗口构成）；方向仍成立。

数据来源：用户当天中午用本机 8081 真实跑 DSH 的 HTML 任务时，逐回合观测到的引擎日志分布（工具调用/读写文件/切换上下文的真实 Agent 节奏）。

### 11.1 短输出 Tool-Call 回合的冷启动抖动 → Prefill-guided Expert Warmup
**现象**：`Output < 300 且 VRAM 专家命中率 < 75%` 的回合，decode 掉到 **40–65 tok/s**。真实样本：
- 12:31:10：命中率 **52.1%** + PCIe 流量 5.0% → 短回复；
- 12:36:05：命中率 **66.8%** + PCIe 流量 3.9% → 短回复。

**机制**：Agent 在读写文件、切换上下文时频繁进入新领域；工具返回后的增量 prefill 只有几十~几百 token，随后的短 decode（<300 token）来不及把新领域的专家"养热"就结束了——自适应层（`--adapt-every`）还没完成换入，命中率低、走 PCIe/RAM 的专家多，decode 被拖到 40–65。

**方向**：**Prefill-guided Expert Warmup**。在工具返回后的微量增量 Prefill 阶段，利用 prefill 已经算出的路由结果顺手更新/预热热点专家计数与换入队列（prefill 本来就知道这一批 token 选中了哪些专家），让紧随其后的首轮短 Decode 直接吃高命中率。可选实现层次：
1. prefill 结束时把该 chunk 的路由计数并入 adaptive tier 的衰减计数（相当于给 adapt 一次"提前量"）；
2. 对"prefill ≤ N token 且上一回合是短回复"的情况，把该 chunk 路由到的 top-K 专家直接标记为优先换入（跳过 gain 门槛 `--adapt-min-gain`）；
3. 估计成本：只在 prefill 尾部多一次计数合并/少量 swap，不改变输出（缓存放置变化，数学等价）。

**代码锚点**：自适应层与冷专家路径在 `src/program/generate.cpp`（`STRATA_ADAPT_*`、`--adapt-every/--adapt-swaps/--adapt-decay`、cold overlap 约 8626 行）与 `src/core/expert_source.cpp`；prefill 侧 `src/prefill/prefill.cpp`。

**验收**：用真实工具回合（含 `Output<300` 的短回合）回放，对比改动前后**短回合**的命中率与 decode（目标：52–67% → 85%+，40–65 → 90+ tok/s），并确认输出语义不变。

### 11.2 120K+ 深度的 Attention 带宽 → QSA 稠密注意力拆分内核的 tile / KV 微调
**现象**（同一会话内对照）：
| 上下文 | VRAM 命中 | decode |
|---|---:|---:|
| 27K | 95.8% | **118.1 tok/s** |
| 123.9K | 95.9% | **81.9 tok/s** |

命中率几乎相同，但 +100K 上下文带来约 **3.5 ms/token** 的纯 KV Cache 扫描开销——说明 100K+ 区间的瓶颈已经从专家搬运转到**注意力/KV 带宽**。

**方向**：针对 SM75 的 QSA 稠密注意力拆分内核（`STRATA_QSA_SPLIT_ATTN`，本树已有）做**分块大小（tile size）**与 **KV 量化/布局**的微调；并配合 §10.1 #1 的 SM75 3×FP16 TC `qsa_select`（选择阶段）与 #2 的合并访存 Q8 GEMV，把 100K+ 的基准线整体抬起来。
注意：KV 量化档位下调属于**质量相关**改动（本交接文档禁止项），只能做布局/分块/访存层面的优化，或在质量验收下才可动精度。

**代码锚点**：`src/kernels/cuda/qsa_select.cu`（选择/评分的 tile 与 TC 路径）、`STRATA_QSA_SPLIT_ATTN`/`STRATA_QSA_ROWS`/`STRATA_ATTN_DAILY`（1206 已在用）；长上下文 KV 路径 `--kv-resident`/`--kv`。

**验收**：构造 90K/120K/200K 三段长上下文，测 prefill 与 decode；目标：123.9K 的 81.9 → 95+ tok/s，且 27K 不退化；质量用同一套 live64/verify-1205 + 语义抽查。

### 11.3 优先级建议
1. §11.1 的 Warmup（只动缓存放置、质量中立、直接救真实短回合的 40–65 tok/s，体感收益最大）；
2. §11.2 的 QSA tile（配合 §10.1 #1 的 TC scorer，抬 100K+ 基准线）；
3. 两者都不与 §10 的移植清单冲突，可并行做。

---

## 12. 纠偏与修订（2026-12-06 晚，engine.log × 源码交叉核对）

来源：用户当天 DSH HTML 任务的真实 `engine.log` 逐回合数据 + 与只读参考库 strata-turing（Wave 1–9）的源码交叉核对。以下修订 §10/§11 的 4 处结论，并补充 3 处核对中发现的实现细节。

### 12.1 修订 §11.2：27K→123.9K 掉速不是 KV 带宽，是**窗口构成差异**
同命中率（94.8–95.9%）回合的实测：
| 回合 | Context | hit% | avgT | tok/win | spec 占比 | fresh 窗 | spec 窗 | 窗均耗 | 实测 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| #4 | 27.7K | 95.8% | 2.73 | 2.44 | **76.7%** | 32.3 ms | 17.1 ms | 20.7 ms | 118.1 |
| #8 | 59.3K | 94.8% | 2.45 | 2.01 | 45.7% | 30.0 ms | 16.9 ms | 24.0 ms | 83.7 |
| #43 | 123.9K | 95.9% | 2.57 | 1.96 | **39.5%** | 29.2 ms | 15.9 ms | 24.0 ms | 81.9 |
| #54 | 138.2K | 94.8% | 2.43 | 2.01 | 48.0% | 28.6 ms | 17.4 ms | 23.2 ms | 86.8 |

结论：**单窗耗时并不随上下文变慢**（fresh 28.6–29.2 ms、spec 15.9–17.4 ms，KV VRAM hit 99.77–99.96%）。掉速来自内容：27K 那轮在生成 30K token 高度重复的 HTML（acceptance 83.3%、spec 占比 76.7%），123.9K 是 438 token 的推理/工具回复（acceptance 61.6%、spec 39.5%）。原先"每 +100K ≈ 3.5 ms/token KV 扫描"的推断**不成立**。
修正后的含义：长上下文 decode 优化要按"内容/接受率"分层看；QSA split-attn 的价值主要在 **prefill TTFT 与长上下文 prefill**，不是 decode 稳态。

### 12.2 修订 §10.2：本树**已有** POOL_DEP（默认 ON），缺的是 POOL_WEIGHTED
- `engine/src/kernels/cpu/pool.cpp:922-923`：`STRATA_POOL_DEP` **默认开**（unset=ON，0.1.63 bit-exact，window -2.9%）；`STRATA_DEP_PAR_ACTQ` 也在（pool.cpp:1415 注释）。
- 因此 Wave 9 的 POOL_DEP/L1 h-quant/PAR_DEP_ACTQ **不需要移植**；本树真正缺的是 Wave 6 的 **`STRATA_POOL_WEIGHTED`**（按 token 数加权切分，AVX2 可用）。
- 若某轮实测冷回合 host 仍 32–44 ms/win，先确认 1206 的 env 里没有被设 `STRATA_POOL_DEP=0`，再看 `STRATA_POOL_WEIGHTED` 是否值得移植。

### 12.3 修订 §10.1 #1：SM75 TC scorer 只加速 **prefill**，decode 不走它
`qsa_block_scores_tc` 的调用点只在 `src/prefill/prefill.cpp:5464/9479`（另有 parity 测试）；decode 走 `qsa_block_scores → block_scores_rows_kernel`（`STRATA_QSA_ROWS=1`，45.8K 时约 0.23 ms/win）。
修正：移植 Wave 3 `STRATA_SELECT_SM75_TC` + Wave 5 `STRATA_GDN_TC` 的收益主要在**长上下文 prefill TTFT**（例如 124K 预填 64.6 s 那类场景），不是 decode 稳态；若要让 decode 也吃到，需要另接 `STRATA_IDX_FP16` 并先用本树已有 `STRATA_IDX_FP16_CHECK` 验 top-k 一致。

### 12.4 修订 §10.1 #2：`q8_sm86_fast.cuh` 会吃显存且 T=3 不如现役
- 该头只在 `STRATA_Q8_PACKED=1` 下挂载，会**额外复制一份重排权重（约 +2 GiB/卡）**，挤掉约 700 个 VRAM 专家槽（已观测到命中率下降）。
- 源码注释自证：SM75 上其 TC 核在 C=3..4 跑 **431–461 GB/s**，而现役未打包 `native_mmvq` 在 T=3 已跑 **475–485 GB/s**（GDN qkv/out）、445 GB/s（LM Head）；声称的 1.35–2.56× 主要来自 C=5..16（lookup 窗）和旧版慢核。
- 更优做法：写**原地读取 GGUF Q8_0**（0 额外显存）的 SM75 INT8 TC GEMV，专打 LM Head（T≥3）与 T=5..8 lookup 窗（可配合 Wave 8 的 `kIlRows58_75`，约 9 行）。

### 12.5 新发现（最高性价比的一步）：`STRATA_QSA_SPLIT_ATTN` 在本树被另一个 env 门控
- 本树 `src/kernels/cuda/qsa_prompt_attn.cu:2448-2452`：`STRATA_QSA_SPLIT_ATTN` 在 sm75 上需要 **`STRATA_QSA_SPLIT_ATTN_SM75`** 同时置位，否则 `cc[dev] < 80` 直接 `return false` → **静默回退标量 SIMT**。
- 1206-8081.json 只设了 `STRATA_QSA_SPLIT_ATTN=1`，没设 `_SM75` → 该开关一直空转。**先做 10 分钟验证**：加 `STRATA_QSA_SPLIT_ATTN_SM75=1` 跑 parity + request-D，确认数值与收益；若内核在 sm75 上不成立，再移植 fork 的 Wave 7 `STRATA_PA_V2T`（同文件，约 60 行：Turing 1-stage 寄存器流水 Smem2T INT8 TC，无 cp.async，19.7 KB SMEM，`launch<1,true>` 路径）。
- 注意：本树已有 `launch<1,true>` + `STRATA_PA_V1_PREFETCH`（默认随 `STRATA_SM75_PERF=1` 开），与 fork 的 v2 是两条不同路径，别重复劳动。

### 12.6 修订后的优先级（全部 env 默认关的 opt-in、质量中立）
**P0 — 直击真实短回合冷启动（39–68 → 85–95+ tok/s）**
1. `Prefill-guided Expert Warmup`：prefill 已有 `sp.on_routes`，把它同时喂给 GPU `drive.d.usage` 并在 decode 前触发一次换入；覆盖 short_read 小增量（不要卡 `pf_gpu_toks >= 64`），允许 48–96 swaps 突发。
2. 低命中突发模式：命中率 < 80% 或首 8 窗时临时提高 swap 频率/配额（现役 `--adapt-every 4 --adapt-swaps 16` 在 48 层每窗只换 4 个专家；124K prefill 后的回合要爬 445 token 才恢复，而 `adapt wait = 0.00 ms` 说明还有余量）。
3. （可选）移植 Wave 6 `STRATA_POOL_WEIGHTED`；POOL_DEP 已在本树，先确认没被 env 关掉。

**P1 — 低成本解锁 SM75 GPU 稳态与 MTP 链**
4. 先试 `STRATA_QSA_SPLIT_ATTN_SM75=1`；不行再移植 Wave 7 `STRATA_PA_V2T`（~60 行）。
5. 移植 `STRATA_MMVF_1WAVE`（`native_bf16.cu`）、`STRATA_COMMIT_GDN_OVERLAP` / `STRATA_PLE_OVERLAP`（`verify.cpp`，`BELL_OVERLAP`/`PIPE_ASYNC_BELL` 的收益已被 1206 的 `STRATA_VERIFY_DEVICE_HITS_PCIE=1` + `STRATA_SPLIT_ASYNC_SVC=1` 大部分覆盖）、Wave 8 `kIlRows58_75`（`native_mmvq.cu`，~9 行）。
6. 移植 `STRATA_MTP_COND`（`mtp.cpp`，含 CUDA 13 适配）：日志里 chain late 占投机窗 20–40%，减少 MTP 多步链的主机往返可直接提高 spec%。

**P2 — 零显存开销的原地 Q8_0 TC 与长上下文 Prefill**
7. 原地 GGUF Q8_0 INT8 TC GEMV（不启用 `STRATA_Q8_PACKED`）：先用 microbench 测 LM Head T=3..8 与 T=5..8 lookup 窗，实测正收益再接入。
8. Wave 3 `STRATA_SELECT_SM75_TC` + Wave 5 `STRATA_GDN_TC`：主要缩短 45K–135K 上下文切换/重建的 TTFT；若动 `STRATA_IDX_FP16`，先跑 `STRATA_IDX_FP16_CHECK`。

### 12.7 质量红线（不变）
不动 KV 精度、采样、control vector、`STRATA_ROUTE_TAIL_SKIP`>7；所有新路径默认关、可回滚；每项先 parity/一致性，再 request-D 12 次 + live64 3 次。
