# tuboshu-strata-sm75

[English](README.md) | **中文** · [详细实测成绩 (中文)](BENCHMARKS.zh-CN.md) | [Detailed Benchmarks (EN)](BENCHMARKS.md)

**[Strata](https://github.com/Niko1221/Strata) 的 Turing（`sm_75`）特化分支**，面向 **双 RTX 2080 Ti 22 GB + 非对称 PCIe（一张 PCIe 3.0 x16、一张 PCIe 3.0 x4）+ NVLink（NV2）P2P** 硬件拓扑，代号 **"tuboshu"**。

本分支完整保留 Strata 上游默认路径与 OpenAI/Anthropic 兼容服务层，叠加了一套经四阶段对照实验与 `13.6` 小时（`4,009` 次真实请求）生产长跑验证的 **opt-in（默认关闭）** 优化栈，涵盖 SM75 CUDA 内核、AVX2 CPU 辅助、双链路 NVLink 中继以及面向真实 Agent 负载的投机流水线与缓存调度，并固化两套生产工作点：

| 模式 | 策略 | 适用场景 |
|---|---|---|
| **TS0（无损全专家）** | `STRATA_ROUTE_TAIL_SKIP=0` | 100% 计算所有路由专家，零质量近似、高保真 |
| **TS7（极速版）** | `STRATA_ROUTE_TAIL_SKIP=7` | 解码期跳过未命中的低秩尾专家，追求极限 decode 速度 |

两套模式均在同一台双 2080 Ti 22 GB 上完整启用 **`int8` KV**、**原生 256K 上下文**（`--kv-resident 131072`，超 128K 自动流式换页）、**MTP 投机解码**、**多模态图文（`--vision`）** 与 **ESP 控制向量**（`4–44` 层，`scale 1.0`）。

---

## 核心实测成绩一览

**参考测试平台**：2× RTX 2080 Ti 22 GB（Turing `sm_75`，NV2 NVLink；`CUDA0` PCIe 3.0 x16 `~13.1 GB/s`，`CUDA1` PCIe 3.0 x4 `~2.9 GB/s`）、AMD Ryzen 5 5600X（6C/12T，32 MiB L3，AVX2，无 AVX-512）、128 GiB DDR4（Linux 可用 `121 GiB`）、驱动 `595.112.07`、CUDA `13.5`（兼容 12.8+）、模型 `Qwen3.8-Flash-Next-UD-Q4_K_XL`（48 层：36 GDN + 12 QSA，每层 512 专家，top-10 激活）。

### 1. 四阶段端到端提速总览（同机同模型）

| 测试项与负载 | 优化起点基线（`1205` / 调优前） | **TS0（无损）** | **TS7（极速）** | 提升幅度 |
|---|---|---|---|---|
| **`request-D`**（`45.8K` 暖回放，引擎中位，`SUFFIX_CACHE=0`） | `72.0 tok/s`（纯配置上限 `91.5`） | **`107.6 tok/s`**（`87.4–115.4`） | **`132.6 tok/s`**（`115.0–147.3`） | **`+49%` TS0 / `+84%` TS7**（较 `72.0`） |
| **`request-D` 45.8K 冷 Prefill** | `1,182 tok/s` | **`1,398.4 tok/s`** | **`1,396.6 tok/s`** | **`+18.3%`** |
| **`live64`**（真实 64K 多轮代码 Agent，3 轮中位） | `54.76 tok/s`（纯配置上限 `67.64`） | **`105.52 tok/s`**（`79.6–111.0`） | **`131.22 tok/s`**（峰值 **`162.69`**） | **`1.93×` TS0 / `2.40×` TS7** |
| **260K 冷 Prefill + 大海捞针**（`259,951–260,004 tok`，`MARBLE-7149`） | `2,108.2 tok/s`（`123.3 s`） | **`2,319.1–2,328.5 tok/s`**（`111.6–112.1 s`）✅ | **`2,310.8–2,315.1 tok/s`**（`112.3–112.5 s`）✅ | **`+10.5%`**（`-11.7 s`） |
| **多模态图文门禁**（`32×32` PNG → `"Blue"`） | `4.22 s` | **`1.82 s`** ✅ | **`1.84 s`** ✅ | 双模式全通过 |

### 2. 真实 Agent 长上下文确定性基准（`bench_dsh_v2`，`64K → 154K`，`temperature=0, seed=42`）

直接按真实 81 轮 HTML/代码 Agent 会话画像建模（`M1` = `63.7K` + `135.0K` 长思考+长 HTML 且触发 KV 流式换页，`M2` = 135K 下连续 6 轮代码编辑，`M3` = `56 / 1,317 / 2,380 / 14,255` 增量 Prefill 阶梯，`Sim-10K-s` = 模拟 10K 输出多轮会话的综合墙钟耗时）：

| 配置版本 | `Sim-10K-s` ↓ | 加权 Decode ↑ | `M1` (`64K+135K`) | `M2` (`135K` 6连编辑) | 短编辑 Prefill (`M2.2–M2.6`) ↓ | `M3` `1.3K / 2.4K / 14.3K` Prefill ↓ |
|---|---:|---:|---:|---:|---:|---|
| TS7 DSH 调优前 (`mtp=4, lazy=0, sr=64`) | `132.47 s` | `83.03 tok/s` | `77.51 tok/s` | `107.18 tok/s` | `7,133 ms` | `3,351 / 4,805 / 13,077 ms` |
| **TS7 最终版 (`mtp=3, lazy=1, sr=384, adapt32, nt128`)** | **`125.26 s`** | **`87.85 tok/s`** | **`82.74 tok/s`** | **`109.24 tok/s`**（峰 `143.6`） | **`3,924–4,191 ms` (-41.2%)** | **`3,102 / 4,377 / 12,956 ms`** (`425 / 544 / 1,100 t/s`) |
| **TS0 最终版 (`mtp=3, lazy=1, sr=384`，无损)** | **`141.09 s`** | **`77.76 tok/s`** | **`74.01 tok/s`**（较 `lazy=0` `+6.7%`） | **`92.62 tok/s`**（`+5.6%`） | **`4,913 ms` (-32.0%)** | **`3,356 / 4,794 / 13,211 ms`** |

### 3. 长时生产耐久遥测（连续 `4,009` 次真实请求 / `13.6` 活跃引擎小时）

- **`1,457,267` 个解码窗口**（`37,026 s` 解码 + `11,971 s` 预填充）：全量均值 **`25.47 ms/窗`**（`avg T = 3.13`，`2.56 tok/窗`）；命中路径的投机窗口仅 **`19.6 ms/窗`**（`2.74 tok/窗`，等效 ~`140 tok/s`）。
- Suffix 草稿接受率 **`78%`**（`809,376 / 1,038,202`）；130K+ 上下文 KV 流式显存命中率 **`99.86%–99.92%`**。
- 常驻服务显存余量（256K + 图文）：GPU 0 剩余 **`690 MiB`**，GPU 1 剩余 **`569–570 MiB`**；所有门禁与降压满载测试均 **0 报错 / 0 non-finite**。

> 完整四阶段消融数据、微秒级流水线轨迹剖析、显卡降压遥测与已淘汰负向方向请参见 [BENCHMARKS.zh-CN.md](BENCHMARKS.zh-CN.md)。

---

## 四大核心优化方向（全部 Opt-In）

1. **SM75 GPU 算子与零显存增量原位压缩**
   - `STRATA_Q8_INPLACE=1` + `STRATA_Q8_FAST=1`：双卡 180 个 `Q8_0` 稠密矩阵（`2.76 GiB`）原位重排，`+0 MiB` 显存开销，LM Head GEMV 实测带宽 `540–550 GB/s`。
   - `STRATA_SELECT_SM75_TC=1`、`STRATA_GDN_TC=1`、`STRATA_QSA_SPLIT_ATTN=1`、`STRATA_MMVQ_IL_WIDE_SM75=1`、`STRATA_PA_V2T=1`、`STRATA_EXPERT_V2K=1`、`STRATA_LFUSE=1`、`STRATA_QFUSE=1`、`STRATA_FUSE_HEAD_GR=1`、`STRATA_GR_Q8_UP_COLS=16`、`STRATA_MTP_HC_Q8=1`、`STRATA_PLE_COMPACT=1`。
2. **非对称 PCIe 双链路 NVLink 中继与全尺寸 Prefill 提速**
   - `STRATA_LOCAL_PREFILL_RELAY=1`（`6 × 4 MiB` 槽位）+ `STRATA_PREFILL_RELAY_DIRECT_PCT=18`：固定专家权重走快卡 x16（`CUDA0`）经 NVLink 转发至慢卡（`CUDA1`），同时 18% 分条直走 `CUDA1` x4 链路（`45.8K` 预填充 `+18.3%`，`260K` 预填充 `+10.5%`）；`STRATA_ADAPT_RELAY=1` + `STRATA_P2P_HANDOFF=1` 同步加速动态换槽与阶段交接。
   - `--short-read 384`：贴合 `short_read` 与 `batched` prefill 在 `~400 tok` 处的理论交叉点，使 `138–315 tok` 工具回包免去 7,000 槽显存借还与预热抖动，短编辑预填充提速 **`32%–41%`**。
   - `STRATA_PREFILL_CPU_SHARE_NT=128`：放宽 `400–3,072 tok` 分段预填充的 CPU 分担阈值（`1.3K +6.1%`，`2.4K +8.8%`，零显存损耗）。
3. **AVX2 CPU 辅助与面向 Agent 负载的专家缓存调度**
   - `STRATA_KQ256=1`、`STRATA_S1_POOL_PRIO=1`、`STRATA_DHP_SKIP_WAITB=1`、`STRATA_POOL_FUSE_HQ=1`、`STRATA_DEP_PAR_ACTQ=1`、`STRATA_VERIFY_QDEDUP=1`、`STRATA_NO_ARENA_THP=1`。
   - `STRATA_ADAPT_BETWEEN_REQUESTS=32` + `STRATA_PREFILL_PREWARM=1`（`96` 槽）+ `STRATA_ADAPT_COLD_BURST=1`：利用请求真空闲间隙（约 `8.5 ms`，非关键路径）预换 32 个热专家，同小时 `M1` 提速 `+7.9%`。
4. **双卡投机流水线减回滚（`--layer-split 24 --pipeline-windows 2`）**
   - `--mtp-max-t 3` + `STRATA_PIPELINE_LAZY_CHAIN=1`：按需惰性延伸 CUDA1 MTP 草稿链（平均链输出 `6.4 → 3.4`），回滚率降 `10–13%`，长文每窗延迟压低约 `3 ms`（TS0 上较 `LAZY=0` 快 `-8.61 s`）。
   - `STRATA_PIPELINE_PARTIAL_PREFIX=1`、`STRATA_PIPELINE_REUSE_STAGE0_STATE=1`、`STRATA_PIPELINE_LOOKUP_RUN=1`、`STRATA_SUFFIX_CACHE=1`。

---

## 目录结构

```text
engine/              Strata C++/CUDA/CPU 引擎源码（含全套 opt-in SM75 快路径）
terminal/            serve/server.py（OpenAI/Anthropic 兼容接口 + /api-monitor）与控制脚本
tools/               构建校验、溢出/链接检查与基准工具
configs/             TS0 / TS7 两套工作点配置（路径已脱敏为 /home/agent）
launchers/           bash 启动器（systemd --user 托管、监控、停止）
desktop/             TS0（无损版）与 TS7（极速版）桌面入口
docs/                12 月 6 日引擎优化移交文档、多卡说明、TP2 实验设计
README.md            英文总览
README.zh-CN.md      中文总览（本文）
BENCHMARKS.md        完整英文实测报告
BENCHMARKS.zh-CN.md  完整中文实测报告
```

---

## 构建与运行（Linux + CUDA）

环境要求：CUDA 12.8+（已于 CUDA 13.5 / 驱动 595.112.07 实测通过）、CMake 3.24+、Ninja、C++17 编译器。

```bash
cmake -S engine -B build75 -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_ARCHITECTURES=75 \
      -DSTRATA_ENABLE_CUDA=ON \
      -DSTRATA_NATIVE_EXPERTS=ON
cmake --build build75 -j "$(nproc)"
```

编译产物位于 `build75/strata`。

### 快速启动

1. 修改 `configs/1206-ts7-8081.json`（极速版）或 `configs/1206-ts0-8081.json`（无损版），将 `/home/agent/...` 占位路径替换为本机路径（`exe`、`--pack`、`--native`、`--mtp`、`--ple-gguf`、`--expert-profile`、`tokenizer`、`vision.*`）。
   - 请确认 `"gpu": [1, 0]` 与 `"gpu_order": "as_given"` 让 **快卡 PCIe x16 排在第一位（`CUDA0`）**、**窄链路 PCIe x4 排在第二位（`CUDA1`）**。
2. 安装启动脚本：
   ```bash
   install -m 755 launchers/strata-1206-ts7 ~/.local/bin/
   install -m 755 launchers/strata-1206-ts0 ~/.local/bin/
   ```
3. 启动服务（OpenAI 接口 `:8081/v1`，监控网页 `:8081/api-monitor`）：
   ```bash
   strata-1206-ts7            # 启动极速 TS7 版并打开监控页
   strata-1206-ts7 --no-open  # 后台无界面启动
   strata-1206-ts7 stop       # 停止服务
   ```

---

## 隐私与脱敏说明

本发布包已完成脱敏：用户名、主机名、局域网 IP 与家目录路径均替换为 `/home/agent`、`strata-host`、`127.0.0.1` / `0.0.0.0`；不包含任何模型权重、API Key、真实服务日志或用户对话内容。`terminal/tests/` 中出现的 `sk-secret` 等字样来自上游单元测试夹具，并非真实凭据。

## 许可

MIT，继承自上游 Strata，见 [LICENSE](LICENSE)。  
上游项目：[Niko1221/Strata](https://github.com/Niko1221/Strata)。
