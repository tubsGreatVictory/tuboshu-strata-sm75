# tuboshu-strata-sm75

**Strata 的 Turing（sm_75）特化 fork**，面向 **双 RTX 2080 Ti 22 GB + 非对称 PCIe（一张 x4、一张 x16）+ NVLink P2P** 的组合，代号 "tuboshu"。

保留 Strata 的引擎与 serving 形态，叠加一组经过验证的 opt-in SM75/AVX2 快路径、针对真实 Agent 流量
（短工具调用回合）调过的专家缓存预热策略，并固化两个工作点：

| 模式 | 含义 | 适用 |
|---|---|---|
| **TS0（无损）** | `STRATA_ROUTE_TAIL_SKIP=0`，每个路由专家都算 | 最高保真，仍然快 |
| **TS7（极速）** | `STRATA_ROUTE_TAIL_SKIP=7`，跳过窗口内低秩冷专家 | 最高 decode |

两者都是 int8 KV、MTP 投机解码、256K 上下文、图文，跑在同一台双 2080 Ti 上。

## 本机实测（参考机）

2× RTX 2080 Ti 22 GB（NV2 NVLink，x4 + x16），AMD Ryzen 5 5600X（AVX2，无 AVX-512），121 GiB RAM，
驱动 595.112.07，CUDA 13.0，模型 `Qwen3.8-Flash-Next-UD-Q4_K_XL`，256K 上下文，int8 KV。

口径：真实 Agent 请求（request-D：38 条消息、32 个工具、45,835 token prompt），暖回放（前缀缓存命中），
12 次，取引擎自报 `generated in … (X tok/s)` 与客户端计时。

| 版本 | decode 中位 | 范围 |
|---|---:|---|
| 上游 Strata `0.1.70`（本机同模型基线） | **85.9 tok/s** | 62.5 – 184.4 |
| **本 fork TS0（无损）** | **124.5 tok/s** | 77.2 – 192.5 |
| **本 fork TS7（极速）** | **150.9 tok/s** | 102.9 – 265.5 |

即相对同机上游基线 **+45%（TS0）/ +76%（TS7）**。长上下文：~128K prompt 的 prefill 约 1.9–2.1K tok/s
（256K 冷 prefill 实测 1,908 tok/s），decode 随内容与接受率落在 70–90 tok/s 区间。

> 数据来自单机单模型，请用自己的流量复测。

## 主要改动

- **非对称 PCIe 专家传输**：专家 blob 走快卡的链路、再经 NVLink P2P（显存 flag 同步）转发给窄链路卡，
  避免两张卡各自承担 x4/x16 的不对称；prefill 的 pinned 专家权重同样走 relay。
- **NVLink P2P 集合通信**（`STRATA_TP_AR_P2P`、`STRATA_TP_AR_VRAM_FLAG`）。
- **SM75 内核快路径**（全部 opt-in、默认不动）：INT8 TC QSA split attention、融合 GDN scan、GR Q8 up 列、
  专家尾裁剪、dense tuned/rows、HC/GR 融合、PLE compact/copy-stream、MTP 头 Q8。
- **Agent 调优的专家缓存**：`--adapt-every/--adapt-swaps`、`STRATA_ROUTE_TAIL_SKIP`（0–7）、
  `--mtp-max-t`、lookup/suffix 草稿、层拆分下的 pipeline windows。
- **图文**（`--vision`）、256K 上下文、int8 KV + `--kv-resident` 流式。

## 目录

```
engine/  terminal/  cmake/  tools/    源码与构建
configs/   两个工作点配置（路径已脱敏为 /home/agent）
launchers/ bash 启动器（systemd --user、监控、停止）
desktop/   两个模式的 .desktop
docs/      引擎优化交接、TP2 设计、多卡说明
```

## 构建与运行

```bash
cmake -B build75 -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_ARCHITECTURES=75 -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON
cmake --build build75 -j "$(nproc)"
```

改 `configs/1206-ts7-8081.json` 里的 `exe`、`--pack`、`--native`、`--mtp`、`--ple-gguf`、`--expert-profile`、
tokenizer 为你的路径；把 `launchers/strata-1206-ts7` 放进 `~/.local/bin/` 后运行即可（监听 `0.0.0.0:8081`，
监控 `/api-monitor`，OpenAI 接口 `/v1`）。

## 隐私说明

发布前已脱敏：用户名、主机名、局域网 IP、家目录路径替换为 `/home/agent`、`strata-host`、`127.0.0.1`；
不含模型权重、API key、服务日志或用户内容。测试夹具里出现的 `sk-secret` 等字符串来自上游测试代码，不是凭据。

## 许可

MIT，继承上游 Strata，见 `LICENSE`。上游引擎：[Niko1221/Strata](https://github.com/Niko1221/Strata)。
