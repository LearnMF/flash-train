# KDA `gfx946`（少伯）MFU / MBU 与稳态 PMC 评测套件（Audited v2）

本目录保存面向少伯 `gfx946` 96 CU 的 Chunked KDA 纯核 **MFU / MBU** 评测与 `hipprof --pmc` 物理访存字节统计脚本，以及基线提交 `b3e39b5`（`W6_FINAL`）在 `0.80 GHz` 下的 18 组实测存档。

## 目录结构

| 文件 | 说明 |
|---|---|
| `kda_mfu_mbu_bench_v2.py` | 审计修正版 MFU/MBU 主评测脚本，支持 `--impl flash_train`、`--impl standalone_so`、`--impl fla`，支持注入 `--pmc-detail-json` 计算真实硬件 HBM 带宽与逐核剖面 |
| `run_pmc_3step.py` | 自包含 3-step 前反向触发脚本（供 `hipprof --pmc` 采集第 3 步稳态 EA 计数器） |
| `parse_pmc_ea.py` | 解析 `hipprof --pmc` CSV 为 `pmc_detail.json`（按实卡校准公式 `RD = TCC_EA_RDREQ_sum * 256`、`WR = 64 * WRREQ_64B + 32 * (WRREQ - WRREQ_64B)`） |
| `pmc_g_ea.txt` | `hipprof --pmc` EA/L2 计数器配置 |
| `run_gfx946_mfu_mbu.sh` | 一键端到端脚本（采集 4 组锚点 PMC → 解析 JSON → 跑全 18 组 MFU/MBU） |
| `results/mfu_mbu_W6_0p8.json` | `b3e39b5`（`W6_FINAL`）在 `gfx946 @0.80 GHz` 的 18 组实测原始 JSON |
| `results/pmc_w6_detail.json` | `b3e39b5` 在 `8192x64 / 16384x32 / 16384x48 / 65536x12` 的稳态 PMC 逐核流量 JSON |

## 口径与峰值分母

- **Model FLOPs（对齐飞书跨平台总表）**：PaLM 约定 `Bwd = 2 × Fwd`（不含重算），每 `(token, head)` 对应 `Fwd = 182,955`、`Bwd = 365,910`、`Total = 548,865 FLOP`（同时输出严格下三角口径 `tot_mfu_strict_tri_pct = 0.8209×`）。
- **硬件峰值分母（`gfx946` 96 CU）**：
  - `@0.80 GHz`：BF16 理论算力 `314.5728 TFLOPS`，HBM 理论带宽 `3600.0 GB/s`，实测全双工拷贝可达墙 `2176.3 GB/s`。
  - `@1.50 GHz`：BF16 理论算力 `589.824 TFLOPS`，HBM 理论带宽 `3600.0 GB/s`，参考可达墙 `2836.0 GB/s`。
- **MBU 双口径**：同时输出 **Actual-HBM MBU**（实测 PMC 物理 DRAM 流量 ÷ `3600 GB/s` 及 ÷ 可达带宽墙）与 **Min-IO MBU**（算法最小外部张量 `3,596 B/th` ÷ 耗时 ÷ `3600 GB/s`）。

## 快速运行

```bash
# 1. 使用已安装的 flash_train wheel（默认）
bash benchmarks/kda_gfx946_mfu/run_gfx946_mfu_mbu.sh

# 2. 使用独立编译的 libkda*.so（如 3-arch 产线库）
IMPL=standalone_so SO=/path/to/libkda_W6_FINAL_3arch.so \
  bash benchmarks/kda_gfx946_mfu/run_gfx946_mfu_mbu.sh

# 3. 节点解锁 1.50 GHz 满频后运行
HW=gfx946_96cu_1p5 bash benchmarks/kda_gfx946_mfu/run_gfx946_mfu_mbu.sh
```

## 参考实测摘要（`b3e39b5` @ `0.80 GHz` 锁频实测）

| Shape (`T/H`) | Fwd / Bwd / Tot (ms) | Tot TFLOPS (**MFU%**) | ActHBM GB/s (**MBU / 可达**) |
|---|---:|---:|---:|
| `8192/64` (PMC) | 2.484 / 6.154 / **8.638** | 33.31 (**10.59%**) | 1,356 (**37.7% / 62.3%**) |
| `16384/32` (PMC) | 2.813 / 6.352 / **9.164** | 31.40 (**9.98%**) | 1,241 (**34.5% / 57.0%**) |
| `16384/48` (PMC) | 3.584 / 8.883 / **12.468** | 34.62 (**11.01%**) | 1,372 (**38.1% / 63.1%**) |
| `65536/12` (PMC) | 4.708 / 9.870 / **14.578** | 29.61 (**9.41%**) | 1,172 (**32.5% / 53.8%**) |
