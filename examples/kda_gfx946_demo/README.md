# KDA-HIP gfx946（少伯）验证与评测 Demo

基于 `HYGON-AI/flash-train` `zhipu` 分支（含 PR #57 packed varlen CP）做了最小 gfx946 适配，用于在少伯单卡上验证 KDA 正确性、测 TFLOPS / MFU、并用 `hipprof` 抓 trace 回传分析。

## 相对 `zhipu` 的关键改动

1. **修复 `zhipu` 上 PR #58 遗留编译错误**：补回 `python/flash_train/torch/csrc/flash_train_torch_capi.cpp` `destroyGdnPlan` 漏掉的 `}`。
2. **放行 `gfx946`**：
   - `g2_runner.cpp`：`deviceSupported()` 允许 `gfx946`（仍经 `g2_kernels_usable()` 探针校验）；
   - `g2_common.h`：BF16 MMAC（`__builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts`）放开 `__gfx946__`；
   - **`g2_fwd_intra.cuh` / `g2_fwd_intra2.cuh` / `g2_intra_pi.cuh`**：少伯指令集删除了 `V_MMAC_16X16X8_F32`（Opcode 968），在 `__gfx946__` 下改为等价的两次 `V_MMAC_16X16X4_F32`（`__builtin_hcu_mmac_16x16x4_f32_vstep_lts`，零布局改动、保持全 FP32 精度）；
   - 默认复用 gfx938 优化路径（`v_cvt_pk_bf16_f32`、`v_pk_*_f32`、`ds_read_m32x16_bf16`、`matrix_load_32x32_b16` 等），脚本会自动探测当前 `dcc` 的 MLS 参数个数（7 参/8 参 `bps`）。
3. **不改动 gfx936 / gfx938 的生成代码**。

## 一键运行

在少伯（gfx946）容器/环境中，解压后直接执行：

```bash
bash examples/kda_gfx946_demo/run_gfx946_demo.sh
```

脚本会自动完成：
1. 采集环境信息（`rocminfo`、`hy-smi`、`dcc --version`、`torch`）；
2. 探测 `gfx946` 编译器 builtin（MMAC 与 MLS 7/8 参）；
3. 仅针对 `ARCH=gfx946` 编译并安装 wheel（跳过当前 `zhipu` 上 GDN gfx938 的编译问题）；
4. 跑完整 **FP64 精度对拍 + 逐位确定性门禁**（覆盖定长、packed varlen、l2norm/gate 开关、重算开关、GLM `2048/8`、宽版 `H=64`）与 `pytest tests/python/torch_kda_test.py`；
5. 跑多形态 **Fwd / Bwd / Total 耗时 + TFLOPS + MFU + 有效 I/O 带宽**（同时测量 8192³ BF16 GEMM 实测峰值作对照）；
6. 用 `hipprof` 抓取 `8192x24` 和 `2048x8` 的 `--hip-trace` 与 `--pmc` 计数器。

## 常用开关

- **指定少伯实卡 BF16 理论峰值算 MFU**（若 `rocminfo`/torch 没报出真实频率，建议显式传）：
  ```bash
  PEAK_TFLOPS=500 bash examples/kda_gfx946_demo/run_gfx946_demo.sh
  ```
- **保守回退模式**（如果现场 `dcc` 对某项 938 优化指令有兼容/精度问题，一键关掉 938 专属优化，仅保留 BF16 MMAC + `2×16x16x4_f32` 基线路径）：
  ```bash
  G2_946_CONSERVATIVE=1 bash examples/kda_gfx946_demo/run_gfx946_demo.sh
  ```
- **只重跑 benchmark / hipprof（跳过重编）**：
  ```bash
  SKIP_BUILD=1 SKIP_PYTEST=1 bash examples/kda_gfx946_demo/run_gfx946_demo.sh
  ```

## 回传产物

运行完成后会在当前目录生成 `kda_gfx946_results_<时间戳>/`，按终端最后提示的 `tar -czf ...` 命令打包发回即可（包含 `env_info.txt`、`verify.log/.json`、`bench_*.log/.json`、`hipprof_trace_*`、`hipprof_pmc_*`）。
