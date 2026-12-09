# MoEReduceRS (`rs_nn` / `rs_nt`) `gfx936` 三阶段优化说明与实测报告

- **优化基线**：`HYGON-AI/flash-train` 分支 `zhipu`（commit `c6a7e15`，包含已合入 PR #71 `79cf529 feat(ag/rs): moe gemm overlap`）
- **优化分支**：[`LearnMF/flash-train@feat/moereducers-gfx936-opt`](https://github.com/LearnMF/flash-train/tree/feat/moereducers-gfx936-opt)
  - Commit 1（`80d43b6`）：Stage 1 系统调度、CU 分区、128-bit 非临时 Scatter/Sum 向量化与并行冷元数据
  - Commit 2（`d0407de`）：Stage 2 零屏障 Wave-Local LDS `dwordx4` 汇编尾段重构（`ftrain_moe_rs_nn.s`、`ftrain_moe_rs_nt.s`）
  - Commit 3（`5915640`）：Stage 3 私有中间张量 `gemm_output_` Chunk-Major 连续布局重构、`s77` 重载修复与混合 `buffer_store` 缓存策略（`32K rs_nn` 突破 `324.8 TFLOPS` = 单卡 hipBLASLt `98.0%`！）
- **实测平台**：`bw52` — 8× Hygon BW1000 64G（`gfx936`，80 CUs @ `1500 MHz`，4 SE，BF16 理论峰值 `477.9 TFLOPS`，hipBLASLt 实测上限 `331.6 TFLOPS`，HBM `1.339 TB/s`，L2 `8 MB`，LDS `64 KB/CU`，8 卡 HSW P2P `126.6–141.5 GB/s`），DTK `26.04.0-0`
- **精度与回归门禁**：
  - **纯 BF16 数值等价**：无 FP8 / 低精度近似；Stage 2 汇编尾段重构与 Stage 3 Chunk-Major 布局改造在单卡全输出上均达到 **`diff = 0`（逐比特一致）**。
  - **全量 CTest 通过**：`13/13` MoE 测试 `100% PASS`（`37.01 s`），覆盖 `ftrain_moe_launcher`、`ftrain_moe_environment`、`ftrain_moe_no_torch`、全部 8 条 AG 多卡数值回归测试以及 `ftrain_moe_numerics_rs_nn` / `ftrain_moe_numerics_rs_nt`。
  - **严格空闲 8 卡 ABBA 对照**：冻结基线 `/tmp/ft_rs_frozen/lib/libflash_train.so.0.1.0`（`SHA256 = cad6ab28e9753dc5eeb852f6d08978ef34990841097cfb90d44a5564a693c268`） vs 最终 Stage 3 候选库（`SHA256 = 498a2e6cc8ea30c0047abd5c82be3187d56bdeb8347b2c73074c2eb0925f4c7a`），默认 **零环境变量覆盖**，全部 16 组压测 `passed=true, nonfinite=0`，`max_abs` 与 PR #71 完全一致（`3.05e-05` @ 4K、`6.10e-05` @ 8K/16K、`1.22e-04` @ 32K）。

---

## 1. 总览：三阶段演进与最终 8 卡零环境变量 ABBA 矩阵

全部数据在 8 卡完全空闲（`hy-smi` 计算占用 `0%`）下，采用严格 `A1-B1-B2-A2` 交替 ABBA 采集（`E=64, topk=6, TP=8, BF16`），以每次迭代 8 卡最慢 rank 构成关键路径耗时中位数 `crit_med`。

| Route | Shape (`M×N×K`) | Mode | **初始 PR #71 基线** | Stage 1（系统/通信） | Stage 2（汇编尾段） | **最终 Stage 3 (`B` / 同批 `A`)** | **同批 ABBA 加速比** | **相对初始基线提升** | 最终端到端算力 | Host Enq (`A → B`) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rs_nn` | `4096³` | `equal` | `1.461 ms` | `1.379 ms` | `1.282 ms` | **`1.294 ms`** (`A=1.496`) | **`1.156× (+13.5%)`** | **`1.129×`** | `79.6 TF` | `0.259 → 0.291 ms` |
| `rs_nt` | `4096³` | `equal` | `1.494 ms` | `1.468 ms` | `1.290 ms` | **`1.304 ms`** (`A=1.655`) | **`1.269× (+21.2%)`** | **`1.146×`** | `79.0 TF` | `0.335 → 0.234 ms` |
| `rs_nn` | `8192³` | `equal` | `6.055 ms` | `5.200 ms` | `4.874 ms` | **`4.809 ms`** (`A=6.059`) | **`1.260× (+20.6%)`** | **`1.259×`** | `171.5 TF` | `0.588 → 0.307 ms` (`1.9×`) |
| `rs_nn` | `8192³` | `ragged` | `6.405 ms` | `5.217 ms` | `4.811 ms` | **`4.824 ms`** (`A=6.368`) | **`1.320× (+24.2%)`** | **`1.328×`** | `170.9 TF` | `0.664 → 0.288 ms` (`2.3×`) |
| `rs_nt` | `8192³` | `equal` | `6.486 ms` | `6.066 ms` | `5.463 ms` | **`5.442 ms`** (`A=6.526`) | **`1.199× (+16.6%)`** | **`1.192×`** | `151.5 TF` | `0.803 → 0.268 ms` (`3.0×`) |
| `rs_nt` | `8192³` | `ragged` | `7.326 ms` | `~6.21 ms` | `5.437 ms` | **`5.472 ms`** (`A=6.857`) | **`1.253× (+20.2%)`** | **`1.339×`** | `150.7 TF` | `0.772 → 0.272 ms` (`2.8×`) |
| **`rs_nn`** | **`16K×7168×16K`** *(DeepSeek-V3)* | `equal` | `22.658 ms` | `12.412 ms` | `12.006 ms` | **`12.082 ms`** (`A=22.703`) | **`1.879× (+46.8%)`** | **`1.875×`** | **`238.9 TF`** | `1.789 → 0.284 ms` (`6.3×`) |
| **`rs_nt`** | **`16K×7168×16K`** *(DeepSeek-V3)* | `equal` | `22.935 ms` | `13.647 ms` | `13.087 ms` | **`13.100 ms`** (`A=22.910`) | **`1.749× (+42.8%)`** | **`1.751×`** | **`220.3 TF`** | `1.419 → 0.342 ms` (`4.1×`) |
| `rs_nn` | `16384³` | `equal` | `28.609 ms` | `25.739 ms` | `24.964 ms` | **`25.128 ms`** (`A=28.694`) | **`1.142× (+12.4%)`** | **`1.139×`** | **`262.5 TF`** | `0.769 → 0.273 ms` (`2.8×`) |
| `rs_nn` | `16384³` | `ragged` | `28.176 ms` | `25.641 ms` | `24.995 ms` | **`25.053 ms`** (`A=28.334`) | **`1.131× (+11.6%)`** | **`1.125×`** | **`263.3 TF`** | `0.921 → 0.324 ms` (`2.8×`) |
| `rs_nt` | `16384³` | `equal` | `30.822 ms` | `28.232 ms` | `27.110 ms` | **`27.287 ms`** (`A=31.655`) | **`1.160× (+13.8%)`** | **`1.130×`** | **`241.8 TF`** | `0.809 → 0.345 ms` (`2.3×`) |
| `rs_nt` | `16384³` | `ragged` | `31.132 ms` | `28.181 ms` | `27.071 ms` | **`27.178 ms`** (`A=31.015`) | **`1.141× (+12.4%)`** | **`1.145×`** | **`242.7 TF`** | `0.684 → 0.312 ms` (`2.2×`) |
| **`rs_nn`** | **`32768³`** | `equal` | `206.444 ms` | `175.955 ms` | `172.885 ms` | **`162.475 ms`** (`A=207.318`) | **`1.276× (+21.6%)`** | **`1.271×`** | **`324.8 TF`** | `1.353 → 0.452 ms` (`3.0×`) |
| **`rs_nt`** | **`32768³`** | `equal` | `209.045 ms` | `176.028 ms` | `175.085 ms` | **`170.984 ms`** (`A=211.343`) | **`1.236× (+19.1%)`** | **`1.223×`** | **`308.7 TF`** | `1.569 → 0.574 ms` (`2.7×`) |
| *`rs_nn` 冷元数据* | `16384³` | `CACHE=0` | `29.546 ms` | `~26.7 ms` | `26.007 ms` | **`26.170 ms`** (`A=30.071`) | **`1.149× (+13.0%)`** | **`1.129×`** | `252.1 TF` | `1.604 → 1.171 ms` (`1.4×`) |
| *`rs_nn` 冷元数据* | `32768³` | `CACHE=0` | `207.740 ms` | `~180.5 ms` | `175.042 ms` | **`164.086 ms`** (`A=208.735`) | **`1.272× (+21.4%)`** | **`1.266×`** | **`321.6 TF`** | `2.849 → 2.006 ms` (`1.4×`) |

**核心亮点**：
1. **16/16 全矩阵一致显著加速，零回归**：覆盖 `4K`、`8K`、`16K×7168`（DeepSeek-V3 隐藏维）、`16K`、`32K` 的 `rs_nn`/`rs_nt` 及 `equal`/`ragged` 与动态路由冷元数据（`METADATA_CACHE=0`）。
2. **`32K rs_nn` 端到端冲上 `324.8 TFLOPS`（单卡稠密 hipBLASLt `331.6 TF` 的 `98.0%`！）**：包含输入重排（`pack`）、64 专家分组 GEMM、`12.88 GB` Top-K=6 加权归约、`2.15 GB` 跨 8 卡 All-to-All P2P、8 卡求和与全局 IPC Barrier 在内，端到端耗时从基线 `207.3 ms` 压至 **`162.475 ms`（`1.276×`，较 Stage 2 再猛降 `-10.41 ms`！）**；动态路由冷元数据下仍达 **`321.6 TFLOPS`（`164.086 ms`，仅比缓存态高 `+1.61 ms` / `+1.0%`）**。
3. **`32K rs_nt` 突破 `308.7 TFLOPS`**：`175.085 → 170.984 ms`（较 Stage 2 再降 `-4.10 ms`，同批 ABBA **`1.236×`**）。
4. **DeepSeek-V3 隐藏维 `N=7168` 提速 `1.75×–1.88×`**，**Host 发射开销压缩 `2×–6×`**（缓存态全部压至 `0.23–0.57 ms`）。

---

## 2. Stage 1：系统调度、CU 分区、向量化通信与冷元数据（Commit `80d43b6`）

涉及文件：`src/primitive/hygon/moe/moe_reduce_rs.cpp`、`src/primitive/hygon/moe/kernels/moe_reduce_rs_kernels.hip`、`src/primitive/hygon/moe/kernels/ag_group_gemm_ck.hip`。

### 2.1 修复 `make_chunk_config()` 退化陷阱并放开 32K 硬件等待路径
- PR #71 基线中 `N ∈ (4096, 8192)` 落入默认 `c256` 分支（如 DeepSeek-V3 `N=7168` 拆成 `g28` 组，彻底丧失 WGM8 L2 复用），而 `N=32768` 因硬编码 `n_dim <= 16384` 关闭了 `hardware_wait` 与 `wave64_512`，退化为单个常驻自旋 `scatter` 核霸占 `24/80` CU 空转 `~200 ms`。
- 统一按 `gfx936` L2 复用粒度对齐 N-chunk 目标（Stage 3 最终简化为 `N >= 16384` 统一 `c2048`、`N >= 4096` 统一 `c1024`），并放开 `a2a_hardware_wait_enabled_` 与 `wave64_512` 至 `N <= 32768, num_groups <= 32`，修复 `FTRAIN_MOE_RS_A2A_HARDWARE_WAIT` 环境变量被忽略的问题。

### 2.2 修正 `CU_PARTITION` + Deferred Full-GPU Sum + Fast 80-CU Tail Scatter
- 将 `a2a_signal_sum` 从 GEMM 期间并发推迟至 `gemm_done_event_` 之后以 **全卡 80 CU 单次发射**（`FTRAIN_MOE_RS_A2A_DEFERRED_FULL_SUM=1`，`320` blocks）；修复 `CU_PARTITION` 使 `gemm_stream_` 独占 `76` 连续 CU、`a2a_scatter_stream_` 独占前 `4` 连续 CU（`cu 0..3`，`COMM_CU_COUNT=4` 经扫参证实为全局极小值），而 **`reduce_stream_` 保持全卡 `80` CU 无掩码高优先级**。
- 引入 **Fast 80-CU Final-Group Tail Scatter（`FTRAIN_MOE_RS_A2A_FAST_TAIL_SCATTER=1`，`160` blocks）**：最后一组在 `gemm_done_event_` 后转交 `reduce_stream_` 80 CU 满速发射，将 `hipStreamWaitValue32` 从 `128–256` 次砍至 `16` 次（Host 发射压缩 `2×–6×`）；将信号计数 `hipMemsetAsync` 提前至 `gemm_stream_` 的 `flags_reset_event_` 之前。

### 2.3 128-bit 向量化非临时（NT）Scatter / Sum 与并行冷元数据
- `a2a_signal_scatter_one_group_*_opt_kernel`（`SCATTER_OPT=3`，覆盖 `equal` 与 `ragged`）：Peer 轮转 1-to-1 双射 `(p_step + rank + 1) & 7` + 外提 `scales[6]`（`global_load_dwordx3`）+ `u32x4_vec_t` 非临时访存（`llvm-objdump` 实证 `6× global_load_dwordx4 glc slc + 1× global_store_dwordx4 glc slc`）。
- 修复 `sum_a2a_source_wave64_512x_kernel` 中 `ValuePack8<T>` 结构体赋值被 Clang 退化为标量 16-bit 访存的问题，全部改为 `u32x4_vec_t`（`8× global_load_dwordx4 + 1× global_store_dwordx4`）并调优 `FULL_SUM_BLOCKS=320`（单卡实测 `959–1032 GB/s`）。
- 移植 256 线程并行版 `build_expert_rank_offsets_kernel` / `build_expert_rank_tile_descriptors_kernel` 至 `ag_group_gemm_ck.hip`，压低 `METADATA_CACHE=0` 动态路由开销。

---

## 3. Stage 2：零屏障 Wave-Local LDS `dwordx4` 汇编尾段重构（Commit `d0407de`）

涉及文件：`src/primitive/hygon/moe/asm/gfx936/ftrain_moe_rs_nn.s`、`src/primitive/hygon/moe/asm/gfx936/ftrain_moe_rs_nt.s`。

- 经单卡 `nn_nostore` 尾段删除上限测试，K-loop 本身在 `32K` 已达 **`402.6 TFLOPS`（理论峰值 `84.2%`）**，而原 128 条/wave 标量 `short` 尾段占了 `13%–45%` 耗时。
- 利用 K-loop 结束后释放的 `64 KB` LDS 为 8 个计算 wave 各划 `8 KB` 私有缓冲，实现 **零屏障 Wave-Local 合并 `dwordx4` 写回**：
  - `ftrain_moe_rs_nn.s`（`nn_wloc`，`16 × 288 B = 4,608 B/wave`，0 bank 冲突，16 条 `dwordx4`/wave）
  - `ftrain_moe_rs_nt.s`（`nt_vec_hyb`，保留 `768t DepthU=64` 高 L2 命中 K-loop，计算 wave 0..7 按 4 轮 × `8 × 544 B = 4,352 B/wave`，32-lane 半波写出完整 512B = 4 条缓存行，`0.00%` LDS 冲突）
- 单卡纯 GEMM 推至 `362.5 TFLOPS`（`rs_nn c1k`，`VALUBusy=82.6%, L2Hit=73.3%, MemStall=3.9%`）与 `358.6 TFLOPS`（`rs_nt c2k`，`VALUBusy=84.3%, L2Hit=82.3%, LDSBankConflict=0.00%, MemStall=3.78%`），全输出 `diff = 0`。

---

## 4. Stage 3：私有 `gemm_output_` Chunk-Major 连续布局重构与混合缓存策略（Commit `5915640`）

涉及文件：`moe_fc2_gemm.h`、`moe_fc2_gemm.hip`、`moe_reduce_rs_kernels.h`、`moe_reduce_rs_kernels.hip`、`moe_reduce_rs.cpp`、`ftrain_moe_rs_nn.s`、`ftrain_moe_rs_nt.s`。

### 4.1 三层极限诊断暴露的隐蔽瓶颈
按 HCU 算子三层极限算账（$T_{\text{theory}} \le T_{\text{split}} \le T_{\text{full}} \le T_{\text{meas}}$），Stage 2 在 `32K` 仍暴露两大瓶颈：
1. **私有中间张量 `gemm_output_` `[M*topk, N]` 的 `64 KiB` 跨度与 `> 4 GB` 退化**：`32K` 下总大小 `12.88 GB > 4 GB` 且行跨度正好为 `65,536 B`（2 的幂次通道冲突），单卡尾段写带宽跌至 `889 GB/s`（`16K` 为 `1,125 GB/s`），且迫使 `32K rs_nn` 放弃 L2 复用更好的 `c2048` 改用 `c1024`。
2. **并发 `scatter` 跨 `12.88 GB` 的 `64 KiB` 跨步读**：每 token 读 `topk=6` 行跨越 `384 KiB`，与 GEMM 在 HBM 通道上剧烈争用。
3. **顺带发现并修复原 `ftrain_moe_rs_nn.s` 的隐蔽寄存器复写**：原代码第 1288 行 `sgprStructBit1` 复用 `s77`，在进入尾段前把 `group_major` 覆写为 `17 + sgprStructBit`。

### 4.2 零额外显存 Chunk-Major 改造与单卡/8 卡实证
- **零额外显存分块连续布局**：在不改任何外部接口、不增加 1 字节显存的前提下，将私有 `gemm_output_` 改为按 N-chunk 切片存储 `[num_groups, M*topk, this_chunk_size_n]`（第 `g` 组起始偏移 `group_start_n * output_rows`，支持任意 `N` 含尾组非整除情形，可通过 `FTRAIN_MOE_RS_CHUNK_MAJOR_OUTPUT=0/1` 切换）：
  - 每组切片缩小至 **`402 MB`（`c1024`）/ `805 MB`（`c2048`）`<< 4 GB`**，行跨度从 `64 KiB` 降至 `2–4 KiB`；
  - `scatter` 读单个 N-chunk 变为 **100% 物理连续内存**，同 token 的 6 个专家行紧邻在同一 `12–24 KiB` 区间内（同 TLB 页、同 HBM Row Buffer）。
- **`s77` 重载与混合 `buffer_store_dwordx4` 缓存策略（bit 3 = `no-slc`）**：
  - 在 `ftrain_moe_rs_nn.s` 尾段入口从 `kernarg+0x54` 重载 `s77`，并为 `rs_nn` 和 `rs_nt` 统一提供 `buffer_store_dwordx4` 无 `slc` 路径（bit 3）：
  - **单卡 GPU 7 纯 GEMM 实测（`diff = 0`）**：`32K rs_nn c2048` 从 `149.08 ms` 直降至 **`139.87 ms`（`377.3 TFLOPS` = hipBLASLt `113.8%` / 理论峰值 `79.0%`！`-6.2% / -9.21 ms`）**，`32K rs_nt c2048` 达 **`144.14 ms`（`366.2 TFLOPS`）**。
  - **8 卡并发规律实证**：小/中形状（`rs_nn N < 16384`、`rs_nt <= 4 GB`）开启 `buffer_store slc` 最优（保护 L2 权重）；大形状 8 卡并发期（`rs_nn N >= 16384`、`rs_nt > 4 GB`）关闭 `slc` 改用 **`buffer_store` 无 `slc`**（避免 `slc` 写穿直击已饱和的 HBM 控制器）反快 **`-5.82 ms`（`168.62 → 162.80 ms`）**，叠加 32-bit `buffer_store` 寻址再省 `-0.63 ms` → 最终锁定 **`162.475 ms`（`324.8 TFLOPS` = 单卡稠密 hipBLASLt `98.0%`！）** 与 **`170.984 ms`（`308.7 TFLOPS`）**。

---

## 5. 证伪实验账本（Honest Falsification Ledger）

以下方案均经代码实测或严格硬件屋顶线证伪并已彻底回退/剔除，避免后续重复踩坑：

| 实验编号 | 尝试方向 | 正确性 | 实测结果与根因证伪 | 处理决定 |
| --- | --- | --- | --- | --- |
| **RS-F1** | **SE 交错式 CU 分区（`CU_STRIPED=1`）** | PASS | `16K` 退化 `+2.34 ms`（`29.46` vs 连续 `27.12 ms`）；跨 4 个 SE 切通信 CU 污染了全部 4 个 SE 的调度与共享资源 | 保持默认连续 `cu 0..3` |
| **RS-F2** | **`fc2_pack_input_tiles_kernel` 重写（NT / 行并行）** | PASS | v1 退化 `+1.18 / +3.05 ms`（16K/32K），v2 仍退化 `+0.458 ms` @ 32K；原 `fc2_pack_input_kernel` 已达 `1,178 GB/s`（峰值 `88%`） | 回退 `moe_fc2_gemm.hip` |
| **RS-F3** | **`ftrain_moe_rs_nt.s` 改为 512t `2×4` `DepthU=16`（`nt_512`）** | `diff=0` | 跌至 `220–250 TF`（远落后于 `nt_vec_hyb` 的 `307–366 TF`）；`[E, N, K]` 权重在 `DepthU=16` 下每行仅取 `32 B`（1/4 缓存行），而 `DepthU=64` 恰好满取 `128 B` 整缓存行 | 放弃，保留 `768t DepthU=64` |
| **RS-F4** | **跨 Wave `s_barrier` 尾段 / 2-Pass XOR DPP 尾段 / 1-Row SRD 尾段** | `diff=0`（除 2p XOR） | 跨 Wave 8 次 `s_barrier` 在 `32K` 退化 `+5.3 ms`；1-Row SRD 因 `s_load_dword glc` 与 SRD 写停顿退化 `+0.6..+10 ms`；批量 8× 连续 `short/dword` 塞爆 VMEM 队列退化 `+2..+3 ms` | 采用零屏障 Wave-Local 8KB LDS |
| **RS-F5** | **32K 8 卡并发下对 `rs_nn` / `rs_nt` 尾段开启 `slc`** | `diff=0` | `32K rs_nn CM c2048` 开 `slc` 退化 `+5.82 ms`（`162.8 → 168.6 ms`），`32K rs_nt CM c2048` 开 `slc` 退化 `+10.7 ms`（`170.6 → 181.3 ms`）；并发 scatter 读饱和 HBM 时写穿停顿严重 | 混合策略：小中形 `buffer_store slc`，大形 `buffer_store` 无 `slc` |
| **RS-F6** | **直接索引 Gather 消除 Pack（`nn_dgather`，Exp RS-2.3）** | `diff=0`（1.61B 元素） | **`16K` 慢 `3.86×`（`20.06 → 80.29 ms`），`32K` 慢 `4.81×`（`145.19 → 711.36 ms`）**；随机行访问引发严重 TLB page-walk 抖动 | 彻底证伪并移除 |
| **RS-F7** | **尾段融合 FP32 原子归约（`topk_stage`，Exp RS-2.4）** | 屋顶线证伪 | `6 × M × N` 次 `global_atomic_add_f32` 落在 `1.07–4.29 GB >> 8 MB L2` 上，产生 `24 B/elem` 原子 RMW 流量（约 `~4×` HBM 成本） | 证伪，维持无原子写回 |
| **RS-F8** | **Chunk-Major 行尾部额外 Padding（`pad=64 / 128`）与 `c4096`** | `diff=0` | 单卡 12/12 场景 `pad=0` 全面快于 `pad=64/128`；`32K c4096` 因尾组过大与组数过少导致 8 卡退化至 `198.6 / 179.8 ms` | 保持 `pad=0`（零额外显存）与 `c2048` |

---

## 6. 构建、测试与复现命令

```bash
# 1. 配置与构建（gfx936 + DTK）
source /opt/dtk/env.sh
cmake -S . -B /tmp/ft_rs_cand -G Ninja \
  -DFTRAIN_PLATFORM_HYGON_HIP=ON \
  -DFTRAIN_HYGON_HIP_ARCHS=gfx936 \
  -DFTRAIN_ENABLE_MOE=ON \
  -DFTRAIN_BUILD_TORCH_BINDINGS=OFF \
  -DFTRAIN_BUILD_BENCHMARKS=OFF \
  -DFTRAIN_BUILD_TESTS=ON \
  -DCMAKE_PREFIX_PATH=/opt/dtk \
  -DCMAKE_HIP_COMPILER=/opt/dtk/llvm/bin/clang++ \
  -DDTKROOT=/opt/dtk
cmake --build /tmp/ft_rs_cand -j16 --target flash_train ftrain_moe_perf ftrain_test ftrain_moe_environment_test

# 2. 全量 13/13 MoE 单元测试与 8 卡数值回归（AG + RS）
ctest --test-dir /tmp/ft_rs_cand -R '^ftrain_moe_(launcher|environment|no_torch|numerics_)' --output-on-failure

# 3. 8 卡空闲 ABBA 对比（零环境变量，对比冻结 PR #71 基线）
python3 tests/moe/run_perf_ab.py \
  --binary /tmp/ft_rs_cand/bin/ftrain_moe_perf \
  --baseline /tmp/ft_rs_frozen/lib/libflash_train.so \
  --candidate /tmp/ft_rs_cand/lib/libflash_train.so \
  --routes rs_nn,rs_nt \
  --output /tmp/moe-perf-rs-ab
```
