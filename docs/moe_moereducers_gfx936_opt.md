# MoEReduceRS (`rs_nn` / `rs_nt`) `gfx936` 两阶段优化说明与实测报告

- **优化基线**：`HYGON-AI/flash-train` 分支 `zhipu`（commit `c6a7e15`，包含已合入 PR #71 `79cf529 feat(ag/rs): moe gemm overlap`）
- **优化分支**：[`LearnMF/flash-train@feat/moereducers-gfx936-opt`](https://github.com/LearnMF/flash-train/tree/feat/moereducers-gfx936-opt)
  - Commit 1（`80d43b6`）：Stage 1 系统调度、CU 分区、128-bit 非临时 Scatter/Sum 向量化与并行冷元数据
  - Commit 2（`d0407de`）：Stage 2 零屏障 Wave-Local LDS `dwordx4` 汇编尾段重构（`ftrain_moe_rs_nn.s`、`ftrain_moe_rs_nt.s`）
- **实测平台**：`bw52` — 8× Hygon BW1000 64G（`gfx936`，80 CUs @ `1500 MHz`，4 SE，BF16 理论峰值 `477.9 TFLOPS`，hipBLASLt 实测上限 `331.6 TFLOPS`，HBM `1.339 TB/s`，L2 `8 MB`，LDS `64 KB/CU`，8 卡 HSW P2P `126.6–141.5 GB/s`），DTK `26.04.0-0`
- **精度与回归门禁**：
  - **纯 BF16 数值等价**：无 FP8 / 低精度近似；两条汇编尾段重构在单卡全输出（`402,653,184` 元素）上达到 **`diff = 0`、`max_abs = 0`（逐比特一致）**。
  - **全量 CTest 通过**：`13/13` MoE 测试 `100% PASS`（`37.16 s`），覆盖 `ftrain_moe_launcher`、`ftrain_moe_environment`、`ftrain_moe_no_torch`、全部 8 条 AG 多卡数值回归测试以及 `ftrain_moe_numerics_rs_nn` / `ftrain_moe_numerics_rs_nt`。
  - **严格空闲 8 卡 ABBA 对照**：冻结基线 `/tmp/ft_rs_frozen/lib/libflash_train.so.0.1.0`（`SHA256 = cad6ab28e9753dc5eeb852f6d08978ef34990841097cfb90d44a5564a693c268`） vs 最终候选库（`SHA256 = 96167df0259de308616c7c78635f45f1a494449ca616203be65643953e08c63e`），默认 **零环境变量覆盖**，全部 16 组压测 `passed=true, nonfinite=0`，`max_abs` 与 PR #71 完全一致（`3.05e-05` @ 4K、`6.10e-05` @ 8K/16K、`1.22e-04` @ 32K）。

---

## 1. 总览：两阶段演进与最终 8 卡零环境变量 ABBA 矩阵

全部数据在 8 卡完全空闲（`hy-smi` 计算占用 `0%`）下，采用严格 `A1-B1-B2-A2` 交替 ABBA 采集（`E=64, topk=6, TP=8, BF16`），以每次迭代 8 卡最慢 rank 构成关键路径耗时中位数 `crit_med`。

| Route | Shape (`M×N×K`) | Mode | **初始 PR #71 基线** | Stage 1（系统/调度/通信） | **最终 Stage 1+2 (`B` / 同批 `A`)** | **同批 ABBA 加速比** | **相对初始基线提升** | 最终端到端算力 | Host Enq (`A → B`) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rs_nn` | `4096³` | `equal` | `1.461 ms` | `1.379 ms` | **`1.282 ms`** (`A=1.484`) | **`1.158× (+13.6%)`** | **`1.140× (-12.3%)`** | `80.4 TF` | `0.293 → 0.271 ms` |
| `rs_nt` | `4096³` | `equal` | `1.494 ms` | `1.468 ms` | **`1.290 ms`** (`A=1.520`) | **`1.178× (+15.1%)`** | **`1.158× (-13.7%)`** | `79.9 TF` | `0.273 → 0.228 ms` |
| `rs_nn` | `8192³` | `equal` | `6.055 ms` | `5.200 ms` | **`4.874 ms`** (`A=5.929`) | **`1.217× (+17.8%)`** | **`1.242× (-19.5%)`** | `169.2 TF` | `0.657 → 0.296 ms` (`2.2×`) |
| `rs_nn` | `8192³` | `ragged` | `6.405 ms` | `5.217 ms` | **`4.811 ms`** (`A=6.708`) | **`1.394× (+28.3%)`** | **`1.331× (-24.9%)`** | `171.4 TF` | `0.956 → 0.316 ms` (`3.0×`) |
| `rs_nt` | `8192³` | `equal` | `6.486 ms` | `6.066 ms` | **`5.463 ms`** (`A=6.744`) | **`1.234× (+19.0%)`** | **`1.187× (-15.8%)`** | `151.0 TF` | `0.815 → 0.274 ms` (`3.0×`) |
| `rs_nt` | `8192³` | `ragged` | `7.326 ms` | `~6.21 ms` | **`5.437 ms`** (`A=6.878`) | **`1.265× (+21.0%)`** | **`1.347× (-25.8%)`** | `151.7 TF` | `0.723 → 0.277 ms` (`2.6×`) |
| **`rs_nn`** | **`16K×7168×16K`** *(DeepSeek-V3)* | `equal` | `22.658 ms` | `12.412 ms` | **`12.006 ms`** (`A=22.659`) | **`1.887× (+47.0%)`** | **`1.887× (-47.0%)`** | **`240.4 TF`** | `1.750 → 0.292 ms` (`6.0×`) |
| **`rs_nt`** | **`16K×7168×16K`** *(DeepSeek-V3)* | `equal` | `22.935 ms` | `13.647 ms` | **`13.087 ms`** (`A=22.796`) | **`1.742× (+42.6%)`** | **`1.752× (-42.9%)`** | **`220.5 TF`** | `1.165 → 0.328 ms` (`3.6×`) |
| `rs_nn` | `16384³` | `equal` | `28.609 ms` | `25.739 ms` | **`24.964 ms`** (`A=28.495`) | **`1.141× (+12.4%)`** | **`1.146× (-12.7%)`** | **`264.3 TF`** | `0.838 → 0.324 ms` (`2.6×`) |
| `rs_nn` | `16384³` | `ragged` | `28.176 ms` | `25.641 ms` | **`24.995 ms`** (`A=28.441`) | **`1.138× (+12.1%)`** | **`1.127× (-11.3%)`** | **`263.9 TF`** | `0.736 → 0.327 ms` (`2.3×`) |
| `rs_nt` | `16384³` | `equal` | `30.822 ms` | `28.232 ms` | **`27.110 ms`** (`A=30.700`) | **`1.132× (+11.7%)`** | **`1.137× (-12.0%)`** | **`243.3 TF`** | `0.759 → 0.290 ms` (`2.6×`) |
| `rs_nt` | `16384³` | `ragged` | `31.132 ms` | `28.181 ms` | **`27.071 ms`** (`A=31.949`) | **`1.180× (+15.3%)`** | **`1.150× (-13.0%)`** | **`243.7 TF`** | `0.659 → 0.351 ms` (`1.9×`) |
| **`rs_nn`** | **`32768³`** | `equal` | `206.444 ms` | `175.955 ms` | **`172.885 ms`** (`A=206.739`) | **`1.196× (+16.4%)`** | **`1.194× (-16.3%)`** | **`305.3 TF`** | `1.126 → 0.515 ms` (`2.2×`) |
| **`rs_nt`** | **`32768³`** | `equal` | `209.045 ms` | `176.028 ms` | **`175.085 ms`** (`A=209.468`) | **`1.196× (+16.4%)`** | **`1.194× (-16.2%)`** | **`301.4 TF`** | `1.240 → 0.396 ms` (`3.1×`) |
| *`rs_nn` 冷元数据* | `16384³` | `CACHE=0` | `29.546 ms` | `~26.7 ms` | **`26.007 ms`** (`A=29.487`) | **`1.134× (+11.8%)`** | **`1.136× (-12.0%)`** | `253.7 TF` | `1.600 → 1.143 ms` (`1.4×`) |
| *`rs_nn` 冷元数据* | `32768³` | `CACHE=0` | `207.740 ms` | `~180.5 ms` | **`175.042 ms`** (`A=208.613`) | **`1.192× (+16.1%)`** | **`1.187× (-15.7%)`** | **`301.5 TF`** | `2.876 → 2.067 ms` (`1.4×`) |

**核心亮点**：
1. **16/16 全矩阵一致显著加速，零回归**：覆盖 `4K`、`8K`、`16K×7168`（DeepSeek-V3 隐藏维）、`16K`、`32K` 的 `rs_nn`/`rs_nt` 及 `equal`/`ragged` 与动态路由冷元数据（`METADATA_CACHE=0`）。
2. **`32K` 端到端突破 `305 TFLOPS`**：包含输入重排（`pack`）、64 专家分组 GEMM、`12.88 GB` Top-K=6 加权归约、`2.15 GB` 跨 8 卡 All-to-All P2P、8 卡求和与全局 IPC Barrier 在内，端到端等效算力达到 **`305.3 TFLOPS`（`rs_nn`）** 与 **`301.4 TFLOPS`（`rs_nt`）**，即单卡稠密 hipBLASLt 上限（`331.6 TF`）的 **`92.1%` / `90.9%`**；动态路由冷元数据下仍保持 **`301.5 TFLOPS`**（仅比缓存态多 `2.16 ms` / `+1.2%`）。
3. **DeepSeek-V3 隐藏维 `N=7168` 提速 `1.74×–1.89×`**：根治原 `make_chunk_config()` 掉入 `c256 (g28)` 退化陷阱，并叠加微内核与通算调度红利。
4. **Host 发射开销压缩 `2×–6×`**：全部缓存态用例的 Host Enqueue 压至 **`0.23–0.52 ms`**。

---

## 2. Stage 1：系统调度、CU 分区、向量化通信与冷元数据（Commit `80d43b6`）

涉及文件：`src/primitive/hygon/moe/moe_reduce_rs.cpp`、`src/primitive/hygon/moe/kernels/moe_reduce_rs_kernels.hip`、`src/primitive/hygon/moe/kernels/ag_group_gemm_ck.hip`。

### 2.1 修复 `make_chunk_config()` 退化陷阱并对齐 `gfx936` L2 复用粒度
- **问题定位**：PR #71 基线中 `N ∈ (4096, 8192)` 落入默认 `c256` 分支（如 DeepSeek-V3 `N=7168` 拆成 `g28` 组，每组仅 1 个 N-tile，彻底丧失 WGM8 L2 复用并触发 28 轮 scatter/sum），`N=8192` 拆成 `c512 (g16)`，而 `N=32768` 因硬编码 `n_dim <= 16384` 关闭了 `hardware_wait` 与 `wave64_512` 路径，退化为单个常驻自旋 `scatter` 核白白霸占 `24/80` CU 空转 `~200 ms`。
- **优化手段**：
  - 将 N-chunk 目标统一对齐至 `1024/2048`（`16K` 与 `32K rs_nt` 取 `c2048`；`8K`、`16K×7168` 与 `32K rs_nn` 取 `c1024`）。
  - 放开 `a2a_hardware_wait_enabled_` 与 `wave64_512` 路径至 `N <= 32768, num_groups <= 32`，并修复 `moe_route_owns_a2a()` 下忽略 `FTRAIN_MOE_RS_A2A_HARDWARE_WAIT` 环境变量的问题。

### 2.2 修正 `CU_PARTITION` 与消除负重叠：Deferred Full-GPU Sum + Fast 80-CU Tail Scatter
- **关键机制发现**：
  - 原 `a2a_signal_sum` 在 GEMM 期间每组并发启动（占用 CU 并争抢 HBM），反拖慢 GEMM `+2.5 ms`；而将其延后到 `gemm_done_event_` 之后以 **全卡 80 CU 单次发射**（`FTRAIN_MOE_RS_A2A_DEFERRED_FULL_SUM=1`，`sum_blocks=320`），`16K` 仅需 `0.62 ms`、`32K` 仅需 `2.52 ms`。
  - 原 `CU_PARTITION` 将 `reduce_stream_` 与 `a2a_scatter_stream_` 绑定到同一小 CU 掩码，导致推迟后的 `sum` 被锁死在极少数 CU 上。修复为：**`gemm_stream_` 分得 `76` 连续 CU、`a2a_scatter_stream_` 独占前 `4` 连续 CU（`cu 0..3`，隔离在单个 SE 内避免污染全部 4 个 SE），而 `reduce_stream_` 保持全卡 `80` CU 无掩码高优先级**。
  - **Stage 1B 细扫证实 `COMM_CU_COUNT=4` 是 `gfx936` 精确全局极小值**（`32K rs_nn`：`c1=403 ms`、`c2=232 ms`、`c3=270 ms`、**`c4=171.5 ms`**、`c6=173.4 ms`、`c8=174.6 ms`、`cu0=182.2 ms`）。
  - **Fast 80-CU Final-Group Tail Scatter（`FTRAIN_MOE_RS_A2A_FAST_TAIL_SCATTER=1`）**：前 `num_groups-1` 组在 `a2a_scatter_stream_`（4 CU）上与 GEMM 异步重叠，最后一组在 `gemm_done_event_` 后转交全卡 80 CU `reduce_stream_` 以 **`160` blocks** 满速发射（从 `72` 提到 `160` 立降 `32K rs_nt` `-4.54 ms`！），并将每步 `hipStreamWaitValue32` 从 `128–256` 次砍到仅 `16` 次（Host 发射时间直降 `2×–6×`）。
  - 将信号计数 `hipMemsetAsync` 提前到 `gemm_stream_` 的 `flags_reset_event_` 之前，彻底消除跨流竞态。

### 2.3 128-bit 向量化与非临时（NT）Scatter / Sum 核函数
- **Scatter 优化（`FTRAIN_MOE_RS_A2A_SCATTER_OPT=3`，覆盖 `equal` 与 `ragged`）**：
  - **Peer 轮转 1-to-1 双射** `(p_step + rank + 1) & 7`：消除 8 卡同时写同一目标卡的 HSW incast 拥塞，并在 `ragged` 路径中彻底消除逐 token 前缀二分与 `readfirstlane`。
  - **外提 `scales[6]`**：6 个 BF16 权重在 subtile 循环外一次性用 `global_load_dwordx3` 载入寄存器。
  - **真 128-bit 非临时访存**：通过 `u32x4_vec_t` 调用 `__builtin_nontemporal_load` / `__builtin_nontemporal_store`，经 `llvm-objdump` 实证生成 `6× global_load_dwordx4 glc slc + 1× global_store_dwordx4 glc slc`，读写 `3.22/12.88 GB` `gemm_output_` 时直接绕过 `8 MB` L2，保护 GEMM 权重驻留。
- **Sum 向量化修复（`sum_a2a_source_wave64_512x_kernel`）**：
  - 发现 Clang 会将 `ValuePack8<__hip_bfloat16>` 结构体赋值退化为 8 条标量 16-bit 访存（64 次标量读 + 8 次标量写）；全部改为 `u32x4_vec_t` 强转，经 `llvm-objdump` 实证生成 `8× global_load_dwordx4 + 1× global_store_dwordx4`，并将默认 `FULL_SUM_BLOCKS` 调优至 `320`（单卡实测 `959–1032 GB/s`）。

### 2.4 并行化冷元数据核函数（动态路由训练）
- 将 256 线程并行版 `build_expert_rank_offsets_kernel` 与 `build_expert_rank_tile_descriptors_kernel` 移植至 `ag_group_gemm_ck.hip`，使 `METADATA_CACHE=0` 场景下 `16K` Host 耗时由 `1.600 → 1.143 ms`、`32K` 由 `2.876 → 2.067 ms`，`32K` 冷元数据端到端从 `208.6 → 175.0 ms`（`1.192×`）。

---

## 3. Stage 2：零屏障 Wave-Local LDS `dwordx4` 汇编尾段重构（Commit `d0407de`）

涉及文件：`src/primitive/hygon/moe/asm/gfx936/ftrain_moe_rs_nn.s`、`src/primitive/hygon/moe/asm/gfx936/ftrain_moe_rs_nt.s`。

### 3.1 删除上限（Deletion Ceiling）定位真正瓶颈
在孤立单卡（GPU 7）上对 `ftrain_moe_rs_nn.s` 做尾段写回删除测试（`nn_nostore`），暴露出惊人事实：
- **K-loop 本身已达硬件极限**：`nn_nostore` 在 `16K` 达 **`381.4 TFLOPS`（`17.295 ms`）**，在 `32K_c1k` 达 **`402.6 TFLOPS`（`131.084 ms`）**，即理论峰值 `477.9 TF` 的 **`84.2%`**！
- **真正拖累全尺寸的是标量 16-bit 尾段**：原 `ftrain_moe_rs_nn.s` 与 `ftrain_moe_rs_nt.s` 尾段每 wave 执行 **128 条独立标量 `buffer_store_short` / `global_store_short`**，每条还伴随 `s_and_saveexec_b64` 掩码切换与独立地址计算，在 `4K` 占总时长 **45%**、`8K` 占 **32%**、`16K×7168` 占 **22%**、`16K` 占 **19%**、`32K` 占 **13%–18%**！

### 3.2 零屏障 Wave-Local 8KB LDS 合并 `dwordx4` 写回设计
利用 K-loop 结束后释放的 `64 KB` LDS，将 8 个计算 wave 静态切分为互不重叠的 `8 KB/wave` 私有缓冲：
- **`ftrain_moe_rs_nn.s`（`nn_wloc`，512 线程 / 8 waves）**：
  - 每 wave 负责 `16` 行 × `128` 列（每行 `256 B`，LDS 步长补齐至 **`288 B`** 彻底消除 32-bank 冲突，`16 × 288 B = 4,608 B < 8,192 B`）。
  - K-loop 结束仅做 **1 次 `s_barrier`**，随后 4 轮写回 **零 `s_barrier`**（各 wave 异步错峰流式写回，避免跨 wave 同步气泡），每 wave 仅发 **16 条 128-bit `dwordx4` 合并存储**（指令数降 `8×`）。
- **`ftrain_moe_rs_nt.s`（`nt_vec_hyb`，768 线程 / 4 loader + 8 compute waves）**：
  - 完整保留原 `768t DepthU=64` 高 L2 命中 K-loop（loader waves 8..11 在进入尾段前已 `s_endpgm` 退出）。
  - 计算 wave `0..7` 各自独占 `8 KB` LDS，分 4 轮 × 8 行 × **`544 B`** 步长（`4,352 B < 8,192 B`，`0.00%` LDS bank 冲突），每 32-lane 半波用单条 `dwordx4` 合并写出完整 **`512 B`（4 条连续 128B 缓存行）**，全程 **零 `s_barrier`**。
- **混合缓存策略（实测规律）**：
  - `<= 4 GB` 输出（`4K / 8K / 16K×7168 / 16K`）：使用 `buffer_store_dwordx4 ... slc`，流式直写 HBM 保护 `8 MB` L2 权重缓存（`16K` 尾段实测写带宽 **`1,125 GB/s`** = 峰值 `84%`）。
  - `> 4 GB` 输出（`32K`，`12.88 GB`，`64 KB` 2 的幂次行跨度）：使用 **无 `slc` 的 `global_store_dwordx4`**，让 L2 吸收 64KB 通道突发写回，避免 `global_store ... slc` 带来的 `+8.6 ~ +11.5 ms` 退化。

### 3.3 单卡纯 GEMM 实测与 PMC 证据（GPU 7，`diff = 0 / 402,653,184, max_abs = 0`）

| Shape (`E=64, k=6`) | `rs_nn` 原版 → **`nn_wloc`** | `rs_nn` 提升 / 算力 | `rs_nt` 原版 → **`nt_vec_hyb`** | `rs_nt` 提升 / 算力 |
| --- | ---: | --- | ---: | --- |
| `4096³` | `0.836 → 0.653 ms` | **`-21.9%` (`1.280×`)** / `157.9 TF` | `0.883 → 0.710 ms` | **`-19.6%` (`1.244×`)** / `145.1 TF` |
| `8192³` | `3.894 → 3.373 ms` | **`-13.4%` (`1.154×`)** / `244.4 TF` | `4.181 → 3.688 ms` | **`-11.8%` (`1.134×`)** / `223.6 TF` |
| `16384×7168×16384` | `9.610 → 9.177 ms` | **`-4.5%`** / `314.5 TF` | `10.346 → 10.009 ms` | **`-3.3%`** / `288.4 TF` |
| `16384³` | `21.091 → 20.156 ms` | **`-4.4%`** / `327.3 TF` | `23.149 → 21.466 ms` | **`-7.3%` (`-1.68 ms`)** / `307.3 TF` |
| `32768³ (c1024)` | `148.869 → 145.577 ms` | **`-2.2%`** / **`362.5 TF`** *(min `144.5 ms`)* | `158.222 → 153.882 ms` | **`-2.7%`** / `343.0 TF` |
| `32768³ (c2048)` | `159.267 → 154.552 ms` | **`-3.0%`** / `341.5 TF` | `154.590 → 147.183 ms` | **`-4.8%`** / **`358.6 TF`** *(min `146.8 ms`)* |

- **32K PMC 实测**：
  - `nn_wloc`（`c1024`）：**`362.5 TFLOPS`（hipBLASLt `109.3%`）**，`VALUBusy = 82.6%`，`L2Hit = 73.3%`，`MemStall = 3.9%`。
  - `nt_vec_hyb`（`c2048`）：**`358.6 TFLOPS`（hipBLASLt `108.1%`）**，`VALUBusy = 84.3%`，`L2Hit = 82.3%`，`LDSBankConflict = 0.00%`，`MemStall = 3.78%`。

---

## 4. 证伪实验账本（Honest Falsification Ledger）

以下方案均经代码实测或严格硬件屋顶线证伪并已彻底回退/剔除，避免后续重复踩坑：

| 实验编号 | 尝试方向 | 正确性 | 实测结果与根因证伪 | 处理决定 |
| --- | --- | --- | --- | --- |
| **RS-F1** | **SE 交错式 CU 分区（`CU_STRIPED=1`）** | PASS | `16K` 退化 `+2.34 ms`（`29.46` vs 连续 `27.12 ms`）；跨 4 个 SE 切通信 CU 污染了全部 4 个 SE 的调度与共享资源 | 保持默认连续 `cu 0..3` |
| **RS-F2** | **`fc2_pack_input_tiles_kernel` 重写（NT / 行并行）** | PASS | v1 退化 `+1.18 / +3.05 ms`（16K/32K），v2 仍退化 `+0.458 ms` @ 32K；原 `fc2_pack_input_kernel` 已达 `1,178 GB/s`（峰值 `88%`） | 回退 `moe_fc2_gemm.hip` |
| **RS-F3** | **`ftrain_moe_rs_nt.s` 改为 512t `2×4` `DepthU=16`（`nt_512`）** | `diff=0` | 跌至 `220–250 TF`（远落后于 `nt_vec_hyb` 的 `307–359 TF`）；`[E, N, K]` 权重在 `DepthU=16` 下每行仅取 `32 B`（1/4 缓存行），而 `DepthU=64` 恰好满取 `128 B` 整缓存行 | 放弃，保留 `768t DepthU=64` |
| **RS-F4** | **跨 Wave `s_barrier` 尾段 / 2-Pass XOR DPP 尾段 / 1-Row SRD 尾段** | `diff=0`（除 2p XOR） | 跨 Wave 8 次 `s_barrier` 在 `32K` 退化 `+5.3 ms`；1-Row SRD 因 `s_load_dword glc` 与 SRD 写停顿退化 `+0.6..+10 ms`；批量 8× 连续 `short/dword` 塞爆 VMEM 队列退化 `+2..+3 ms` | 采用零屏障 Wave-Local 8KB LDS |
| **RS-F5** | **32K `>4GB global_store_dwordx4` 开启 `slc`** | `diff=0` | `nn_wloc` 退化 `+8.6 ms`（`145.6 → 154.2 ms`），`nt_vec_hyb` 退化 `+11.5 ms`（`147.5 → 159.0 ms`）；`64 KB` 2 的幂次跨度下 `global_store ... slc` 触发写穿停顿 | 混合策略：`<=4GB buffer_store slc`，`>4GB global_store` 无 `slc` |
| **RS-F6** | **直接索引 Gather 消除 Pack（`nn_dgather`，Exp RS-2.3）** | `diff=0`（1.61B 元素） | **`16K` 慢 `3.86×`（`20.06 → 80.29 ms`），`32K` 慢 `4.81×`（`145.19 → 711.36 ms`）**；随机行访问引发严重 TLB page-walk 抖动，证明 `fc2_pack_input_kernel`（`0.76 / 2.79 ms`）对 2MB TLB 局部性不可或缺 | 彻底证伪并移除 |
| **RS-F7** | **尾段融合 FP32 原子归约（`topk_stage`，Exp RS-2.4）** | 屋顶线证伪 | `6 × M × N` 次 `global_atomic_add_f32` 落在 `1.07–4.29 GB >> 8 MB L2` 上，产生 `24 B/elem` 原子 RMW 流量（约为 `nn_wloc` 12B 纯写回的 `~4×` HBM 成本，而 `nn_wloc` 已达 `1,125 GB/s`） | 证伪，维持无原子写回 |

---

## 5. 构建、测试与复现命令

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
