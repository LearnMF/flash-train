# AGGroupGemm（MoE 通信融合算子）gfx936 性能优化进展与手段详述

本文档系统记录 `flash-train` PR #37（`HYGON-AI/flash-train#37`，基线提交 `36a8fdb`）中 `AGGroupGemm` 算子在 **8× 海光 BW1000 64G（`gfx936`）** 上的完整三轮（Round 1 → Round 2 → Round 3）纯 BF16 性能优化进展、全系列优化手段、通算重叠量化分析，以及面向 `gfx936` 微架构的实机证伪与硬件规律总结。

- **对应分支**：`LearnMF/flash-train` → [`feat/aggroupgemm-gfx936-opt`](https://github.com/LearnMF/flash-train/tree/feat/aggroupgemm-gfx936-opt)
- **测试平台**：8× Hygon BW1000 64G（`gfx936`，80 CUs/HCU，`sclk` 锁定 `1500 MHz`，8 MB L2 / 32 TCCs，64 KB LDS/CU，HSW P2P 互联），DTK `26.04.0-0`
- **基线与精度约束**：
  - 严格对比未改动冻结基线 PR #37（`36a8fdb`，`libflash_train.so.0.1.0` `SHA256 = 8c0554e6...`）
  - **纯 BF16 通信与计算**（不引入 FP8 AllGather 等降精度通信）
  - 全链路训练安全（含 `backward_weight_async` 权重梯度反向路径），`ctest -R '^ftrain_moe_'` **12/12 全部通过**，全部路线 `passed=true, nonfinite=0`，`max_abs` 与 PR #37 逐位一致

---

## 1. 优化进展总览（Round 1 → Round 2 → Round 3）

### 1.1 三轮演进脉络

| 阶段 | 核心聚焦 | 代表性突破 |
|---|---|---|
| **Round 1** | 通信提交去阻塞 + 640t 合并加载内核 + 队列/轮询止血 | 异步持久化传输提交线程（Host Enqueue 降 `10×–23×`）、`B` 矩阵 4-lane 合并加载 + 零冲突 `ds_bpermute`、`16K ag_nt` 提速至 `1.21×`、`16K ag_nn` 提速至 `1.10×` |
| **Round 2** | 攻克 32K 性能悬崖 + 通信/计算双半程流水重叠 | **32K Split-K=2** 打破 64 KiB 步长与 16 MB > 8 MB L2 颠簸悬崖（纯 GEMM `1.69×`、L2 命中率 `51.7% → 81.9%`、HBM 读 `-127.9 GB`）；**流水线 Half-K AllGather** 原地零额外显存重排 + 两阶段通算重叠，**32K Ring 冲上 `1.51×`、32K A2A 冲上 `1.46×–1.48×`** |
| **Round 3** | 到达阶段分桶排布 + 动态路由冷元数据并行化 + 微内核硬件边界证伪 | 非 Split-K=2 路径默认开启到达阶段分桶排布（`ag_nn 8K` 冲至 **`1.103×` / 线速 89.1%**、`ag_nn 16K` 破 `39 ms`）；单线程元数据核函数并行化（真实动态路由冷构建仅增 `+2.87 ms`）；手写 4 代 `2×4` / Direct-to-LDS 汇编微内核并用 6 通道 PMC 锁定纯 BF16 `gfx936` 帕累托前沿 |

### 1.2 三轮逐轮性能演进（Baseline → Round 1 → Round 2 → Round 3 → 最佳提升）

下表完整呈现从冻结 PR #37 初始基线出发，经 Round 1 → Round 2 → Round 3 逐轮迭代的 GPU `crit_med` 演进（每轮括号内为该轮同批 ABBA 配对加速比，粗体为三轮中最低耗时）：

| Route | Shape (`M=N=K`) | Mode | **Baseline GPU 基线** (PR #37 初始) | Round 1 (`同批 vs PR#37`) | Round 2 (`同批 vs PR#37`) | Round 3 (`同批 vs PR#37`) | **最佳 vs Baseline 提升** (直接比 / 同批 ABBA 最佳) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `ag_nt_ring_chunk` | `16384³` | `equal` | `52.309 ms` | **`43.192 ms`** (`1.211×`) | `43.542 ms` (`1.197×`) | `43.566 ms` (`1.197×`) | **R1: `1.211×` (`-17.43%`)** / 同批 `1.211×` |
| `ag_nt_ring_chunk` | `16384³` | `ragged` | `52.025 ms` | `43.414 ms` (`1.198×`) | **`42.694 ms`** (`1.189×`) | `43.974 ms` (`1.190×`) | **R2: `1.219×` (`-17.94%`)** / 同批 `1.198×` (R1) |
| `ag_nn_ring_chunk` | `16384³` | `ragged` | `44.483 ms` | `40.122 ms` (`1.109×`) | `39.850 ms` (`1.082×`) | **`39.397 ms`** (`1.116×`) | **R3: `1.129×` (`-11.43%`)** / 同批 `1.116×` |
| `ag_nn_ring_chunk` | `16384³` | `equal` | `43.838 ms` | `40.088 ms` (`1.094×`) | `39.038 ms` (`1.111×`) | **`38.922 ms`** (`1.102×`) | **R3: `1.126×` (`-11.21%`)** / 同批 `1.111×` (R2) |
| `ag_nt_ring_chunk` | `8192³` | `equal` | `9.449 ms` | `8.984 ms` (`1.052×`) | `9.069 ms` (`1.029×`) | **`8.645 ms`** (`1.063×`) | **R3: `1.093×` (`-8.51%`)** / 同批 `1.063×` |
| `ag_nt_ring_chunk_32k` | `32768³` | `equal` | `420.332 ms` | `400.317 ms` (`1.050×`) | **`279.554 ms`** (`1.488×`) | `279.805 ms` (`1.510×`) | **R2/R3: `1.504×` (`-33.49%`)** / 同批 **`1.510×`** (R3) |
| `ag_nt_a2a_chunk_32k` | `32768³` | `equal` | `432.276 ms` | `416.264 ms` (`1.038×`) | **`294.275 ms`** (`1.484×`) | `295.349 ms` (`1.463×`) | **R2: `1.469×` (`-31.92%`)** / 同批 **`1.484×`** |
| `ag_nn_ring_chunk` | `8192³` | `equal` | `8.280 ms` | `8.054 ms` (`1.028×`) | `7.847 ms` (`1.054×`) | **`7.623 ms`** (`1.103×`) | **R3: `1.086×` (`-7.93%`)** / 同批 **`1.103×`** |
| `ag_nt_a2a_chunk` (回归) | `16384³` | `equal` | `60.955 ms` | `59.590 ms` (`1.023×`) | **`59.274 ms`** (`1.010×`) | `60.050 ms` (`1.019×`) | **R2: `1.028×` (`-2.76%`)** / 同批 `1.023×` (R1) |
| `ag_nn_ring` (回归) | `16384³` | `equal` | `48.197 ms` | **`47.714 ms`** (`1.010×`) | `47.777 ms` (`1.010×`) | `47.847 ms` (`1.009×`) | **R1: `1.010×` (`-1.00%`)** / 同批 `1.010×` |
| `ag_nn_a2a` (回归) | `16384³` | `equal` | `62.914 ms` | `61.171 ms` (`1.028×`) | **`60.891 ms`** (`1.014×`) | `62.916 ms` (`1.031×`) | **R2: `1.033×` (`-3.22%`)** / 同批 `1.031×` (R3) |
| *32K 动态路由冷元数据* | `32768³` | `CACHE=0` | `421.310 ms` | — | *~286–287 ms* | **`282.674 ms`** (`1.490×`) | **R3: `1.490×` (`-32.91%`)** / 同批 `1.490×` |

> **口径说明**：`直接比 = Baseline GPU 基线 ÷ 三轮最低耗时`；`同批 ABBA 最佳` 为该轮次与当次冻结 PR #37 基线严格交替实测所得加速比（消除跨天卡温与通信环境 ~1% 漂移，严谨横向对比以同批 ABBA 为准）。

### 1.3 最终洁净空闲 GPU 11-Route ABBA 实测详情（含 `min_r` / `pool` 与 Host Enqueue）

所有数据均在空闲 8 卡（`HCU use <= 5%`，32K 显存占用 `< 10 GiB`）下采用严格交替 **A1 → B1 → B2 → A2** 协议实测（`A1≈A2, B1≈B2`），**11/11 全胜、0 回归**：

| Route | Shape (`M=N=K`) | Mode | Baseline PR #37 `crit_med` | Candidate `crit_med` (`min_r` / `pool`) | GPU 加速比 | Baseline Host Enq | Candidate Host Enq |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `ag_nt_ring_chunk` | `16384³` | `equal` | `52.137 ms` | **`43.566 ms`** (`41.184` / `41.747`) | **`1.197× (+16.44%)`** | `15.716 ms` | **`0.981 ms` (16.0×)** |
| `ag_nt_ring_chunk` | `16384³` | `ragged` | `52.328 ms` | **`43.974 ms`** (`41.418` / `41.943`) | **`1.190× (+15.96%)`** | `14.982 ms` | **`0.984 ms` (15.2×)** |
| `ag_nn_ring_chunk` | `16384³` | `ragged` | `43.958 ms` | **`39.397 ms`** (`38.135` / `38.372`) | **`1.116× (+10.38%)`** | `23.723 ms` | **`1.087 ms` (21.8×)** |
| `ag_nn_ring_chunk` | `16384³` | `equal` | `42.892 ms` | **`38.922 ms`** (`37.534` / `37.746`) | **`1.102× (+9.25%)`** | `22.893 ms` | **`1.025 ms` (22.3×)** |
| `ag_nt_ring_chunk` | `8192³` | `equal` | `9.192 ms` | **`8.645 ms`** (`8.587` / `8.600`) | **`1.063× (+5.95%)`** | `4.011 ms` | **`0.439 ms` (9.1×)** |
| `ag_nt_ring_chunk_32k` | `32768³` | `equal` | `422.543 ms` | **`279.805 ms`** (`276.733` / `278.809`) | **`1.510× (+33.78%)`** | `49.033 ms` | **`3.415 ms` (14.4×)** |
| `ag_nt_a2a_chunk_32k` | `32768³` | `equal` | `432.188 ms` | **`295.349 ms`** (`266.509` / `276.234`) | **`1.463× (+31.66%)`** | `57.811 ms` | **`38.421 ms` (1.50×)** |
| `ag_nn_ring_chunk` | `8192³` | `equal` | `8.406 ms` | **`7.623 ms`** (`7.532` / `7.557`) | **`1.103× (+9.31%)`** | `4.223 ms` | **`0.436 ms` (9.7×)** |
| `ag_nt_a2a_chunk` (回归) | `16384³` | `equal` | `61.163 ms` | **`60.050 ms`** (`59.150` / `59.416`) | **`1.019× (+1.82%)`** | `11.050 ms` | `10.356 ms` |
| `ag_nn_ring` (回归) | `16384³` | `equal` | `48.270 ms` | **`47.847 ms`** (`45.315` / `46.031`) | **`1.009× (+0.88%)`** | `16.730 ms` | `16.759 ms` |
| `ag_nn_a2a` (回归) | `16384³` | `equal` | `64.888 ms` | **`62.916 ms`** (`56.079` / `58.303`) | **`1.031× (+3.04%)`** | `25.265 ms` | `21.631 ms` |
| *动态路由冷元数据 `ag_nt_ring_chunk_32k`* | `32768³` | `equal` (`CACHE=0`) | `421.310 ms` | **`282.674 ms`**（相对缓存态仅 `+2.87 ms` / `+1.0%`） | **`1.490× (+32.91%)`** | `56.216 ms` | **`3.536 ms` (15.9×)** |

> **指标说明**：
> - `crit_med`：8 卡每次迭代取最慢卡（关键路径）后的中位数，直接决定分布式训练真实 step 时间；
> - `min_r` / `pool`：最快卡中位数 / 8 卡池化中位数，用于剥离跨卡抖动、观察单卡真实算力水平；
> - `Host Enq`：CPU 侧把 AllGather + GEMM 全部入队完成所需的宿主时间（决定 CPU 是否成为异步流水线瓶颈）。

---

## 2. BW1000（`gfx936`）硬件 Roofline 与通信底板标定

在开展任何代码改动前，我们先对 `bw52` 硬件做了完整的 6 通道（Compute / HBM / L2 / LDS / TA / HSW P2P）实测标定：

- **算力与指令底板**：80 CUs @ `1500 MHz`，`v_mmac_f32_16x16x16_bf16` 为 `8 cycles/SIMD`，BF16 理论峰值 **`477.9 TFLOPS`**，hipBLASLt 实测上限 **`331.6 TFLOPS`**。
- **存储层次**：HBM 读带宽 **`1.339 TB/s`**，L2（`8 MB` / 32 TCCs）带宽 **`6.10 TB/s`**，LDS（`64 KB/CU`）带宽 **`15.24 TB/s`**（`128 B/cycle/CU`）。
- **8 卡 HSW P2P 实测线速底板**：
  - `8K`（每卡远端 `0.73 GB`）：单通道 Ring SDMA **`6.79 ms`（`108.1 GB/s`）**
  - `16K`（每卡远端 `2.95 GB`）：单通道 Ring SDMA **`20.85 ms`（`141.5 GB/s`）**；7-stream A2A SDMA `126.6 GB/s`；双通道双向 Ring 反降至 `95.3 GB/s`
  - `32K`（每卡远端 `11.27 GB`）：单通道 Ring SDMA 线速底板 **`~79.6 ms`**（粗粒度 `805 MB` 突发实测可达 `159 GB/s` / `~71 ms`）

---

## 3. 全系列已合入优化手段详解（8 项核心优化）

全部改动收拢在 `8` 个源码文件中（`+2042 / -401` 行），不依赖外部 `.co` 文件或 Torch：

### 优化 ①：32K Split-K=2 + 连续权重重排 `[2, E, N_shard, K/2]` + 融合 FP32 Epilogue
- **涉及文件**：`src/primitive/hygon/moe/ag_group_gemm.cpp`、`src/primitive/hygon/moe/kernels/ag_group_gemm_legacy_compat_ck.hip`、`src/primitive/hygon/moe/include/hip_kernels/ag_group_gemm_kernels.h`、`src/primitive/hygon/moe/asm/gfx936/ftrain_ag_grouped_gemm_contract_rank_tile_x64_ag_nt_a2a_chunk_32k_direct_output_nchunk_signal.s`
- **根因定位（PMC 实证）**：当 `K = 32768` 时，BF16 行步长为 `32768 × 2B = 65,536 B = 64 KiB`，精准撞上 2 的幂次 L2/HBM 通道别名悬崖；同时单个 `256 × 32768` 权重 tile 高达 **`16 MB = 2× BW1000 整片 8 MB L2`**，导致共享同一 N-tile 的 5 个 CU 互相驱逐，L2 命中率跌至 **`51.7%`**，HBM 读取膨胀至 **`201.8 GB`**（唯一权重量的 `10×`）。
- **优化手段**：
  - 将 `K = 32768` 拆分为两个 `K/2 = 16384` 半程 Pass，权重预打包为连续布局 `[2, E, N_shard, K/2]`（由 `ag_group_gemm_pack_weight_splitk2_impl` 在独立 `weight_pack_stream_` 上重叠执行，并按 `weight.version()` 与 `requires_grad()` 缓存复用）。
  - 单个权重 tile 缩减至 `8 MB` 且行步长降为 `32 KiB`，彻底消除 64 KiB 别名悬崖；**Pass 0** 直接写出 FP32 中间累加缓冲区 `splitk2_fp32_buf_`，**Pass 1** 在汇编 Epilogue 内直接融合加载 FP32 部分和、叠加 `K_half1` 结果、转 BF16 并写回最终输出，**零额外 Reduction Kernel**。
- **实测收益（32K 纯 GEMM，rank 0 PMC）**：
  - 耗时：`348.9 ms`（`crit 359.6 ms`）→ **`212.60 ms`**（Pass 0 `104.83 ms` + Pass 1 `107.77 ms`，**`1.69×`**）
  - MMAC 利用率：`32.9%`（`157 TFLOPS`）→ **`54.0%`（`258.3 TFLOPS`）**
  - L2 命中率：**`51.7% → 81.9%`（`+30.2 pp`）**；HBM 读流量：**`201.8 GB → 73.93 GB`（`-127.9 GB`，降低 `2.73×`）**；TA 利用率 `0.95 → 0.475`。

### 优化 ②：32K 流水线 Half-K AllGather（Ring & A2A）+ 原地零额外显存重排 + 训练安全反向恢复
- **涉及文件**：`ag_group_gemm.cpp`、`ag_group_gemm_legacy_compat_ck.hip`、`ag_group_gemm_kernels.h`
- **优化手段**：
  - **原地分片零显存开销**：用向量化 `uint4` 核函数 `ag_group_gemm_splitk2_local_input_impl`（`2.64 ms`）替换原 `2.74 ms` 本地 D2D 拷贝，在既有 `input_buffer_` 内原地把本地 `[local_m, K]` 重排为 `[2, local_m, K/2]`，**0 额外输入显存**。
  - **两阶段流水通信**：
    - **Phase A（`X_half0`，`5.64 GB`）**：按 chunk 细粒度切分（Ring 用 `uniform8`，A2A 用 `H0_CHUNKS=2, prefix=1`），边通信边驱动 **Pass 0** 计算（信号槽位 `64 + owner*8 + ...`）；
    - **Phase B（`X_half1`，`5.64 GB`）**：采用 7 笔粗粒度 `805 MB` stage-major 传输（充分发挥 HSW P2P `92–159 GB/s` 带宽），隐藏在 Pass 0 尾部执行（信号槽位 `192 + owner`），并在写 `completion` 前完成无竞态等待；
    - **Pass 1** 通过 `args.reserved` bit 10/11 跳过轮询直接全速计算，零 SDMA 争用、耗时稳定 `107.8 ms`（8 卡离散 `< 0.9 ms`）。
  - **训练态 100% 无损**：`backward_weight_async()` 检测到 `last_forward_halfk_input_` 标志时，通过 `ag_group_gemm_unsplitk2_input_impl` 自动还原标准 `[full_m, K]` 布局，所有多卡数值与反向测试全绿。
- **实测收益**：`32K Ring` 端到端 **`422.54 → 279.81 ms`（`1.510×`）**，`32K A2A` 端到端 **`432.19 → 295.35 ms`（`1.463×`，最快卡 `266.5 ms` / `1.62×`）**。

### 优化 ③：持久化异步传输提交线程 + 独立 HSA 硬件队列 Ring Stream + 直接 `hipStreamWriteValue32`
- **涉及文件**：`ag_group_gemm.cpp`
- **根因定位**：原实现在主线程同步循环提交 8 chunks × 7 hops 的 Ring P2P 拷贝及 56 次 4 字节 `hipMemcpyPeerAsync` + 56 次 acquire 核函数，导致主线程 Host Enqueue 高达 `15–57 ms`，甚至长于 8K/16K 实际通信耗时。
- **优化手段**：
  - 主线程仅提交 chunk 0 快速起跑，chunk `1..7` 交由每实例持久化异步工作线程 `dispatch_async_submit` 在后台入队；
  - 通过 `duStreamGetHwQueue`（`pick_independent_ring_stream`）确保 Ring 传输流与计算流、完成流落在独立 HSA 硬件队列上，消除假队列串行化；
  - 将 `ag_nn_ring_chunk` 中 56 次 4B `hipMemcpyPeerAsync` + acquire 核函数替换为硬件直写 `hipStreamWriteValue32`。
- **实测收益**：Host Enqueue 全线提速 **`9.1×–22.3×`**（`16K ag_nn` `22.89 → 1.03 ms`，`16K ag_nt` `15.72 → 0.98 ms`，`32K Ring` `49.03 → 3.42 ms`），同时彻底消除了起跑延迟气泡。

### 优化 ④：640 线程汇编微内核升级（4-Lane 合并加载 `B` + 零冲突 XOR `ds_bpermute_b32` + 下放 `K ≥ 8192`）
- **涉及文件**：`ftrain_ag_grouped_gemm_contract_rank_tile_x64_ag_nt_a2a_chunk_32k_direct_output_nchunk_signal.s`、`ag_group_gemm.cpp`
- **优化手段**：
  - 移除 `.L_loaderwave_producer` 中错误放置于 `s_barrier` 前的 `s_waitcnt vmcnt(0)`，释放双缓冲预取重叠；
  - 将 `B` 矩阵读取重构为 **4-Lane 合并 64B 缓存行加载**（TA 事务数直降 `4×`），配合零 Bank 冲突 XOR 映射的 `ds_bpermute_b32`（`LDS conf/inst` 从 `0.75` 降至 `0.13–0.27`）；
  - 将该 640 线程（8 compute + 2 loader waves）内核从仅限 32K 扩展至 `K >= 8192`（`FTRAIN_AG_NT_640T_MIN_K=8192`），覆盖 `16K` 与 `8K` 的 `ag_nt_ring_chunk` 路线。
- **实测收益**：`16K ag_nt` 纯 GEMM 从 `36.29 ms → 27.62 ms`（**`1.31×`**），MMAC 利用率从 `42.6% → 54.2%`，HBM 读流量近乎减半（`17.7–19.9 GB → 9.68–12.38 GB`）。

### 优化 ⑤：到达阶段分桶排布（`FTRAIN_AG_STAGE_BUCKET_ORDER`，Round 3）
- **涉及文件**：`ag_group_gemm.cpp`
- **根因定位**：在 Ring-Chunk 流水通信中，chunk 按阶段依次到达；若 tile 队列未按到达阶段分桶排布，早期空闲 CU 会频繁撞到未就绪 chunk 的 tile，造成空转与跨卡尾抖动。
- **优化手段**：对非 Split-K=2 的 Ring-Chunk 路线（`!use_splitk2 && (enk_ring_chunk_ready_ || route_spec_.kn_ring_chunk_ready)`）默认开启 `effective_stage_signal_layout`，并将其纳入 `metadata_stage_signal_layout_` 缓存校验键（32K Split-K=2 经实测保持关闭以保护 N-tile L2 复用）。
- **实测收益**：`ag_nn 8K` 从 `8.054 → 7.623 ms`（**`1.103×`**，达 HSW 物理线速 `89.1%`），`ag_nn 16K equal` 从 `40.088 → 38.922 ms`（**`1.102×`**），`ag_nn 16K ragged` 从 `40.122 → 39.397 ms`（**`1.116×`**），`ag_nt 8K` 从 `8.984 → 8.645 ms`（**`1.063×`**）。

### 优化 ⑥：非原子 Claim Fast-Skip + 只读 `tile_info` 去 `glc` + `s_sleep 16` 轮询退避 + 32 位快存
- **涉及文件**：`32k.s`、`ag_nn_ring_chunk...s`、`ag_group_gemm_legacy_compat_ck.hip`
- **优化手段**：
  - 动态认领任务前先做廉价非原子 `global_load_dword` 快速跳过已被认领的 tile，避免盲目读 `tile_info`、轮询 barrier 与无谓 `global_atomic_cmpswap` 争用；
  - 去掉只读 `tile_info` 上的 `glc` 标志，允许进入 CU L1D 缓存；
  - 就绪门控轮询采用 `s_sleep 16` 退避，减少与通信 SDMA 争抢 L2/总线带宽；
  - 并行化 `ag_mt256_build_native_kn_chunk_ready_info_kernel`（`0.362 → 0.015 ms`），移除内循环 `buffer_wbinvl1_vol` 风暴，输出 `< 2 GiB` 时启用 32 位地址快存（`args.reserved` bit 1）。

### 优化 ⑦：冷路径路由元数据核函数并行化（Round 3）
- **涉及文件**：`src/primitive/hygon/moe/kernels/ag_group_gemm_ck.hip`
- **根因定位**：真实 MoE 训练中每个 step 的 top-k 路由都会变化（无法命中静态元数据缓存），原 `build_expert_rank_offsets_kernel` 与 `build_expert_rank_tile_descriptors_kernel` 均为单线程串行执行，在 32K 规模下带来 `~4 ms` 固定开销。
- **优化手段**：重构两个核函数为 256 线程块并行（每 expert 独立统计与计数 + 共享内存前缀和，对 `num_experts > 256` 保留安全回退分支）。
- **实测收益**：关闭元数据缓存（`FTRAIN_AG_GROUP_GEMM_CK_METADATA_CACHE=0`）进行 32K ABBA，端到端达到 **`282.674 ms`（`1.490×`）**，全套冷构建相对缓存态仅增加 `+2.87 ms`（`+1.0%`）。

### 优化 ⑧：跨卡内存序与潜在死锁修复
- **涉及文件**：`src/primitive/hygon/moe/kernels/ag_copy_remote.hip`
- **优化手段**：在系统级 `atomicAdd_system` 前补齐缺失的 `__threadfence_system()`；将 barrier 信号写改为 `__hip_atomic_store(..., __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM)`；移除潜在引发死锁的 `0xdeadbeefU` 写回并用内联汇编编译器屏障替代。

---

## 4. 通算重叠效果量化拆解

以"纯计算耗时 `T_gemm`"与"独立通信底板 `T_comm`"定义有效通信隐藏率：

$$\text{有效隐藏率} = \frac{T_{\text{gemm}} + T_{\text{comm}} - T_{\text{e2e}}}{T_{\text{comm}}}$$

| 场景 | 纯 GEMM `T_gemm` | 独立 HSW 通信底板 `T_comm` | 串行总和 `T_gemm + T_comm` | 实测端到端 `T_e2e` | 实测有效隐藏率 | 剩余瓶颈归因 |
|---|---:|---:|---:|---:|---:|---|
| **`ag_nn_ring_chunk` `16K`** | `29.93 ms` | `20.85 ms` | `50.78 ms` | **`38.92 ms`** | **`56.9%`** | 剩余 `9.0 ms` 主要为 SDMA 与 GEMM 并发访问 HBM/L2 的硬件带宽争用 |
| **`ag_nt_ring_chunk` `16K`** | `27.62 ms` | `20.85 ms` | `48.47 ms` | **`43.57 ms`** | **`23.5%`** | 单 `256` 行 tile 横跨多个到达 chunk 的依赖等待 + SDMA 争用 |
| **`ag_nt_ring_chunk_32k` `32K`** | `212.62 ms` | `~79.6 ms` | `~292.2 ms` | **`279.81 ms`** | **`~15.6%`** *(相对总通信；Phase A 基本完全隐藏)* | Pass 0 期间 SDMA/L2 争用（`+39 ms`）+ Phase B 尾等（`25.6 ms`） |
| **`ag_nn_ring_chunk` `8K`** | `4.01 ms` | `6.79 ms` | `10.80 ms` | **`7.62 ms`** | **`46.8%`** *(达物理线速 **`89.1%`**)* | 已逼近 `6.79 ms` HSW 物理线速底板 |

---

## 5. `gfx936` 微内核深度探索与实机证伪台账

为了探索能否突破 `ag_nt` `1×8` 微内核的 DS 流水线瓶颈（`2,816` DS cyc > `2,048` MFMA cyc，258 TFLOPS），我们在 Round 3 手写并验证了 4 代 bit-exact `gfx936` 汇编微内核，结合 6 通道 PMC 实证了三条关键硬件规律：

| 实验编号与构型（`16384³` Preload） | 无加载计算核 (`noLoad`) | 完整 `A+B` 耗时 | L2 命中率 | HBM 读流量 | 核心实证结论 |
|---|---:|---:|---:|---:|---|
| **`base_1x8`（最终采用，640t，1 bar/K64）** | `26.22 ms` | **`27.62 ms`** | **`76.5%`** | **`12.38 GB`** | **16K/32K 纯 BF16 帕累托最优点（32K `212.6 ms`）** |
| `1x8_half_ds_1bar`（减半 `ds_read`，1 bar/K64） | — | `23.12–25.90 ms` | `77.8%` | `11.68 GB` | 只要保持 1 barrier/K64，减半 DS 即可在 `~23 ms` 守住 `77.8%` L2 |
| `1x8_half_ds_2bar`（仅多加 1 个 `s_barrier`/K64） | — | **`32.40 ms` (`+6.50 ms`)** | — | — | **单行因果实证：每 K=64 双 barrier 压缩 HBM 隐藏窗口至半程，直接退化 `+6.5 ms`** |
| `Exp 7.7A-1`（`1×8` loader 用 `buffer_load...lds`） | — | `37.34–38.25 ms` | **`49.8%`** | **`26.93 GB`** | **单比特因果实证：`gfx936` `lds` 标志在并发 gather `B` 下触发 `-22 pp` L2 惩罚** |
| `Exp 7.7A-1` 对照（仅去掉 `lds` 位改为 VGPR） | — | **`28.34 ms`** | **`71.8%`** | **`14.92 GB`** | 相同节奏仅去 `lds` 位即恢复 `+22 pp` L2 命中率 |
| `Exp 7.5A`（`2×4` 512t Direct-to-LDS `MT256×256×32`） | `23.70 ms` (`290 TF`) | `54.80 ms` | **`21.7%`** | **`42.18 GB`** | A+B 双流 Direct-to-LDS 导致 L2 彻底坍塌 |
| `Exp 7.6 / 7.6B`（`2×4` 640t `K=64`，B 放 VGPR） | **`22.73 ms` (`302 TF`)** | `33.12–37.80 ms` | `55.9–59.1%` | `21.84–23.62 GB` | `2×` 重复 gather `B` 流量 + `32× bpermute` 击穿 L2 |
| `Exp 7.8 / 7.8e`（`2×4` 640t 双 32KB LDS，8-lane A） | **`22.98 ms` (`299 TF`)** | `30.11 ms` *(32K `266.6 ms`)* | `62.5%` *(onlyA **`76.1%`**, onlyB **`86.2%`**)* | `20.00 GB` | 单测 A/B 均追平 `base_1x8`，但 64 KB LDS 硬上限迫使 A+B 只能做 K=32 乒乓（每 K=64 两次 `s_barrier`），16K 慢 `+2.5 ms`、32K 慢 `+54 ms` |

**其他已证伪并回退的方案**：
- 1-chunk stage-major Ring（`16K +7.1 ms`、`32K +25.1 ms`）；双通道双向 Ring（`95.3 GB/s` 低于单通道 `141.5 GB/s`）；HIP Copy Kernel 替代 SDMA（`113.5 GB/s` 慢于 SDMA 且抢 CU）；
- `32K` Pass 1 轮询 `192+owner`（`+10–19 ms`）；`32K` 扩大工作窃取窗口 `128/256/ALL`（破坏 5-CU 同 N-tile 权重 L2 复用，`276.7 → 314.1 ms`）；
- `16K` 开启 Split-K=2（`16K` 无 64 KiB 悬崖，反因 FP32 Epilogue 与同步退化至 `102 ms`）；
- `32K A2A` `SYNC_PEERS=1..4` / `HALFK_STREAMS=1..2` / `PREFIX=0`（慢于现有 `p1_s7` 多流起跑）。

---

## 6. 关键环境变量开关与构建验证

### 6.1 新增/核心调优开关（均已设置最优默认值）

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `FTRAIN_AG_NT_RING_CHUNK_32K_SPLITK2` | `1`（32K 自动开启） | 控制 32K `ag_nt` Split-K=2 + 连续权重打包 |
| `FTRAIN_AG_NT_640T_MIN_K` | `8192` | `ag_nt` 路由启用 640 线程合并加载内核的最小 `K` 阈值 |
| `FTRAIN_AG_STAGE_BUCKET_ORDER` | `1`（非 Split-K=2 生效） | 启用到达阶段分桶 tile 排布（自动在 Split-K=2 下关闭） |
| `FTRAIN_AG_GROUP_GEMM_CK_METADATA_CACHE` | `1` | 路由元数据缓存开关；设为 `0` 可压测真实每 step 动态路由冷构建路径 |

### 6.2 构建与 12/12 多卡验证命令

```bash
cmake -S . -B build/moe -G Ninja \
    -DFTRAIN_PLATFORM_HYGON_HIP=ON -DFTRAIN_HYGON_HIP_ARCHS=gfx936 \
    -DFTRAIN_ENABLE_MOE=ON -DFTRAIN_BUILD_TESTS=ON \
    -DFTRAIN_TEST_MOE_MULTIRANK=ON -DFTRAIN_BUILD_BENCHMARKS=ON
cmake --build build/moe -j8

# 全套 12 项 MoE 单元测试与 8 卡数值/反向验证
ctest --test-dir build/moe -R '^ftrain_moe_' --output-on-failure
```

---

## 7. 下一阶段（突破 1.5×–2.0×）系统层方向

在单算子纯 BF16 接口下，当前实现已紧贴 BW1000 硬件极限。若要将 `16K` 推向 `~1.5×`、`32K` 推向 `~1.9×`，需要与上层分布式框架（Megatron-LM / SGLang / vLLM）协同推进：

1. **框架层 Expert-Aware Token Bucketing**：在进入 AllGather 前按 `(owner_rank, expert_bucket)` 对 token 预分桶，消除 `ag_nt` 单个 256 行 tile 横跨 `chunk 0..7` 的跨块依赖，把 `16K ag_nt` 有效隐藏率从 `23.5%` 推向 `ag_nn` 的 `55%–65%` 水平（目标 `43.6 → ~34–36 ms`）。
2. **FP8 AllGather（结合精度分析评估）**：将跨卡通信字节直接减半（32K `11.27 → 5.64 GB`、16K `2.95 → 1.48 GB`），同时压缩 Phase-B 尾等与 SDMA/L2 硬件争用（32K 目标 `~215–225 ms` / `~1.9×`，16K 目标 `~33–35 ms` / `~1.5×`）。

---

## 8. Round 4：32K 显存-速度协同优化（`Quarter-K Ping-Pong` + 跨层共享工作空间池）

针对 Round 2/3 中 `32768³` `Split-K=2` 虽然冲上 `~270 ms`，但单层算子额外显存占用达到 `31.002 GiB`（其中 `12.000 GiB` 全量输入缓冲区 + `16.000 GiB` 双半程预打包权重 + `3.000 GiB` FP32 部分和，叠加调用侧 `19.001 GiB` 后单卡总峰值高达 `50.003 GiB`；且即便是 `zhipu` 基线每层仍常驻 `12.002 GiB`）这一工程不可接受的问题，Round 4 从算子微内核与上下文显存池双层同时重构：

### 优化 ⑨：汇编 `Split-K=4`（`Quarter-K`）中段累加 Epilogue + 2-Slot 乒乓通信
- **涉及文件**：`ftrain_ag_grouped_gemm_contract_rank_tile_x64_ag_nt_a2a_chunk_32k_direct_output_nchunk_signal.s`、`ag_group_gemm_legacy_compat_ck.hip`、`ag_group_gemm.cpp`、`ag_group_gemm_kernels.h`
- **优化手段**：
  - 在 `32k.s` 新增 `bit 13`（`GW_B0_DIRECT_SPLITK2_PASS_MID` / `SPLITK2_PASS_MID_ROW`）中段 FP32 累加分支，支持任意段数的 `Pass 0 (写 FP32) → Pass 1/2 (读加写 FP32) → Pass 3 (读加转 BF16 写终值)` 无额外核函数开销的 K 切片融合；
  - 将 `32K`（`K=32768`）切为 `4 × K_slice=8192`：
    - `input_buffers_` 分配为 **Half-K 尺寸的 2 槽乒乓区（`6.000 GiB`）**（`slot 0` 交替服务 Slice 0 / 2，`slot 1` 交替服务 Slice 1 / 3），配合单调 `signal_value` 与独立 `completion0..3`、`credit2..3` 信号槽，保证 Ring 与 A2A 双路径零竞态复用；
    - 采用 **1-Slice 权重缓存区（`4.000 GiB`）**，通过 `4× uint4` ILP + 通道错位 `copy_strided_kslice_vec4_kernel` 解决 `64 KiB` 步长 HBM/TCC 通道冲撞；并在 `Pass 0` 中把 `W_slice0` 打包放在 `Slice 0` 通信起跑之后重叠执行，同时对 `Pass 1/2` 使用 `credit` 后置避免与 `Ring Slice 2/3` SDMA 抢占 HBM 带宽（Ring 调度使用 `pyramid3` 将 `remWait` 从 `16 ms` 压至 `0.015 ms`）。
  - 训练回退安全：当检测到 `requires_grad()`、`BENCHMARK_PRELOADED_INPUT=1` 或禁用 `SPLITK4` 时，`ensure_fullk_input_buffers()` 按需将集体 `input_buffers_` 升级为全量 `K` 以保障反向 `wgrad` 完整读取。
- **实机验证（`m09r2n09` 8× `gfx936`）**：
  - 单层算子峰值显存：**`31.002 GiB → 13.002 GiB`（`-18.000 GiB` / `-58.1%`）**；总峰值（含调用侧 `19.001 GiB`）：**`50.003 GiB → 32.003 GiB`**；
  - 实测端到端耗时（严格 ABBA 对比）：
    - `ag_nt_ring_chunk_32k`：`286.316 ms` pool mean / `290.877 ms` crit mean（较 `zhipu` `~421 ms` 仍加速约 `1.47×`，仅比 `31 GiB` 版本慢 `6.46%`）；
    - `ag_nt_a2a_chunk_32k`：`288.973 ms` pool mean / `293.144 ms` crit mean（较 `zhipu` `~427 ms` 仍加速约 `1.46×`）；
    - `CACHE=0`（冷路由元数据）：`285.963 ms` pool / `288.745 ms` crit，`max_abs = 0.0001218`；
    - `16384³` 与 `8192³` 路线无任何回归（`ag_nt 16K` `+0.45%`，`ag_nn 16K` `+0.10%`，`ag_nt 8K` `+0.03%`，`ag_nn 8K` `-1.87%`）。

### 优化 ⑩：进程级 `SharedAgWorkspace` 跨层显存共享池（多卡拓扑安全）
- **涉及文件**：`ag_group_gemm.cpp`
- **优化手段**：
  - 基于 `(device, rank, world_size, peer_devices_hash)` 拓扑键与 `std::weak_ptr<SharedAgWorkspace>` 管理 `input_buffers_`、`splitk2_fp32_buf_` 与 `splitk2_weight_` 三大高显存工作区，并在构造函数内通过 1 字节集体校验保障多卡 IPC 分配与复用严格同步；
  - 通过 `SharedAgWorkspace::wait_last_done` / `record_done` 对跨流、跨层访存建立 HIP 事件有序保护；所有实例析构后 `weak_ptr` 自动释放，不遗留长期驻留显存。
- **实机验证（`m09r2n09` 双层同时存活实测）**：
  - 两个独立 `FTrainCollectiveContext` 携带独立 `16.000 GiB` 权重同时存活时，Layer 0 分配 `13.002 GiB` 算子工作区，**Layer 1 新增边际常驻显存仅 `0.0098 GiB`（约 `10 MiB`）**（对比 `zhipu` 每层新增 `12.002 GiB` 与旧 `r3` 每层新增 `31.002 GiB`）。

| 环境变量开关（Round 4 新增） | 默认值 | 说明 |
|---|---|---|
| `FTRAIN_AG_NT_32K_SPLITK4` | `1`（32K Equal 自动开启） | 启用 `Quarter-K`（`Split-K=4` Ping-Pong），将 32K 算子峰值压至 `13.002 GiB`；设为 `0` 可切回 `31 GiB` `Split-K=2` 极速模式 |
| `FTRAIN_AG_NT_32K_SPLITK4_WEIGHT_PINGPONG` | `0`（1-slice `4.0 GiB`） | 设为 `1` 可切为 2-slice 权重区（`8.0 GiB`） |
| `FTRAIN_AG_KSLICE_PACK_GRID_X` | `4096` | `K` 切片权重拷贝网格大小 |
| `FTRAIN_AG_GROUP_GEMM_SHARED_POOL` | `1` | 启用同拓扑跨层 `SharedAgWorkspace` 共享显存池 |
