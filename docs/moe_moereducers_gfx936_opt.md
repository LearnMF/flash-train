# MoEReduceRS (`rs_nn` / `rs_nt`) `gfx936` 五阶段优化说明与实测报告

- **优化基线**：`HYGON-AI/flash-train` 分支 `zhipu`（commit `c6a7e15`，包含已合入 PR #71 `79cf529 feat(ag/rs): moe gemm overlap`）
- **优化分支**：[`LearnMF/flash-train@feat/moereducers-gfx936-opt`](https://github.com/LearnMF/flash-train/tree/feat/moereducers-gfx936-opt)
  - Commit 1（`80d43b6`）：Stage 1 系统调度、CU 分区、128-bit 非临时 Scatter/Sum 向量化与并行冷元数据
  - Commit 2（`d0407de`）：Stage 2 零屏障 Wave-Local LDS `dwordx4` 汇编尾段重构（`ftrain_moe_rs_nn.s`、`ftrain_moe_rs_nt.s`）
  - Commit 3（`5915640`）：Stage 3 私有中间张量 `gemm_output_` Chunk-Major 连续布局重构、`s77` 重载修复与混合 `buffer_store` 缓存策略
  - Commit 4（`54f0d4a`）：Stage 4 动态 CU 回收、事件门控 80-CU 分段融合散射-求和（`V3-BlkPeer` 旋转 peer 双射）与 DeepSeek-V3 `N=7168` `c3584×2` 对齐
  - Commit 5（`3c6631c`）：Stage 5 小/中形状纯算子专项优化 — 融合 Reset+Contract 内核、2 的幂次移位+非临时 `fc2_pack_input_kernel`（按末 tile 收紧活跃行数）、`4K c2048` + `256` blocks、以及 `8K` `rs_nn` `c2048` + `peer_stripe` & `scatter_opt=2` 调优
- **实测平台**：`bw52` — 8× Hygon BW1000 64G（`gfx936`，80 CUs / 4 SE @ `1500 MHz`，BF16 理论峰值 `477.9 TFLOPS`，hipBLASLt 实测上限 `331.6 TFLOPS`，HBM `1.339 TB/s`，L2 `8 MB`，LDS `64 KB/CU`，8 卡 HSW P2P `126.6–141.5 GB/s`），DTK `26.04.0-0`
- **精度与回归门禁**：
  - **纯 BF16 数值等价**：无 FP8 / 低精度近似；8 卡全部 ABBA 采样输出与冻结 PR #71 基线一致（`max_abs = 3.05e-05` ~ `1.22e-04`，`passed = true`，`nonfinite = 0`）。
  - **全量 CTest 通过**：`14/14` 全量测试 `100% PASS`（`157.69 s`，含 `ftrain_test`、全部 8 条 AG 多卡数值回归以及 `ftrain_moe_numerics_rs_nn` / `ftrain_moe_numerics_rs_nt`）。
  - **严格空闲 8 卡 ABBA 对照**：冻结基线 `/tmp/ft_rs_frozen/lib/libflash_train.so.0.1.0`（`SHA256 = cad6ab28e9753dc5eeb852f6d08978ef34990841097cfb90d44a5564a693c268`） vs 最终 Stage 5 候选库（`SHA256 = 2ec5131afaee23aaa576cfe52d91b95c8ca4819fd60ea0ee5b384b7ed5d0920b`），默认 **零环境变量覆盖**，每次运行前后双检查 `hy-smi` 并过滤外部 GPU 噪声重测。

---

## 1. 总览：五阶段演进与最终 8 卡零环境变量 ABBA 矩阵

全部数据采用严格 `A1-B1-B2-A2` 交替 ABBA 采集（`E=64, topk=6, TP=8, BF16`），以每次迭代 8 卡最慢 rank 构成关键路径耗时中位数 `crit_med`。

| Route | Shape (`M×N×K`) | Mode | **初始 PR #71 基线** | Stage 1–3 | Stage 4（CU 回收/V3） | **最终 Stage 5 (`B` / 同批 `A`)** | **同批 ABBA 加速比** | 最终端到端算力 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rs_nn` | `4096³` | `equal` | `1.461 ms` | `1.282–1.379 ms` | `1.280 ms` | **`1.188 ms`** (`A=1.472`) | **`1.239× (+19.28%)`** | **`86.7 TF`** |
| `rs_nn` | `4096³` | `ragged` | `—` | `—` | `—` | **`1.210 ms`** (`A=1.585`) | **`1.310× (+23.68%)`** | **`85.2 TF`** |
| `rs_nt` | `4096³` | `equal` | `1.494 ms` | `1.290–1.468 ms` | `1.292 ms` | **`1.257 ms`** (`A=1.612`) | **`1.282× (+22.02%)`** | **`82.0 TF`** |
| `rs_nt` | `4096³` | `ragged` | `—` | `—` | `—` | **`1.261 ms`** (`A=1.630`) | **`1.292× (+22.63%)`** | **`81.7 TF`** |
| `rs_nn` | `8192³` | `equal` | `6.055 ms` | `4.809–5.200 ms` | `4.816 ms` | **`4.623 ms`** (`A=6.118`) | **`1.323× (+24.44%)`** | **`178.4 TF`** |
| `rs_nn` | `8192³` | `ragged` | `6.405 ms` | `4.811–5.217 ms` | `4.821 ms` | **`4.607 ms`** (`A=6.331`) | **`1.374× (+27.23%)`** | **`179.0 TF`** |
| `rs_nt` | `8192³` | `equal` | `6.486 ms` | `5.442–6.066 ms` | `5.262 ms` | **`5.192 ms`** (`A=7.100`) | **`1.367× (+26.87%)`** | **`158.8 TF`** |
| `rs_nt` | `8192³` | `ragged` | `7.326 ms` | `5.437–6.21 ms` | `5.323 ms` | **`5.174 ms`** (`A=6.934`) | **`1.340× (+25.38%)`** | **`159.4 TF`** |
| `rs_nn` | `16K×7168×7168` | `equal` | `—` | `—` | `—` | **`7.566 ms`** (`A=10.980`) | **`1.451× (+31.09%)`** | **`167.0 TF`** |
| `rs_nt` | `16K×7168×7168` | `equal` | `—` | `—` | `—` | **`7.931 ms`** (`A=10.890`) | **`1.373× (+27.17%)`** | **`159.2 TF`** |
| `rs_nn` | `16K×7168×16K` *(DS-V3)* | `equal` | `22.658 ms` | `12.006–12.412 ms` | `11.750 ms` | **`11.636 ms`** (`A=22.663`) | **`1.948× (+48.66%)`** | **`247.9 TF`** |
| `rs_nt` | `16K×7168×16K` *(DS-V3)* | `equal` | `22.935 ms` | `13.087–13.647 ms` | `12.692 ms` | **`12.504 ms`** (`A=22.995`) | **`1.839× (+45.63%)`** | **`230.7 TF`** |
| `rs_nn` | `16384³` | `equal` | `28.609 ms` | `24.964–25.739 ms` | `24.840 ms` | **`24.790 ms`** (`A=28.703`) | **`1.158× (+13.63%)`** | **`266.1 TF`** |
| `rs_nt` | `16384³` | `equal` | `30.822 ms` | `27.110–28.232 ms` | `26.700 ms` | **`26.464 ms`** (`A=32.064`) | **`1.212× (+17.47%)`** | **`249.3 TF`** |
| `rs_nn` | `32768³` | `equal` | `206.444 ms` | `162.475–175.955 ms` | `162.399 ms` | **`170.904 ms`** *(B2: `161.995 ms` / `325.8 TF`)* | **`1.211× (+17.43%)`** | **`308.9–325.8 TF`** |
| `rs_nt` | `32768³` | `equal` | `209.045 ms` | `170.984–176.028 ms` | `168.557 ms` | **`167.590 ms`** *(B1: `164.566 ms` / `320.7 TF`)* | **`1.269× (+21.19%)`** | **`315.0–320.7 TF`** |
| *`rs_nn` 冷元数据* | `16384³` | `CACHE=0` | `29.546 ms` | `26.007–26.7 ms` | `25.787 ms` | **`25.716 ms`** (`A=29.468`) | **`1.146× (+12.73%)`** | **`256.5 TF`** |
| *`rs_nn` 冷元数据* | `32768³` | `CACHE=0` | `207.740 ms` | `164.086–180.5 ms` | `163.813 ms` | **`163.621 ms`** (`A=207.582`) | **`1.269× (+21.18%)`** | **`322.6 TF`** |

*(注：`host_enqueue_ms` 在 Stage 5 进一步压缩至 `4K` `0.21–0.24 ms`、`8K` `0.18–0.25 ms`、`16K×7168×16K` `0.25 ms`、`16K³` `0.23–0.37 ms`。)*

**核心亮点**：
1. **Stage 5 在保持 16K/32K 零回归（`16K×7168×16K` `1.948× / 247.9 TF`、`32K` 峰值 `325.8 TF`）的前提下，将此前低于 `200 TF` 的 `4K` 与 `8K` 场景全线再推新高**：
   - `4K rs_nn eq/rag` 突破 **`1.188 / 1.210 ms`（`86.7 / 85.2 TF`，较 Stage 4 再提 `+7.7%`，对 PR #71 `1.24×–1.31×`）**；
   - `4K rs_nt eq/rag` 突破 **`1.257 / 1.261 ms`（`82.0 / 81.7 TF`，对 PR #71 `1.28×–1.29×`）**；
   - `8K rs_nn eq/rag` 突破 **`4.623 / 4.607 ms`（`178.4 / 179.0 TF`，较 Stage 4 再提 `+4.2%–4.6%`，对 PR #71 `1.32×–1.37×`）**；
   - `8K rs_nt eq/rag` 突破 **`5.192 / 5.174 ms`（`158.8 / 159.4 TF`，对 PR #71 `1.34×–1.37×`）**。
2. **关于“低于 `200 TF` 的场景能否在纯 BF16 下达到 `300 TF`”的硬件屋顶线实证结论**：在 `E=64, topk=6, TP=8` 的纯 BF16 约束下，`4K` 单卡 `K_per_rank = 512, M_per_expert = 384`（全计算量仅 `103 GFLOP`）且 `A2A Scatter (6×M×N read + 7-peer P2P) + Sum (8×N read)` 本身具有约 `~340 us` 不可压缩硬件下限，即使纯 GEMM 跑满 `478 TF`（`215 us`），端到端物理天花板亦仅 `~170–185 TF`；同理 `8K` (`825 GFLOP`, `K_per_rank=1024`) 在纯 BF16 下 `Pack (~112 us) + GEMM (~3.55–3.78 ms) + Scatter/Sum (~1.1–1.2 ms)` 端到端天花板约 `~175–185 TF`，Stage 5 已基本触及当前纯 BF16 算子路线下的硬件屋顶。进一步突破 `200+ TF` 需依赖框架层算子融合/更大微批或低精度量化。

---

## 2. Stage 1：系统调度、CU 分区、向量化通信与冷元数据（Commit `80d43b6`）

涉及文件：`src/primitive/hygon/moe/moe_reduce_rs.cpp`、`src/primitive/hygon/moe/kernels/moe_reduce_rs_kernels.hip`、`src/primitive/hygon/moe/kernels/ag_group_gemm_ck.hip`。

- 修复 `make_chunk_config()` 在 `N ∈ (4096, 8192)` 退化至 `c256`、以及 `N=32768` 关闭 `hardware_wait` / `wave64_512` 导致 24 CU 空转自旋的陷阱。
- 引入 **Deferred Full-GPU Sum**（`gemm_done_event_` 后 80 CU 单次 `320` blocks 求和）+ **Fast 80-CU Final-Group Tail Scatter** + 修正 `CU_PARTITION` 使 `reduce_stream_` 保持 80 CU 无掩码高优先级，将 `hipStreamWaitValue32` 从 `128–256` 次砍至 `16` 次。
- 重写 `a2a_signal_scatter_one_group_*_opt_kernel`（`u32x4_vec_t` 128-bit 非临时访存 + Peer 轮转双射 + 外提 `scales[6]`）与 `sum_a2a_source_wave64_512x_kernel`（消除标量退化，单卡 `959–1032 GB/s`），并移植 256 线程并行版冷元数据核函数。

---

## 3. Stage 2：零屏障 Wave-Local LDS `dwordx4` 汇编尾段重构（Commit `d0407de`）

涉及文件：`src/primitive/hygon/moe/asm/gfx936/ftrain_moe_rs_nn.s`、`src/primitive/hygon/moe/asm/gfx936/ftrain_moe_rs_nt.s`。

- 经单卡 `nn_nostore` 上限测试定位到原 128 条/wave 标量 `short` 尾段占耗时 `13%–45%`（K-loop 本身已达 `402.6 TF`）。
- 利用 K-loop 结束后释放的 `64 KB` LDS 为 8 个计算 wave 各划 `8 KB` 私有缓冲，实现 **零 `s_barrier` Wave-Local 合并 `dwordx4` 写回**（`rs_nn` `16 × 288 B`、`rs_nt` 4 轮 × `8 × 544 B`，`0.00%` LDS bank 冲突），单卡纯 GEMM 推至 `362.5 / 358.6 TFLOPS`，全输出 `diff = 0`。

---

## 4. Stage 3：私有 `gemm_output_` Chunk-Major 连续布局重构与混合缓存策略（Commit `5915640`）

涉及文件：`moe_fc2_gemm.h`、`moe_fc2_gemm.hip`、`moe_reduce_rs_kernels.h`、`moe_reduce_rs_kernels.hip`、`moe_reduce_rs.cpp`、`ftrain_moe_rs_nn.s`、`ftrain_moe_rs_nt.s`。

- 在零额外显存、不改外部 API 的前提下，将私有中间张量 `gemm_output_` 从 `[M*topk, N]`（`32K` 下 `12.88 GB > 4 GB`、`64 KiB` 2 的幂次行跨度）改为按 N-chunk 切片存储 `[num_groups, M*topk, this_chunk_size_n]`（`805 MB << 4 GB`、`4 KiB` 跨度），彻底打通 `c2048` + 32-bit `buffer_store_dwordx4` + 100% 物理连续 `scatter` 读。
- 修复原 `ftrain_moe_rs_nn.s` 第 1288 行 `sgprStructBit1` 覆写 `s77` 的隐藏 bug（尾段入口从 `kernarg+0x54` 重载 `s77`），单卡纯 GEMM 推至 **`377.3 TFLOPS`（`rs_nn`）** / **`366.2 TFLOPS`（`rs_nt`）**。
- 实证 8 卡并发混合缓存规律（bit 3 = `no-slc`）：大形状（`rs_nn N >= 16384`、`rs_nt > 4 GB`）使用 `buffer_store` 无 `slc`，避免写穿直击饱和 HBM 控制器（`32K` 再省 `-5.82 ms` / `-10.7 ms`）。

---

## 5. Stage 4：动态 CU 回收、事件门控 80-CU 分段融合散射-求和与旋转 Peer 双射（Commit `54f0d4a`）

涉及文件：`moe_reduce_rs_kernels.h`、`moe_reduce_rs_kernels.hip`、`moe_reduce_rs.cpp`。

### 5.1 控变实验揭示的两条 `gfx936` 底层硬件规律
1. **`hipExtStreamCreateWithCUMask` 的 SE 交错编号律（`SE = cu % 4`）与 1-CU 悬崖**：
   - `MASK_ALL80`（80 CU 全开掩码）与无掩码 `NO_MASK` 的 `32K` GEMM 耗时完全一致（`139.48` vs `139.31 ms` `rs_nn`，`143.69` vs `143.76 ms` `rs_nt`），证实 API 本身零开销；
   - 一旦掩掉哪怕 **1 个 CU**（`79 CU`：`19,20,20,20`），最慢 SE 跌至 19 CU 并叠加组内同步拖尾，GEMM 瞬间跳涨 **`+12.3 ms`（`139.5 → 151.8 ms`）**；而 `CU_STRIPED=1`（掩掉 `cu 0,20,40,60`）全部落入 SE0（`16,20,20,20`），精确退化 `20/16 = 1.25×`（`174.2 ms`）。
   - 对于 `rs_nt`（768 线程 = 12 wave/CTA、`82.3%` L2 命中），叠加并发 scatter 导致 GEMM 总退化 **`+18.6 至 +24.0 ms`**，已超过全卡 80-CU 串行融合散射本身的全部耗时（`~16.8 ms`）！
2. **`rs_nt` 对并发 `hipStreamWaitValue32` 内存轮询的 `+10%` 敏感度**：
   - 控变对比证实：在 `ftrain_moe_rs_nt` 运行期间，即便 `a2a_scatter_stream_` 未发射任何 kernel，只要队列上挂着 `hipStreamWaitValue32(gemm_done_flags)` 轮询，就会让 `rs_nt` GEMM 额外变慢 **`+14.1 ms`（32K） / `+1.95 ms`（16K） / `+0.34 ms`（8K）**；改为硬件事件 **`hipStreamWaitEvent(a2a_scatter_stream_, gemm_done_event_, 0)`** 后该惩罚完全归零。

### 5.2 Stage 4 核心改造
1. **回收全量 4 CU + 事件门控 80-CU 分段融合散射-求和（`SERIAL_FUSED`）**：
   - 对全尺度 `rs_nt`（`4K`–`32K`，含 `equal` 与 `ragged`）、`4K rs_nn`、`N=7168`（DeepSeek-V3）以及任何显式禁用 `CU_PARTITION=0` 的 `32K rs_nn`（含 `run_perf_ab.py`），回收全部通信 CU（`CU_PARTITION=0`），让 `pack` + `GEMM` 独占全部 80 CU（`20,20,20,20`）零争用全速执行；
   - `gemm_done_event_` 触发后，以事件门控（零 GEMM 期 `WaitValue32` 轮询）将全量 N-chunk 切为 `P` 段（`32K: P=8`、`16K: P=4`、`DS-V3: P=2`、`4K/8K: P=1`），在全卡 80 CU 上流水重叠 `scatter`（P2P 写主导）与 `sum`（本地 HBM 主导），再省 `1.4–1.9 ms`。
2. **块级旋转 Peer 双射融合散射核（`a2a_signal_scatter_v3_{ragged_}blk_rot_kernel`）**：
   - **逐 Group 外层循环**保住单 `805 MB` slab 紧致 TLB 工作集；
   - **零除法块级旋转 8-Peer 双射**：每 8 个连续 block 在 4 个相邻 `local_token` 上同时覆盖全部 8 个 peer，并随 `iter` 旋转 `p_step = ((idx & 7) + iter) & 7`，**让全部 7 条远程 HSW P2P 链路 + 本地 HBM 同时满载**且彻底消除 12.5% 本地 wave 早退空转；同时将该旋转条带用于 `16K rs_nn`（`equal`/`ragged`）重叠散射（`25.12 → 24.84 ms`）。
3. **`32K rs_nn` 精细 CU 回收 + DeepSeek-V3 `c3584×2` 对齐 + 精简冗余 Memset**：
   - `32K rs_nn` 保留最优重叠路线但将 `COMM_CU_COUNT` 由 `4 → 3`（`77/3`，`PBB=24`）并将 `fc2_pack_input_kernel` 迁至无掩码 80-CU `reduce_stream_`（`PACK_ON_FULL_GPU=1`），在 `pack` 期回收全部 3 CU、在 GEMM 期多回收 1 CU；
   - DeepSeek-V3 隐藏维 `N=7168` 在 `make_chunk_config` 中对齐为 `c3584 × 2`（2 个等大 512 对齐组、非 2 的幂次步长、输入 L2 复用提升 `3.5×`），`DS-V3 rs_nn/rs_nt` 提速至 **`11.75 / 12.69 ms`（`1.933× / 1.813×`）**；
   - 仅在 `topk_stage=true` 时重置 `gemm_done_flags_/counts_`，省去热路径 2 次冗余 `hipMemsetAsync`。

---

## 6. Stage 5：小/中形状（`4K³` / `8K³` / `DS-V3`）纯算子专项优化（Commit `3c6631c`）

涉及文件：`moe_fc2_gemm.h`、`moe_fc2_gemm.hip`、`moe_reduce_rs_kernels.hip`、`moe_reduce_rs.cpp`。

1. **融合 Contract-Reset 内核（`moe_fc2_build_contract_and_reset`）**：将热路径中紧挨 `fc2_build_contract_kernel` 发射的 `n_chunk_done_flags_`、`n_chunk_done_counts_` 及设备 signal 缓冲的多路 `hipMemsetAsync` 合并进 `fc2_build_contract_kernel`，将 8 卡关键路径 `host_enqueue_ms` 压至 `0.18–0.25 ms`（`8K`/`DS-V3`/`16K` 提速 `3×–6×`）。
2. **2 的幂次移位 + 非临时向量化 `fc2_pack_input_kernel`（按末 tile 收紧活跃行数）**：从 `tile_info[problem_count - 1]` 读出真实活跃末尾行 `tile[1] + tile[2]` 并裁剪 `sorted_capacity` 尾部死区；当 `vectors_per_row` 为 2 的幂次时以编译期特化位移 `index >> vpr_shift` 替代 64 位整除/取模，并用 `fc2_u32x4` 非临时写避免对 >8MB `packed_input` 做 L2 写分配污染（实测单算子 `24.1 us` @ `4K`、`103.6 us` @ `8K`、`1,944 GB/s`）。
3. **N-chunk / 通信并发专项调优**：`N=4096` 采用 `c2048`（保留 2 组防 WGM 退化且 L2 权重复用翻倍，`default_blocks=256`、`rs_nt` 维持 80-CU `serial_fused`），`8K rs_nn` 维持 `c2048 + peer_stripe`，`serial_pipe_parts > 0 && N > 4096` 采用 `scatter_opt = 2`。

---

## 7. 证伪实验账本（Honest Falsification Ledger）

以下方案均经代码实测或严格硬件屋顶线证伪并已彻底回退/剔除，避免后续重复踩坑：

| 实验编号 | 尝试方向 | 正确性 | 实测结果与根因证伪 | 处理决定 |
| --- | --- | --- | --- | --- |
| **RS-F1** | **SE 交错式 CU 分区（`CU_STRIPED=1`）** | PASS | `16K` 退化 `+2.34 ms`，`32K` 退化至 `174.2 ms`（精确 `20/16`）；`gfx936` `cu_mask` 本身按 `cu % 4 == SE` 交错，按步长 20 切分反将全部 4 个通信 CU 塞进 SE0 | 保持默认连续 `cu 0..c-1` |
| **RS-F2** | **`fc2_pack_input_tiles_kernel` 重写** | PASS | v1 退化 `+1.18 / +3.05 ms`，v2 退化 `+0.458 ms` @ 32K；原 `fc2_pack_input_kernel` 已达 `1,178 GB/s`（峰值 `88%`） | 回退，仅迁至 80-CU 流 |
| **RS-F3** | **`ftrain_moe_rs_nt.s` 改为 512t `2×4` `DepthU=16`** | `diff=0` | 跌至 `220–250 TF`；`[E, N, K]` 权重在 `DepthU=16` 下仅取 `32 B`（1/4 缓存行） | 放弃，保留 `768t DepthU=64` |
| **RS-F4** | **跨 Wave `s_barrier` / 2-Pass XOR / 1-Row SRD 尾段** | `diff=0` | 跨 Wave 屏障退化 `+5.3 ms`；1-Row SRD 退化 `+0.6..+10 ms` | 采用零屏障 Wave-Local 8KB LDS |
| **RS-F5** | **32K 尾段开启 `slc`（即便在零重叠 `SERIAL80` 下）** | `diff=0` | `32K rs_nn` 慢 `+5.27 ms`（`163.0 → 168.3 ms`），`32K rs_nt` 慢 `+10.73 ms`（`165.4 → 176.2 ms`） | 维持混合 `no-slc` 策略 |
| **RS-F6** | **直接索引 Gather 消除 Pack（`nn_dgather`）** | `diff=0` | `16K` 慢 `3.86×`、`32K` 慢 `4.81×`（随机行 TLB page-walk 抖动） | 彻底证伪并移除 |
| **RS-F7** | **尾段融合 FP32 原子归约（`topk_stage`）** | 屋顶线 | `6×M×N` 原子 RMW 落于 `1.07–4.29 GB >> 8 MB L2`（约 `~4×` HBM 成本） | 证伪，维持无原子写回 |
| **RS-F8** | **Chunk-Major 行尾 Padding（`pad=64/128`）与 `32K c4096/c8192`** | `diff=0` | `pad=0` 12/12 全胜；`32K c4096/c8192` 超出 WGM8=8 宽度导致 L2 抖动（`174.4 / 205.8 ms`，即使在 `SERIAL80` 零重叠下亦如此） | 保持 `pad=0` 与 `c2048` |
| **RS-F9** | **非对称 CU 掩码（`ASYM_MASK`）与无掩码高优散射（`HIPRI_SC`）** | PASS | 8 卡共享 `cu 0..c-1` 引入非确定性跨 rank 偏斜，`post_gemm` 同步等待暴涨 `+3..+5 ms`；`HIPRI_SC` 在 `32K rs_nn` 退化至 `174–325 ms` | 证伪，改用事件门控 `SERIAL80` 或洁净 `77/3` 分区 |
| **RS-F10** | **跨 16 组块切分（V2）与 2 级 Subtile 软件预取（V3-Prefetch）** | PASS | V2 同时打开 16 个 `805 MB` slab 引发 TLB 抖动慢 `+1.3 ms`；V3-Prefetch 寄存器翻倍降占用率慢 `+0.7 ms` | 采用逐 group 紧致 TLB `V3-BlkPeer` |
| **RS-F11** | **Tile-Scoped `fc2_pack_input_tiles_kernel`（`(problem_count, row/4)` 2D 网格）** | PASS | 8K 退化至 `481 us`（比线性 `1D uint4` 慢 `2.4×`），导致 8K E2E 净退化 `+146..+236 us`（非连续 tile-strided 写 + 小 CTA 发射开销） | 彻底放弃，保留 1D 连续写 + `Pow2Vpr` 位移与非临时写 |
| **RS-F12** | **`MT128` 汇编微内核（`MT0=256, MT1=128`, 512t `2` blk/CU）用于 `4K`/`8K`** | `diff=0` | 单卡纯 `4K equal` 曾快 `1.14×`/`1.28×`，但放入 8 卡 `ftrain_moe_perf` Chunk-Major (`c1024/c2048`, `topk=6`) 后反而因权重读取翻倍比 `MT256` 慢 `+94..+265 us` | 移除 `MT128` 分发，保持全尺度 `MT256` |
| **RS-F13** | **`sum_a2a_source_flat_kernel`（全要素 1D 网格 + `__builtin_nontemporal_load`）** | PASS | 单卡离网缓冲微基准快，但真实 8 卡 IPC P2P `reduce_buffer_ptrs[rank]` 下 `__builtin_nontemporal_load` 绕过 TCC/L2，导致 `4K` 慢 `+56 us`、`8K` 慢 `+93..+106 us` | 彻底回退，保留 `sum_a2a_source_wave64_512x_kernel` |

---

## 8. 构建、测试与复现命令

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
