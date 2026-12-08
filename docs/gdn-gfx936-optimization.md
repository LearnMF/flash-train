# GDN（Gated DeltaNet v1）在海光 `gfx936` 上的算子级性能优化技术报告

> **适用范围**：本报告记录 `feat/gdn-gfx936-opt` 分支基于上游 `origin/zhipu`（`c6a7e15`）对 **GDN（Gated DeltaNet v1, BF16）前向 + 反向全链路** 在海光 BW1000（`gfx936`, 64 GiB HBM, 80 CU）上完成的 **10 步纯算子级优化**（`46c0e9d` → `b040099`），不涉及任何 Megatron-LM 或训练框架层调度改动。  
> **方法论依据**：全程遵循《HCU 算子性能优化教程（总论）》的分层屋顶模型（Ch 4）、三层极限建模 `T_theory → T_split → T_full → T_meas`（Ch 6）、单核瓶颈剖析（Ch 8）、多核融合消除中间写回（Ch 9）与四项停机判据（Ch 11）。

---

## 1. 核心优化结论总览

### 1.1 目标硬件校准屋顶（BW1000 / `gfx936`）

| 硬件子系统 | 架构规格 | 教程 Ch 4.2 实测标定峰值 | 本报告利用率归一化口径 |
|---|---|---|---|
| **CU / SIMD / Wave** | 80 CU × 4 SIMD × 64 lanes，256 VGPR/SIMD，64 KB LDS/CU | 1.45–1.49 GHz | `GRBM_GUI_ACTIVE` 周期归一化 |
| **HBM 显存带宽** | 64 GiB HBM，读写混合有效带宽 | **1.34 TB/s**（混合 R/W ≈ 1.26 TB/s） | `u_HBM = (HBM_MB / 1.34) / T_meas` |
| **L2 Cache 带宽** | TCC 统一二级缓存 | **6.10 TB/s** | `u_L2 = (TCC_REQ × 64B / 6.10e6) / T_meas` |
| **LDS 共享内存** | 64 KB/CU，32 Bank × 4B/bank | **15.24 TB/s** | `u_LDS = (SQ_LDS_IDX_ACTIVE + BC) / (80 × GUI)` |
| **TA 纹理/地址单元** | 80 CU × 1 TA/CU（所有 `global_*` 寻址必经） | **实用饱和线 ≈ 90%** | `u_TA = TA_TA_BUSY_sum / (80 × GUI)` |
| **BF16 矩阵单元（MMAC）** | `v_mmac_f32_16x16x16_bf16`（8192 FLOP/inst） | **476 TFLOPS** | `u_MMAC = (SQ_INSTS_MMOP × 8192) / (476e6 × T_meas)` |
| **FP32 向量单元（VALU）** | 320 SIMD × 64 lanes | **29.7 TFLOPS** | `u_VALU = SQ_ACTIVE_INST_VALU / (320 × GUI)` |

> **关键微架构约束（`gfx936` 实测确认）**：
> 1. `gfx936` **无 `v_cvt_pk_bf16_f32` 指令**（该指令仅 `gfx938` 支持），BF16 打包依赖标量/向量 RNE 位运算序列；
> 2. HIP `__syncthreads()` 在 `gfx936` 上会发射 `s_waitcnt vmcnt(0) lgkmcnt(0); s_barrier`，无条件清空所有在途全局显存预取；
> 3. `__shfl_xor(..., 16/32)` 在 `gfx936` 上编译为 `ds_bpermute_b32`，走 LDS 管线并与 `ds_read/ds_write` 竞争吞吐（而 `off ∈ {1,2,4,8}` 走单周期 `ds_swizzle_b32`）；
> 4. 所有局部指针三元表达式（如 `cond ? ptr_a : ptr_b`）若丢失地址空间属性，LLVM 会退化为通用 `flat_load_dword`，带来高延迟并额外占用 VGPR 对。

### 1.2 端到端优化成果速览（`bw52` HCU1 `TS5V0316050301`，39–40°C，全 16 格正式交错 ABBA）

| 维度 | `origin/zhipu` 基线（`c6a7e15`） | Step 6 中期（`da500b9`） | **最终 Step 10（`b040099`）** | 提升幅度 |
|---|---|---|---|---|
| **Kernel 总数（前+后向，`l2norm=True`）** | 9 核 + 外置 PyTorch L2 多核 | 8 核（独立 `qk_l2norm_rstd`） | **7 核**（L2-norm 零核融合） | 彻底消除重算与 L2 独立核 |
| **HBM 真实流量（`S=8k, H=32`）** | `4,074.4 MB`（不含 PT L2） | `3,382.8 MB`（含融合 L2） | **`3,247.0 MB`（含融合 L2）** | 较基线降 **-20.3%**（含 L2）；较 Step 6 降 `-135.8 MB` |
| **PMC 总核耗时（`S=8k, H=32 / H=16 / H=4`）** | `6,449.9 / — / 2,532.0 µs`（无 L2） | `4,222.2 / 2,424.0 / 1,135.7 µs` | **`3,876.5 / 2,245.0 / 1,050.9 µs`** | 较 Step 6 再降 **-8.2% / -7.4% / -7.5%** |
| **`l2norm=True` 16 格 vs FLA 0.5.2** | `0.65× – 1.10×`（全面落后） | `2.156× – 3.178×` | **`2.301× – 3.429×`**（16/16 格 ≥ 2.30×） | 峰值显存省 **-19.4%**（`8.30 vs 10.30 GiB` @64k/TP1） |
| **`l2norm=True` 16 格 vs `origin/zhipu`** | `1.00×` | `2.797× – 3.253×` | **`2.693× – 3.490×`**（S≥16k 全 ≥ 3.18×） | 峰值显存省 **-37.7%**（`8.30 vs 13.32 GiB`，省 `5.02 GiB`） |
| **`l2norm=False` 16 格 vs FLA / `zhipu`** | `0.98×–1.50×` FLA / `1.00×` | `2.08×–2.93×` / `1.60×–2.48×` | **`2.053×–3.139×` / `1.666×–2.595×`** | 显存 vs FLA **-10.8%**，vs `zhipu` **-0.24%** |
| **`l2norm=True` 相对 `False` 额外开销（64k/TP1）** | `+97.7%`（`97.19 vs 49.16 ms`） | `+5.2%`（`31.06 vs 29.52 ms`） | **`+1.84%`**（`28.57 vs 28.06 ms`） | 融合 L2-norm 几乎“免费” |
| **ELF 审计 / 单测 / FP64 / TP 一致性** | `intra` `scr=28`；缺 L2 融合 | 48/48 `scr=0` | **49/49 `scr=0, flat_mem=0`**；pytest **144/144**；FP64 **18/18**（优于 FLA）；TP 逐比特 **`0.00e+00`** | 零溢出、零精度损失、TP 切分逐比特一致 |

---

## 2. 第一部分：系统性瓶颈分析（三层极限 + PMC 账本 + 硬件 SQTT）

### 2.1 三层极限分析（`T_theory → T_split → T_full → T_meas`）

以典型训练形状 **`B=1, S=8192, K=V=128, H=HV=32 (TP1), BF16, use_qk_l2norm_in_kernel=True`** 为例（单张 `[1, 8192, 32, 128]` BF16 张量大小为 `67.11 MB`，单个 chunk-state `[1, 128, 32, 128, 128]` BF16 状态大小为 `134.22 MB`）：

1. **Layer 1（算法理想极限 `T_theory`）**：
   - 假设存在无限片上 SRAM、全算子单核融合，仅从 HBM 读入输入 `(q, k, v, g, beta, do)` 约 `302 MB`、写出输出与梯度 `(o, dq, dk, dv, dg, dbeta)` 约 `302 MB`，总字节 `≈ 604 MB`，`T_theory@1.34TB/s ≈ 451 µs`。
   - 由于 `h`（`134.2 MB`）、`dh`（`134.2 MB`）及前向激活 `(w, vn, A, gc)` 远超单 CU 64 KB LDS 与 L2 容量，且前/反向跨 autograd 边界，必须按 7 阶段拆分。
2. **Layer 2（7 核拆分流量极限 `T_split`）**：
   - 经 Step 1–9 消除反向重算、合并 `bwd_dqkwg` 为单 CTA 全 K、并彻底融合 `qk_l2norm_rstd` 后，7 个 kernel 的 HBM 读/写流量降至 **`3,247.0 MB`（读 `2,200.9` + 写 `1,046.1 MB`）**，已逼近 7 核拆分的不可约张量读写下界（`T_hbm@1.34TB/s = 2,423.1 µs`；按混合读写有效带宽 `1.26 TB/s` 为 `2,577.0 µs`）。
3. **Layer 3（硬件全资源上限 `T_full`）与实测 `T_meas`**：
   - 按教程 Ch 6.2/6.3 对每个 kernel 实测 `u_HBM / u_L2 / u_LDS / u_TA / u_VALU / u_MMAC`，取各硬件管线最短物理时间的最大值 `T_full = max(T_hbm, T_l2, T_lds, T_ta@90%, T_valu, T_mmac)`，得到 **空转因子 `O_idle = T_meas / T_full`** 与 **可分析间隙 `gap = T_meas - T_full`**。

### 2.2 逐核 Ch 6 `T_full` 硬件利用率对照表（`S=8192, l2norm=True`）

#### (a) `H=32`（TP1，满 80 CU）：`origin/zhipu` → Step 6 → 最终 Step 10

| Kernel（最终 7 核） | `origin/zhipu` 无 L2 (`µs`) | Step 6 (`µs`) | **Step 10 `T_meas` (`µs`)** | 实测 HBM (`MB`) | `u_HBM` | `u_L2` | `u_LDS` | `u_TA` | `u_VALU` | `u_MMAC` | **`T_full` (`µs`)** | **`O_idle`** | `BC/I`（基线→终版） | 主瓶颈判定 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `qk_l2norm_rstd` | *(PT L2 ~6.1ms)* | `114.1` | **已融合（`0`）** | `0`（省 `136.2`） | — | — | — | — | — | — | — | — | — | Ch 9 核融合彻底消除 |
| `gdn_intra_kernel` | `530.4 + 459.2`*(重算)* | `473.3` | **`360.6`** | `305.7` | **63.3%** | 16.8% | 55.9% | 59.7% | 11.3% | 5.3% | `239.1` | **1.51×** | `2.21 → 2.02` | HBM + 3-CTA/CU 求解同步 |
| `gdn_state_h_bv64` | `614.1 + 614.1`*(重算)* | `560.6` | **`557.8`** | `404.8` | 54.2% | 16.9% | 50.6% | 47.3% | 5.5% | 6.5% | `302.1` | **1.85×** | `4.29 → 2.51` | 128-chunk 串行递推链 |
| `gdn_chunk_o` | `370.9` | `372.1` | **`377.3`** *(含 `q_rstd`)* | `405.9` | **80.3%** | 15.4% | 35.5% | **77.9%** | 8.9% | 7.8% | `326.5` | **1.16×** | `1.28 → 1.25` | **HBM + TA 双饱和** |
| `gdn_bwd_dv_local` | `253.6` | `268.6` | **`253.6`** | `271.6` | **79.9%** | 16.3% | 35.3% | 61.3% | 10.8% | 4.4% | `202.7` | **1.25×** | `6.38 → 1.87` | **HBM 饱和** |
| `gdn_bwd_dhu_bv64` | `932.3` | `780.0` | **`745.1`** | `540.9` | 54.2% | 17.9% | 38.2% | 56.8% | 6.6% | 7.3% | `470.2` | **1.58×** | `9.46 → 2.84` | 128-chunk 串行递推链 |
| `gdn_bwd_dqkwg` | `1,894.9` | `952.3` | **`899.5`** | `809.6` | **67.2%** | 12.3% | 51.3% | **82.1%** | 9.2% | 7.9% | `820.3` | **1.10×** | `2.11 → 1.36` | **TA 饱和（91% 实用上限）** |
| `gdn_bwd_wy` | `780.5` | `701.3` | **`682.6`** | `508.6` | 55.6% | 14.6% | 50.6% | 49.6% | 10.1% | 9.3% | `379.5` | **1.80×** | `1.11 → 0.95` | 1 wave/SIMD 不可约活跃态 |
| **合计（`H=32`）** | **`6,449.9`** *(无 L2)* | **`4,222.2`** | **`3,876.5`** | **`3,247.0`** | **62.5%** | — | — | — | — | — | **`2,740.5`** | **1.41×** | — | `O_idle: 1.58× → 1.41×` |

#### (b) `H=16`（TP2，自适应 `BV=32`）与 `H=4`（TP8，自适应 `BV=16`）最终 Ch 6 `T_full` 账本（`S=8192, l2norm=True`）

| Kernel | `H=16` `T_meas` (`µs`) | `H=16` HBM (`MB`) | `u_HBM` / `u_TA` | `T_full` / `O_idle` | `BC/I` / `L2%` | `H=4` 基线→终版 (`µs`) | `H=4` `u_HBM` / `T_full` | `H=4` `BC/I` / `L2%` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gdn_intra_kernel` | `192.8` | `152.8` | 59.2% / 54.1% | `116.0` / 1.66× | `2.02` / 15.7% | `169.4 → 66.6` | 42.9% / `28.5` | `2.02` / 5.3% |
| `gdn_state_h` (`BV=32/16`) | `406.1` | `202.4` | 37.2% / 48.7% | `219.9` / 1.85× | `1.22` / 57.2% | `1,133.5 → 268.3` | 14.1% / `79.5` | `1.04` / 74.0% |
| `gdn_chunk_o` | `199.0` | `202.9` | **76.1% / 71.8%** | `158.8` / **1.25×** | `1.25` / 13.9% | `60.8 → 63.2` | **59.9%** / `37.9` | `1.25` / 4.4% |
| `gdn_bwd_dv_local` | `134.7` | `135.8` | **75.2%** / 55.4% | `101.3` / **1.33×** | `1.87` / 19.3% | `49.1 → 46.1` | **55.0%** / `25.3` | `1.87` / 6.2% |
| `gdn_bwd_dhu` (`BV=32/16`) | `495.7` | `270.0` | 40.7% / 57.6% | `317.2` / 1.56× | **`0.96`** / 60.0% | `824.5 → 361.1` | 14.0% / `103.1` | **`0.66`** / 76.2% |
| `gdn_bwd_dqkwg` | `455.4` | `404.8` | **66.3% / 77.2%** | `390.4` / **1.17×** | `1.36` / 9.7% | `163.5 → 129.9` | **58.1%** / `75.5` | `1.36` / 3.3% |
| `gdn_bwd_wy` | `361.3` | `254.3` | 52.5% / 47.5% | `190.7` / 1.89× | **`0.95`** / 17.1% | `131.2 → 115.7` | 41.0% / `48.0` | **`0.95`** / 15.2% |
| **合计** | **`2,245.0`** | **`1,623.1`** | **54.0%** | **`1,494.3` / 1.50×** | — | **`2,532.0 → 1,050.9`** | **28.8% / `397.9`** | — |

### 2.3 硬件 SQTT 指令流水线前后对比（`hipprof --sqtt --sqtt-type 1`, `S=8192`）

| Trace 样本 | 基线 `origin/zhipu`（cyc/wave & 关键停顿） | Step 6（`da500b9`） | **最终 Step 10（`b040099`）** | 关键指令管线变化 |
|---|---|---|---|---|
| `H32_intra` | `399,701 cyc`（16w/CTA, 2 CTA/CU; `wait_vm=18.4%`, `buffer_store(scratch)=117 inst/w`） | `343,120 cyc`（16w/CTA; **`barrier=54.3%`**, `wait_vm=5.0%`, `scr=0`） | **`523,135 cyc`（4w/CTA, 3 CTA/CU=24w/2SE; `barrier=23.9%`）**，墙钟 **`474 → 360 µs (-24%)`** | `barrier` 占比暴降 **-30.4 pp**，单 CU 并发 CTA 从 2 升至 3，消除 4 KB `sD` 与全部 scratch 写 |
| `H32_state_h` | `914,000 cyc`（`wait_vm=6.3%`, `BC/I=4.29`） | `834,650 cyc`（`wait_lgkm=19.0%`, `global_load_dword=1.8%`） | **`832,871 cyc`**（`wait_lgkm=18.0%`, `BC/I=2.51`, `flat=0`） | `swzK` + wave 拆分标量 + `saddr` 消除 64b VGPR 指针算术 |
| `H32_bwd_dhu` | `1,373,326 cyc`（`wait_lgkm=25.7%`, `wait_vm=7.0%`, `BC/I=9.46`） | `1,167,706 cyc`（`wait_lgkm=11.8%`, `global_load_dword=11.0%`） | **`1,088,022 cyc`（较基线 `-20.8%`）**，`wait_lgkm=9.0%`, `global_load_dword=0%` | 标量双缓冲 + wave 拆分将 `125k cyc` 冗余标量读清零，`wait_lgkm` 降 **-16.7 pp** |
| `H32_bwd_dv_local` | `379,942 cyc`（`wait_lgkm=14.1%`, `ds_write_b16*=8.1%`, `BC/I=6.38`） | `383k cyc`（`BC/I=6.36`） | **`384,047 cyc`**（`wait_lgkm=6.3%`, `ds_write_b16*=2.3%`, `BC/I=1.87`），墙钟 **`269 → 254 µs`** | 0 冲突 `swz64_dv` 将 LDS 写冲突停顿削减 **-71%**，`wait_lgkm` 砍半 |
| `H32_bwd_dqkwg` | `1,338,657 cyc`（`wait_vm=32.7%`, `smem=11.0%`） | `704,926 cyc`（`wait_vm=10.0%`, `BC/I=2.98`） | **`677,149 cyc`（较基线 `-49.4%`）**，`wait_lgkm=8.6%`, `BC/I=1.36` | 单 CTA 全 K + `swz32_k` 4-pass XOR 将 `BC/I` 再砍 **-54%**，`u_TA` 推至 **82.1%** |
| `H32_bwd_wy` | `571,476 cyc`（`wait_vm=19.8%`, `wait_lgkm=17.9%`） | `522,488 cyc`（`wait_vm=4.6%`, `wait_lgkm=22.7%`） | **`510,492 cyc`（较基线 `-10.7%`）**，`v: 236 → 227` | 合并 `dA` + 5 组 GEMM ping-pong 预取 + 提前发射 `load_slice/dki` |
| `H16_state_h` / `bwd_dhu` | *(基线仍跑 `BV=64` 仅 32/80 CU)* | `614,192` / `767,216 cyc` | **`601,192`** / **`740,625 cyc`**（`BC/I=1.22 / 0.96`, `flat=0`, `ds_bpermute=0`） | 1-wave CU 匹配 `BV=32` + 0 冲突 `swz64` + 零 `ds_bpermute` |
| `H4_state_h` / `bwd_dhu` | `839,221` / `~1,220k cyc`（仅 8/80 CU） | `424,128` / `569,396 cyc` | **`400,683` (`-52.3%`)** / **`528,880 cyc`**（`wait_lgkm=9.5%`, `BC/I=0.66`） | 自适应 `BV=16`（32 CU 并发）+ `swz64` 将 `BC/I` 从 `9.46` 降至 **`0.66`** |

---

## 3. 第二部分：优化手段全景拆解（HIP 层面 vs 指令层面）

### 3.1 HIP 层面与指令层面优化手段对照矩阵

| 优化维度 | HIP / 算法与线程块层面（Kernel Architecture & CTA） | 指令 / 硬件流水线层面（`gfx936` AMDGCN ISA） |
|---|---|---|
| **跨核融合与访存削减** | 前向保存 `(h, w, vn, A, gc)` 消除反向 2 核重算；反向 workspace 生命周期别名复用；`qk_l2norm_rstd` 融合进 `intra` 对角块与 `chunk_o` 寄存器，8 核缩为 7 核；原生 BF16 `beta/dbeta` 与融合 `dq/dk` L2-norm 反向。 | 复用 `v_mmac_f32_16x16x16_bf16` 的 FP32 累加器对角元直接计算 `||k||²`（0 额外指令/读）；`chunk_o` 复用寄存器 `qa[KT16]` 通过 2 次 `__shfl_xor(16/32)` + `v_rsq_f32` 求 `q_rstd`。 |
| **Occupancy 与 CTA 调度** | `state_h`/`bwd_dhu` 按 `B*HV` 动态选择 `BV ∈ {16, 32, 64}` 实现 1-Wave CU 匹配（`<= 80`）；`bwd_dqkwg` 改为单 4-wave CTA 全 K 消除重复读；`intra` 由 16w/CTA 2 CTA/CU 重构为 4w/CTA 3 CTA/CU（删 4 KB `sD` 将 LDS 压至 `21,504 B`）。 | `__launch_bounds__(256, 3)` 约束编译器将 `intra` 8 个实例化全控制在 `v <= 83, scr = 0`；`#pragma unroll 1` 消除 `bwd_dhu_bv64<128,false>` 的 `scr=72` 溢出；`asm volatile("" : "+v"(s1))` 锚定变量阻止 LLVM 跨 barrier 下沉造成 `scr=32`。 |
| **内存延迟隐藏与同步** | 全流水线双缓冲（`cur/nxt` 切片、双缓冲标量 `sG[2]/sKr[2]/sQr[2]`）；提前发射 `load_slice(s+1)` 与 `dki`；`intra` 利用 wave-local `sRA` 暂存做 16B 对齐写回。 | 用内联汇编 `lds_barrier()`（`s_waitcnt lgkmcnt(0); s_barrier`）替换 HIP `__syncthreads()`，避免强制发射 `vmcnt(0)`；同 wave 暂存改用 `__builtin_amdgcn_wave_barrier()` 消除全 CTA `s_barrier`；5 组 GEMM 跨迭代 ping-pong `ds_read_b64` 掩盖 1-wave/SIMD 20 周期 LDS 延迟。 |
| **LDS Bank 冲突消除** | 按访问步长设计循环不变 XOR swizzle：`swz64`（`BV=16/32` 串行核）、`swzK(h8)`（`BV=64` 串行核）、`swz32_k`（`bwd_dqkwg` 4-pass 含 `(r>>5)&3`）、`swz64_dv`（`bwd_dv_local`）；`bwd_wy` 序言预置 `sAp` 置换表。 | 精确对齐 `ds_read2_b64` 双 8B 发射与 32-bank 分布；消除主循环内 `ds_bpermute_b32` 改用零冲突 `ds_write_b16`（串行核 `ds_bpermute = 0`）；`BV=64` 保留 `sU` 128B 合并写与 `ds_read2_b64` 避免退化。 |
| **寻址与标量/向量化指令** | CTA 内跨 wave 拆分标量加载（Wave 0/1/2/3 分担 `g/beta/k_rstd/q_rstd/planes`）；直接索引 `__restrict__` 核参数指针，禁止三元混合指针赋值。 | `__builtin_amdgcn_readfirstlane(tid >> 6)` 强制 `wave` 驻留 SGPR；CTA 统一 SGPR 基址 + 32-bit `uint32_t` 字节偏移（`dga_b`）生成 `global_load_* saddr` 指令，消除 64-bit `v_add_co_u32 + v_addc_co_u32` 并省 12+ VGPR；全 49 核实现 **`flat_load/store = 0`**。 |

---

### 3.2 十步迭代优化逐项详解（每步拆分为「HIP 层面」与「指令层面」）

#### Step 1（`46c0e9d`）：前向状态保存 + 反向工作区别名复用 + K-first `h0/ht` 契约修复
- **改动文件**：`python/flash_train/torch/gdn.py`、`src/primitive/hygon/gdn/gfx936/bf16/flash_train_gdn_bwd_entry.hip`、`state_transpose.hip`
- **（一）HIP / 算法与线程块层面**：
  - 上游 `origin/zhipu` 在反向 `flash_train_gdn_chunk_bf16_backward_launch` 中完整重跑了一遍 `gdn_intra_kernel` + `gdn_state_h_kernel`（`H=32/8k` 浪费 `1,073 µs` 与 `827 MB` HBM）。Step 1 新增 `saved_forward` / `saved_backward` 路径，前向一次落盘 `(h, w, vn, A, gc)` 供反向直接消费，彻底砍掉反向重复计算。
  - 在反向 workspace 布局 `saved_bwd_layout` 中按生命周期复用内存（`w` 在 `bwd_dhu` 读完后原地复用为 `dw`，`dv_local` 与 `du` 按阶段别名复用），使 `l2norm=False` 下的峰值显存不增反降（`8.29 vs 8.31 GiB`，`-0.24%`）。
  - 统一 `h0/ht/dh0` 的 K-first 布局转换逻辑，修复多 batch 与非零初始状态边界。
- **（二）指令 / 硬件流水线层面**：
  - 直接省去反向中整套 `gdn_intra_kernel` 与 `gdn_state_h_kernel` 的全部硬件发射、MMAC 与 HBM 事务，单步即将 `H=32/8k` 总核数由 9 降至 7（`l2norm=False`），HBM 写/读总流量减少 `~827 MB`。

#### Step 2（`9fc5b13`）：融合 `use_qk_l2norm_in_kernel=True` 与原生 BF16 `beta`/`dbeta`
- **改动文件**：`flash_train_gdn_chunk_parallel.{h,hip}`、`flash_train_gdn_state_h.{h,hip}`、`flash_train_gdn_bwd_dhu.hip`、`flash_train_gdn_bwd_dqkwg.hip`、`flash_train_gdn_bwd_wy.hip`、`flash_train_gdn_bwd_entry.hip`
- **（一）HIP / 算法与线程块层面**：
  - 上游 `origin/zhipu` 不支持核内 QK L2-norm，开启 `use_qk_l2norm_in_kernel=True` 时必须外置 PyTorch `q.float() * rsqrt(...)`，引发多轮 FP32 全张量读写与 64k/TP1 下 `+5.02 GiB` 额外显存（耗时暴增 `+6.1 ms`）。
  - Step 2 改为**只存 FP32 倒数范数标量** `q_rstd / k_rstd`（`[B, S, H]`，`H=32/8k` 仅 `1.05 MB × 2`），不落盘归一化后的 `q_norm / k_norm` 大张量；在前/反向所有 7 个消费 `q/k` 的 kernel 内部将缩放因子 `q_rstd / k_rstd` 融合进标量门控（`e_t * q_rstd`, `beta * e_t * k_rstd`），并在反向 `bwd_dqkwg`/`bwd_wy`/`groupsum` 尾声原地执行 FP32 链式求导 $dx = r \cdot g - r^3 (g \cdot x) x$。
  - 同时为 `beta` 与 `dbeta` 增加原生 `uint16_t*` BF16 入口，消除 Python/C++ 侧 3 次 `BF16 ↔ FP32` 独立拷贝 kernel。
- **（二）指令 / 硬件流水线层面**：
  - 将逐元素 `q_norm = bf16(q * q_rstd)` 改为在每个 kernel 的 **FP32 累加器尾声或标量因子乘法中融合**，不仅省去整张 `q_norm/k_norm` 的 `global_store_dwordx4 + global_load_dwordx4`，还**消除了 FLA 0.5.2 中的二次 BF16 截断误差**（这也是最终 18 组 FP64 评测中我们的 `l2norm=True` 精度普遍高于 FLA 的根本原因）。
  - 在 `bwd_wy`/`bwd_dqkwg` 尾声利用现有 `rsum4`（2 次 `__shfl_xor(16/32)`）与寄存器内已驻留的 `q/k` 完成点积 `dot(dx, x)`，零额外全局读。

#### Step 3（`a5d6806`）：自适应 `BV ∈ {16, 32, 64}` 串行递推核（1-Wave CU 匹配 + Swizzled LDS + 零循环内 `vmcnt(0)`）
- **改动文件**：`flash_train_gdn_state_h.hip`、`flash_train_gdn_bwd_dhu.hip`
- **（一）HIP / 算法与线程块层面**：
  - `state_h` 与 `bwd_dhu` 沿 `NT = S / 64` 存在强串行依赖，Grid 只能沿 `B * HV * (V / BV)` 展开。上游固定 `BV = 64` 在 TP2（`H=16 → 32` CTA）、TP4（`H=8 → 16` CTA）、TP8（`H=4 → 8` CTA）下导致 80 CU 严重欠载。
  - 新增 `BV ∈ {16, 32, 64}` 模板与 **1-Wave CU 匹配调度策略**：
    - `B * HV * (V/64) >= 80`（或 `> 40` 如 TP1 `H=32` → `64` CTA）选 `BV = 64`；
    - `B * HV * (V/32) <= 80`（如 TP2 `H=16` → `64` CTA）选 `BV = 32`；
    - 更小 head 数（TP4 `H=8` → `64` CTA，TP8 `H=4` → `32` CTA）选 `BV = 16`；
    将 TP8 的并发 CTA 从 8 提升至 32（4×），`H=4` 下 `state_h` 耗时暴降 `-49.5%`、`bwd_dhu` 暴降 `-53.7%`。
  - `BV=16/32` 采用 2 缓冲全局预取 + 寄存器直传 `u / v_new` + 无分支主循环。
- **（二）指令 / 硬件流水线层面**：
  - 彻底清除 chunk 递推主循环内的 `s_waitcnt vmcnt(0)`：仅在消费下一 chunk 的寄存器数据前由硬件依赖或 `lds_barrier()` 同步 LDS，使下一 chunk 的 `global_load_dwordx4` 全程与当前 chunk 的 `v_mmac_f32_16x16x16_bf16` 重叠。
  - 引入按 bank 异或的 LDS 布局，消除上游 `bwd_dhu` 高达 `BC/I = 9.46` 的严重 LDS bank 冲突。

#### Step 4（`933cfd0`）：单 CTA 全 K `gdn_bwd_dqkwg` + 融合 `dq` L2-Norm 反向
- **改动文件**：`flash_train_gdn_bwd_dqkwg.hip`、`flash_train_gdn_bwd_entry.hip`
- **（一）HIP / 算法与线程块层面**：
  - 上游 `bwd_dqkwg` 按 K 维拆成 2 个 CTA（`grid = 8192`, `dg_planes = 2`），导致每个 chunk 的 `do, vn, h, dh, gc` 被两个 CTA 重复从 HBM 读取，且额外写出双份 `dg_planes`（`H=32/8k` 耗时 `1,894.9 µs`）。
  - 重构为 **单 4-wave CTA 独占全 `K=128` 列**（`grid: 8192 → 4096`, `dg_planes = 1`），`h/dh/do/vn` 只读一遍，同时把 `dq` 的 L2-norm 反向直接融合进 `bwd_dqkwg` 尾声（移除独立 `gdn_bwd_l2norm_inplace` kernel），`bwd_dqkwg` 单步从 `1,894.9 → 920 µs`（**-51.4%**），真实 HBM 流量压至理论下界 `809.6 MB`（读 `607.2` + 写 `202.4 MB`）。
- **（二）指令 / 硬件流水线层面**：
  - 设计循环不变 0-冲突 `swz32(r, c) = r*32 + (c ^ (((r>>1)&7)<<2))`，保证 LDS 地址异或掩码对 `tk` 循环不变量提出，避免循环内重复地址算术。
  - **关键编译器对抗技巧**：单 CTA 全 K 的寄存器压力紧贴 `256 VGPR` 上限（`v=251`），LLVM 默认会将跨 `lds_barrier()` 的局部标量下沉重算，意外触发 `scr = 32` 溢出。通过 `asm volatile("" : "+v"(s1))` 锚定 live-range，成功将全部 4 个实例化压至 **`scr = 0`**。

#### Step 5（`e0a72c9`）：硬件 SQTT 驱动 `lds_barrier()` 预取重叠 + `bwd_wy` `sAp` 预置换 + 消除 `intra` `scr=28`
- **改动文件**：`flash_train_gdn_bwd_wy.hip`、`flash_train_gdn_bwd_dqkwg.hip`、`flash_train_gdn_chunk_parallel.hip`、`flash_train_gdn_bwd_parallel.hip`
- **（一）HIP / 算法与线程块层面**：
  - 在 `bwd_wy` 序言读取 `A` 时，顺带构造置换版行主序 `sAp` 存入 LDS，使后续 `Y = X A^T` 矩阵乘能以连续 8B 向量读替代逐元素标量读（`bwd_wy` 提速 `-21.2%`）。
  - 在 `gdn_intra_kernel` 消除对 `k` 的第二次全局读取（直接从寄存器 `kreg` 装填 `sK`），并在 5 个并行核全面推行显式非阻塞全局预取。
- **（二）指令 / 硬件流水线层面**：
  - **核心 SQTT 发现**：首轮 SQTT 显示 5 个并行核的 `wait_vm` 占比高达 `18%–33%`，反汇编确认 HIP `__syncthreads()` 在 `gfx936` 上会发射 `s_waitcnt vmcnt(0) lgkmcnt(0); s_barrier`，强行阻塞在途 `global_load_dwordx4`！
  - 在仅需同步共享内存处全部替换为内联汇编：
    ```cpp
    __device__ __forceinline__ void lds_barrier() {
        asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    }
    ```
    结果 5 个并行核 `wait_vm` 全面骤降：`bwd_wy: 19.8% → 4.6%`、`bwd_dqkwg: 32.7% → 10.0%`、`intra: 18.4% → 5.0%`、`chunk_o: 16.6% → 10.2%`。
  - `bwd_wy` 序言 `put_A_perm` 仅用 4 次 `__shfl_xor(..., 16)` 换取消除主计算中 **64 条 `ds_read_u16` + 48 条打包 VALU**；相反，在 `put_T` 与 `bwd_dqkwg` 内部去除无谓的 `ds_bpermute_b32`（`2,626 → 0`），避免 LDS 管线拥堵。
  - 修复上游 `gdn_intra_kernel` 的 `scr = 28` 溢出（SQTT `buffer_store_dword: 117 inst/w → 0`）。

#### Step 6（`da500b9`）：硬件 SQTT 驱动串行核清理（零 `ds_bpermute` + 零 `flat_load`）
- **改动文件**：`flash_train_gdn_state_h.hip`、`flash_train_gdn_bwd_dhu.hip`
- **（一）HIP / 算法与线程块层面**：
  - Step 5 后对 `H=16 (TP2)` `bwd_dhu<128,32>` 抓取硬件 SQTT，发现 `BV=16/32` 写入 `sVT/sDT` 时残留 `2,048` 条 `ds_bpermute_b32` 与分支掩码（`wait_lgkm = 20.8%`），同时局部三元指针 `const float* krB = k_rstd ? ... : nullptr;` 破坏了地址空间静态推导。
  - 改为直接转置写入 `sVT/sDT`，并以标量偏移直接索引核参数 `k_rstd`/`q_rstd`。`H=16` 下 `state_h` 降 `-17.8%`、`bwd_dhu` 降 `-26.4%`、`H=16` 整算子降 `-12.4%`。
- **（二）指令 / 硬件流水线层面**：
  - 消除 `2,048` 条高延迟 `ds_bpermute_b32` 改用纯 `ds_write_b16`（串行核全部 18 个实例化达到 **`ds_bpermute_b32 = 0`**）；
  - 消除三元指针退化产生的 `flat_load_dword`（单指令 stall `221–293 cyc/w`），全部编译为纯 `global_load_dword`（**`flat_mem = 0`**）。

#### Step 7（`95ddda8`）：串行核 Wave 拆分标量加载 + `saddr` 32-bit 寻址 + 0 冲突 Swizzle
- **改动文件**：`flash_train_gdn_state_h.hip`、`flash_train_gdn_bwd_dhu.hip`
- **（一）HIP / 算法与线程块层面**：
  - Step 6 后对 `bwd_dhu_bv64` 的 SQTT 揭示 8 个 wave 每个 chunk 都重复加载相同的 64 个标量 `g / k_rstd / q_rstd`，`global_load_dword` 竟占 `11.0%`（`125k cyc/w`）并推高 `u_TA`。
  - 改为 **Wave 0 / 1 / 2 分别负责加载 `g / k_rstd / q_rstd`** 并写入双缓冲 `sG[2][64], sKr[2][64], sQr[2][64]`（`state_h` 单缓冲），标量全局读总量直接下降 **4×–8×** 且零额外 barrier。
  - `BV=16/32` 引入数学证明零冲突的 `swz64` 映射；`BV=64` 保持 `XSTR/KTSTR/VTSTR=68` 与 `sU` 128B 合并写，仅对 K 维引入 `swzK(h8)` 消除主要冲突。`H=32` `bwd_dhu` 从 `780 → 736 µs`（`BC/I: 3.67 → 2.84`），`H=16` `BC/I: 2.06 → 0.96`，`H=4` `BC/I: 2.21 → 0.66`、`state_h` `-5.7%`、`bwd_dhu` `-6.7%`。
- **（二）指令 / 硬件流水线层面**：
  - 用 `__builtin_amdgcn_readfirstlane(tid >> 6)` 明确将 `wave` 锁入 SGPR，结合 CTA 统一 64-bit SGPR 基址 + 32-bit `uint32_t` 字节偏移模板 `dga_b(base, byte_off)`，引导 LLVM 生成 `global_load_dwordx4 v[...], v_off, s[base:base+1]`（**`saddr` 寻址模式**），消灭循环内数百条 64-bit `v_add_co_u32 + v_addc_co_u32` VGPR 指针加法。
  - 在非默认路径 `bwd_dhu_bv64<128, false>`（`DH_VK=false`）用 `#pragma unroll 1` 消除 72B 溢出，确保 18/18 串行核全为 **`scr = 0, flat = 0`**。

#### Step 8（`d2fb17b`）：`bwd_dqkwg` 4-Pass 0 冲突 `swz32_k` + LDS 流水化 & `bwd_wy` `saddr` 降寄存器
- **改动文件**：`flash_train_gdn_bwd_dqkwg.hip`、`flash_train_gdn_bwd_wy.hip`
- **（一）HIP / 算法与线程块层面**：
  - Ch 6 审计显示 Step 6 后 `bwd_dqkwg` 仍有 `BC/I = 2.98`、`u_LDS = 49.2%`。定位根因：`stage_pass` 中 `sHT/sDT` 的 `swz32` 未区分 `r >> 5`（4 个 32 行分段），导致 `ds_write_b16` 发生 8-way 冲突。
  - 将 `swz32_k` 升级为加入 `p = (r >> 5) & 3` 异或项（在 `compute_pass` 中即为编译期常量 `tk >> 1`），把 8-way 冲突降至物理最小 2-way，`BC/I` 从 **`2.98 → 1.36`（`-54.4%`）**；同时在 `tk = 0..kKT-1` 间流水化预读 `sHT/sDT`，`bwd_dqkwg` 耗时从 `952.3 → 893.6 µs`（`-6.2%`），`u_TA` 推升至 **82.1%**（触及 TA 硬屋顶）。
  - `bwd_wy` 引入 8 路 CTA 统一基址 + 32-bit `dga_b` 偏移与 batch-4 LDS 预读，并延迟末 slice 的 `lds_barrier()`。
- **（二）指令 / 硬件流水线层面**：
  - `bwd_wy` 将 8 个每线程 64-bit VGPR 指针替换为 SGPR 基址 + 4 个共享 32-bit VGPR 偏移，直接释放 **12 个 VGPR**（`v: 244 → 232`），为 Step 10 的跨迭代 ping-pong 预取腾出寄存器空间。
  - `bwd_dqkwg` 编译期常量 `tk >> 1` 异或使 `ds_read_b64` 地址偏移零额外 VALU 指令，且保持 4/4 核 `scr = 0`。

#### Step 9（`94ef1bf`）：Ch 9 融合消除 `qk_l2norm_rstd` + 256 线程 3-CTA/CU `gdn_intra` 重构 + `bwd_dv_local` 0 冲突 Swizzle
- **改动文件**：`flash_train_gdn_chunk_parallel.{h,hip}`、`flash_train_gdn_bwd_entry.hip`、`flash_train_gdn_bwd_parallel.hip`
- **（一）HIP / 算法与线程块层面**：
  1. **Ch 9 跨核融合彻底消除 `gdn_qk_l2norm_rstd_kernel`（8 核 → 7 核，`-114.1 µs / -136.2 MB`）**：
     - 观察到 `gdn_intra_kernel` 已经要计算 $M = k k^T$ 的全部下三角块（含对角块），其对角元 $M_{rr} = \|k_r\|_2^2$ 正是 `k_rstd` 所需的精确 FP32 平方和！只需在对角块 MMAC 完成后直接提取 `accD` 对角元求 `rsqrtf(ss + 1e-6f)` 并写出 `k_rstd_out`（零额外全局读、零额外 FLOP、零额外 barrier）。
     - 观察到 `gdn_chunk_o_kernel` 序言已将整行 `q` 装入寄存器 `qa[KT16]`，直接在寄存器内归约求 `q_rstd` 并写出 `q_rstd_out`（`no_grad` 下更无需分配 `q_rstd` 工作区），仅增加 `+4.9 µs` 即省下原独立 kernel 的 `57 µs`！
  2. **`gdn_intra_kernel` 从 1024 线程（16w/CTA, 2 CTA/CU）重构为 256 线程（4w/CTA, 3 CTA/CU）**：
     - Step 6 SQTT 揭露 `gdn_intra` 的 `barrier = 54.3%`（`O_idle = 2.07×`），根源在于 16 个 wave 中仅 1 个 wave 做对角求逆、仅 3 个 wave 做非对角 `tf32` 块求解，其余 13–15 个 wave 全程干等且占满 32 wave/CU 槽位。
     - 重构为 4 wave/CTA（`kIT = 256`）：10 个下三角 `M` 块均衡分配给 4 个 wave（每 wave 2–3 块且先算各自对角块输出 `k_rstd`）；非对角求解活跃度由 `3/16 (18.75%)` 跃升至 **`3/4 (75%)`**；
     - **彻底消除 4 KB `sD` 共享内存**：Phase 3 求解直接从 `sXm` 对角块 `(bi, bi)` 读入 `Inv_ii`，使总 LDS 由 `25,600 B` 压缩至 **`21,504 B`**（`3 × 21,504 = 64,512 B <= 65,536 B`），单 CU 并发 CTA 从 **2 → 3**！
     - 输出 `A_out, w, u` 采用 wave 私有 `sRA` 行段暂存 + `wave_barrier`，实现 100% 16B 对齐写回。单核耗时在 `H=32/16/4` 分别大降 **`-24.0%`（`474 → 360 µs`）/ `-23.3%`（`250 → 192 µs`）/ `-17.8%`（`81 → 67 µs`）**！
  3. **`gdn_bwd_dv_local_kernel` 0 冲突 Swizzle**：
     - 将原 `VS = kC + 4`（导致 8-way 冲突、`BC/I = 6.38`）替换为数学无冲突 `swz64_dv(v, pt) = v*64 + (pt ^ (((v&15) ^ (v>>4)) << 2))`，配合 `dga_b` 与 wave 拆分标量加载，`BC/I` 从 **`6.38 → 1.87`（`-70.7%`）**，`H=32` 耗时降 `-6.6%`（`269 → 251 µs`），`u_HBM` 达 **80.0%**。
- **（二）指令 / 硬件流水线层面**：
  - `gdn_intra_kernel` 使用 `__launch_bounds__(256, 3)` 精确将 8 个实例化全部锁在 `v <= 83, lds = 21,504 B, scr = 0`，硬件层面实现 3 CTA/CU（12 wave/CU）跨 CTA 延迟隐藏，SQTT 实测 `barrier` 占比由 **`54.3% → 23.9%`（`-30.4 pp`）**。
  - `A_out / w / u` 写回阶段每个 wave 仅访问自身 `16` 行 `sRA`，以单条 `__builtin_amdgcn_wave_barrier()` 替代全 CTA `s_barrier`，再以 100% 合并 `global_store_dwordx4` 落盘。
  - `gdn_bwd_dv_local` 的 `swz64_dv` 将 SQTT 中 `ds_write_b16 + ds_write_b16_d16_hi` 停顿由 `8.1% (30,879 cyc/w)` 砍至 `2.3% (8,911 cyc/w)`，`wait_lgkm` 由 `14.1%` 砍半至 `6.3%`。

#### Step 10（`b040099`）：`gdn_bwd_wy` 合并 `dA` + 5 组 GEMM 跨迭代 Ping-Pong 预取 + 提前发射全局读
- **改动文件**：`flash_train_gdn_bwd_wy.hip`
- **（一）HIP / 算法与线程块层面**：
  - `gdn_bwd_wy` 因活跃状态（`dA, Gm, dkacc, kreg, afr, cur, nxt, D`）不可约地超过 `144 VGPR`，结构上锁定在 1 CTA/CU（每 SIMD 仅 1 个 wave），任何 LDS 延迟都无法通过同 SIMD 切换 wave 隐藏（Step 6 SQTT `wait_lgkm = 22.7%`）。
  - 利用 K 切片与 V 切片先后顺序不重叠的特性，将 `dAk[4]` 与 `dAv[4]` 合并为单一 `dA[4]`（在末 K 切片结束后原地乘 `sEKr[j]`，V 切片直接累加进 `dA[4]`），直接释放 **16 个 VGPR**。
  - 将序言 4 路标量（`gc, beta, k_rstd, gplanes`）拆分到 4 个 wave 并行加载；将 `load_slice(s+1, nxt)` 提前至 `put8/put_T` 之前发射，并在末切片（`s = NS-1`）开头提前发射 `dki` 全局读（复用已死的 `nxt` 槽位）。
- **（二）指令 / 硬件流水线层面**：
  - 利用释放的 16 VGPR 预算，在全核全部 5 组 MMAC 循环（`dA/Gm`, `D`, `Y`, `Z`, `ch`）中实施 **`v4s cur[4], nxt[4]` 跨迭代 ping-pong `ds_read_b64` 预取**：在发射第 `k` 轮的 4–8 条 `v_mmac_f32_16x16x16_bf16` 之前先发出第 `k+1` 轮的 4 条 `ds_read_b64`，将 ~20 周期的 LDS 返回延迟完全隐藏在 64–128 周期的 MMAC 执行窗口内。
  - 最终 `gdn_bwd_wy_kernel<128,128>` 寄存器反降为 `v = 227`（`scr = 0`），`H=32` 耗时再降 `699.4 → 682.6 µs`（`-2.4%`），`H=4` 降 `118.6 → 116.8 µs`（`-1.5%`）。

---

## 4. 第三部分：负向消融与反直觉硬件实验日志（Rejected Probes）

所有未带来稳定净收益的尝试均按实测数据严格回退，并记录其底层硬件机理以避免后续重复踩坑：

| 实验编号 | 尝试方案 | 实测结果（`bw52` `gfx936`） | 失败根因（硬件/编译器机理） | 决策 |
|---|---|---|---|---|
| **Probe 1** | 串行核 `BV` 调度按 `<= 160`（2 CTA/CU）替代 `<= 80`（1 Wave CU 匹配） | TP1 (`H=32`) 与 TP2 (`H=16`) 均显著变慢 | `BV` 减半使每个 CTA 的 `k`/`q`/`w` 读取倍增且 2 CTA 争抢 L2/LDS，收益远低于访存放大代价 | **拒绝**，保留 `<= 80` 1-Wave 匹配 |
| **Probe 2** | 将 `BV=64` 强行统一进 `BV=16/32` 的 `swz64` 模板核 | `state_h<128,64>` `560.6 → 620.3 µs (+10.7%)`；`bwd_dhu<128,64>` 触发 **`scr = 144`**，耗时暴涨至 `1,511 µs` | `BV=64` 丢掉 `ds_read2_b64` 与 `sU` 128B 合并写，且 LLVM LICM 提升 swizzle 指针超出 256 VGPR 触发 scratch 溢出 | **拒绝**，保留独立 `*_bv64_kernel` 仅对 K 维做 `swzK` |
| **Probe 3** | `gdn_intra`（16w）移除 `sKO` 暂存，改由 `gemm_store_direct` 直写 `u16x4`（减 4 个 `s_barrier`） | `H=32` `465.6 → 474.2 µs (+8.6 µs)`，`H=16` `+3.2 µs`，`H=4` `+3.0 µs` | 同一 wave 内 16 个 `lo` 写往间距 `8 KB` 的 16 个不同行（每行仅 32B），造成 4× L1/TA 写请求扇出，抵消减 barrier 收益 | **拒绝**，Step 9B 改回 4w wave-local `sRA` 暂存 + 16B 合并写（大降 `-114 µs`） |
| **Probe 4** | 在 `bwd_dqkwg`/`bwd_wy`/`bwd_dhu` 主循环内用 `__shfl_xor` 做 4×4 转置替代 `ds_write_b16` | `bwd_dhu<128,32>` 慢 `+26.4%`（`wait_lgkm=20.8%`）；`bwd_dqkwg` 变慢 | `gfx936` 上跨 16/32 lane 的 `__shfl_xor` 编译为 `ds_bpermute_b32`，走 LDS 管线且带指令/地址开销，高频使用反而加剧 LDS 拥塞 | **拒绝**（仅保留 `bwd_wy` 序言仅执行 1 次的 4 条 shuffle） |
| **Probe 5** | 尝试将 `bwd_wy` 压至 `<= 128 VGPR` 冲 2 CTA/CU | 不可行（寄存器预算分析证伪） | 跨 slice 不可约活跃态 `dA(16)+Gm(16)+dkacc(32)+kreg(16)+afr(8)+cur(16)+D(16)+temps(24) >= 144 VGPR > 128`，强压只能重读 HBM 或溢出 | **放弃 2 CTA/CU**，改在 1 wave/SIMD 下做 Step 10 ping-pong 预取 |
| **Probe 6** | `bwd_dhu_bv64<128, false>` 保留 `#pragma unroll` | 出现 `scr = 72`（仅 `DH_VK=false` 路径） | 非默认布局转置循环全展开后 live-range 膨胀超 256 VGPR | **修复**：`!DH_VK` 分支加 `#pragma unroll 1` → `v=244, scr=0` |

---

## 5. 第四部分：全量验证与正式 16 格 ABBA 性能验收

### 5.1 全量 ELF 资源审计（`49/49` 优化 `gfx936/bf16` GDN Kernel）

基于 `git archive HEAD`（`b040099`）在 `bw52` 干净重编并逐对象解包 `.hip_fatbin` + `llvm-readelf --notes` + `/opt/dtk/aillvm/bin/llvm-objdump -d --mcpu=gfx936` 审计结果：

| 编译单元（`.hip.o`） | Kernel 数 | `flat_load/store` | `ds_bpermute_b32` | 代表实例化资源（`K=V=128`） | `scr` 溢出数 |
|---|---:|---:|---:|---|---:|
| `flash_train_gdn_chunk_parallel.hip.o` | 14 | **0** | 63 *(仅 `g` 扫描与 `q_rstd` 归约)* | `intra<128,128,true>`: `v=75, s=34, lds=21504`；`chunk_o<128,32,4,2>`: `v=108, s=41, lds=17664` | **0 / 14** |
| `flash_train_gdn_state_h.hip.o` | 6 | **0** | **0** | `bv64`: `v=232, lds=61440`；`BV=32`: `v=186, lds=29184`；`BV=16`: `v=154, lds=23040` | **0 / 6** |
| `flash_train_gdn_bwd_parallel.hip.o` | 4 | **0** | **0** | `bwd_dv_local<128,128>`: `v=76, s=34, lds=18176` | **0 / 4** |
| `flash_train_gdn_bwd_dhu.hip.o` | 12 | **0** | **0** | `bv64<true>`: `v=240, lds=52736`；`BV=32`: `v=229, lds=34304`；`BV=16`: `v=194, lds=26112` | **0 / 12** |
| `flash_train_gdn_bwd_dqkwg.hip.o` | 4 | **0** | 40 *(仅尾声 `rsum4`)* | `bwd_dqkwg<128,128>`: `v=251, s=61, lds=29456` | **0 / 4** |
| `flash_train_gdn_bwd_wy.hip.o` | 8 | **0** | 342 *(序言 `sAp` + 归约)* | `bwd_wy<128,128>`: `v=227, s=56, lds=28672` | **0 / 8** |
| `state_transpose.hip.o` | 1 | **0** | **0** | `transposeState`: `v=15, s=18, lds=0` | **0 / 1** |
| **合计（优化链路）** | **49** | **0** | — | **全部 `scr = 0`** | **0 / 49** |

> 注：仓库内未改动的上游小形状兼容核 `flash_train_gdn_chunk.hip.o`（仅用于 `S < 512` 回退）未纳入本轮修改。

### 5.2 正确性、严格 FP64 精度与 TP 逐比特一致性验证

1. **仓库回归测试**：`pytest -q tests/python/torch_gdn_test.py tests/python/torch_kda_test.py` → **`144 passed, 1 skipped, 0 failed`**。
2. **18 组严格独立 FP64 递推矩阵**（相对 RMS 误差 vs FP64 真值，代表用例摘录）：

| 用例 | 实现 | `o` | `ht` | `dq` | `dk` | `dv` | `dg` | `db` | `dh0` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `normal_l2T_bf16b` | **本优化 FT** / FLA 0.5.2 | **0.00337** / 0.00413 | — | **0.00373** / 0.00410 | **0.00410** / 0.00446 | **0.00300** / 0.00383 | **0.00349** / 0.00349 | **0.00285** / 0.00385 | — |
| `normal_l2F_bf16b` | **本优化 FT** / FLA 0.5.2 | 0.00339 / 0.00335 | — | 0.00335 / 0.00335 | 0.00375 / 0.00375 | 0.00302 / 0.00301 | 0.00295 / 0.00294 | 0.00296 / 0.00296 | — |
| `zero_l2T` (`g=0`) | **本优化 FT** / FLA 0.5.2 | **0.00391** / 0.00453 | — | **0.00400** / 0.00454 | **0.00472** / 0.00513 | **0.00352** / 0.00397 | **0.00464** / 0.00953 | **0.00353** / 0.00413 | — |
| `zero_pos_l2T` | **本优化 FT** / FLA 0.5.2 | **0.00394** / 0.00454 | — | **0.00396** / 0.00450 | **0.00471** / 0.00511 | **0.00352** / 0.00399 | **0.00552** / 0.00995 | **0.00369** / 0.00405 | — |
| `h0_ht_dh0_l2T` | **本优化 FT** / FLA 0.5.2 | **0.00302** / 0.00369 | **0.00281** / 0.00318 | **0.00321** / 0.00362 | **0.00375** / 0.00420 | **0.00293** / 0.00356 | 0.00363 / 0.00355 | **0.00242** / 0.00376 | **0.00166** / 0.00170 |
| `gqa_H4_HV16_l2T` | **本优化 FT** / FLA 0.5.2 | **0.00308** / 0.00374 | **0.00278** / 0.00301 | **0.00379** / 0.00414 | **0.00416** / 0.00441 | **0.00288** / 0.00336 | 0.00309 / 0.00301 | **0.00315** / 0.00359 | **0.00169** / 0.00171 |
| `bigscale_q100_l2T` | **本优化 FT** / FLA 0.5.2 | **0.00338** / 0.00414 | — | **0.00380** / 0.00417 | **0.00417** / 0.00450 | **0.00303** / 0.00385 | 0.00390 / 0.00383 | **0.00304** / 0.00377 | — |
| `long_weak_S4096_l2T` | **本优化 FT** / FLA 0.5.2 | **0.00378** / 0.00447 | — | **0.00399** / 0.00449 | **0.00456** / 0.00492 | **0.00342** / 0.00399 | **0.00408** / 0.00547 | **0.00351** / 0.00414 | — |

   其余 10 组（`normal_l2T/F_fp32b`、`weak_l2T`、`strong_l2T`、`weak_pos_l2T`、`h0_ht_dh0_l2F`、`K64_V64`、`K64_V128`、`K128_V64`、`B2`）及 `no_grad S=8192`（`o_rel_rms = 0.004083`）全部 PASS。
3. **TP 切分逐比特一致性（`S=2048, l2norm=True`，验证跨 `BV=64/32/16` 调度结果完全等价）**：
   - `H=16 (BV=32)`、`H=8 (BV=16)`、`H=4 (BV=16)` 分别与 `H=32 (BV=64)` 前 `H` 个 head 对比，全部 8 项输出与梯度（`o, ht, dq, dk, dv, dg, db, dh0`）均为 **`max_abs = 0.00e+00`**。

### 5.3 正式全 16 格独立进程交错 ABBA 性能基准（`bw52` HCU1 `TS5V0316050301`，全程 39–40°C）

> **评测规范**：每格 `warmup=5`，`iters=15`（`S<=16k`）/`10`（`S>=32k`），`torch.cuda.Event` 计时，每次 run 独立拉起干净子进程按 `A B B A` 交错顺序执行（vs FLA 3 轮 = 12 子进程；vs `origin/zhipu` 2 轮 = 8 子进程），汇报跨轮次中位数。

#### 表 1：`use_qk_l2norm_in_kernel=True`（主场景）—— 全 16/16 格 `2.301×–3.429×` FLA 0.5.2（显存 `-19.4%`），`2.693×–3.490×` `origin/zhipu`（显存 `-37.7%`）

| TP | `S` | **优化后 (ms)** | FLA 0.5.2 (ms) | **vs FLA** | `origin/zhipu` (ms) | **vs `origin/zhipu`** | 峰值显存 (优化 / FLA / `zhipu`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8k | **4.160** | 10.104 | **2.429×** | 12.557 | **2.693×** | 1.04 / 1.29 / 1.67 GiB |
| 1 | 16k | **7.516** | 19.415 | **2.583×** | 24.585 | **3.277×** | 2.08 / 2.58 / 3.33 GiB |
| 1 | 32k | **14.749** | 38.248 | **2.593×** | 49.292 | **3.383×** | 4.15 / 5.15 / 6.66 GiB |
| 1 | 64k | **28.572** *(注)* | 67.768 | **2.372×** | 97.193 | **3.402×** | **8.30 / 10.30 / 13.32 GiB** |
| 2 | 8k | **2.338** | 5.743 | **2.457×** | 7.426 | **3.192×** | 0.52 / 0.64 / 0.83 GiB |
| 2 | 16k | **4.366** | 10.319 | **2.363×** | 14.672 | **3.365×** | 1.04 / 1.29 / 1.67 GiB |
| 2 | 32k | **8.450** | 19.446 | **2.301×** | 28.477 | **3.377×** | 2.08 / 2.58 / 3.33 GiB |
| 2 | 64k | **16.603** | 38.344 | **2.309×** | 57.057 | **3.490×** | 4.15 / 5.15 / 6.66 GiB |
| 4 | 8k | **1.513** | 4.474 | **2.957×** | 4.693 | **3.143×** | 0.26 / 0.32 / 0.42 GiB |
| 4 | 16k | **2.733** | 7.194 | **2.632×** | 8.983 | **3.313×** | 0.52 / 0.64 / 0.83 GiB |
| 4 | 32k | **5.170** | 13.236 | **2.560×** | 17.599 | **3.421×** | 1.04 / 1.29 / 1.67 GiB |
| 4 | 64k | **10.031** | 25.389 | **2.531×** | 34.778 | **3.476×** | 2.08 / 2.58 / 3.33 GiB |
| 8 | 8k | **1.209** | 4.146 | **3.429×** | 3.601 | **3.056×** | 0.13 / 0.16 / 0.21 GiB |
| 8 | 16k | **2.098** | 5.977 | **2.850×** | 6.601 | **3.178×** | 0.26 / 0.32 / 0.42 GiB |
| 8 | 32k | **3.901** | 10.404 | **2.667×** | 12.815 | **3.303×** | 0.52 / 0.64 / 0.83 GiB |
| 8 | 64k | **7.499** | 19.564 | **2.609×** | 25.242 | **3.370×** | 1.04 / 1.29 / 1.67 GiB |

> *注*：3 轮 ABBA 中 `run_08` 在 `TP1/64k` 与 `TP4/64k` 遇到一次瞬时宿主机抖动，其余 5/6 次干净 run 在 `TP1/64k` 上为 `[28.344, 28.360, 28.500, 28.644, 28.646] ms`（离散度仅 `1.06%`），与 `vs origin/zhipu` 独立 ABBA 的 4 次干净 run 中位数 `28.573 ms` 高度一致。

#### 表 2：`use_qk_l2norm_in_kernel=False`（次场景）—— 全 16/16 格 `2.053×–3.139×` FLA 0.5.2（显存 `-10.8%`），`1.666×–2.595×` `origin/zhipu`（显存 `-0.24%`）

| TP | `S` | **优化后 (ms)** | FLA 0.5.2 (ms) | **vs FLA** | `origin/zhipu` (ms) | **vs `origin/zhipu`** | 峰值显存 (优化 / FLA / `zhipu`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8k | **3.977** | 9.539 | **2.398×** | 6.422 | **1.672×** | 1.04 / 1.16 / 1.04 GiB |
| 1 | 16k | **7.781** | 18.443 | **2.370×** | 12.284 | **1.666×** | 2.07 / 2.32 / 2.08 GiB |
| 1 | 32k | **14.290** | 34.721 | **2.430×** | 24.385 | **1.684×** | 4.14 / 4.64 / 4.15 GiB |
| 1 | 64k | **28.055** | 68.403 | **2.438×** | 49.161 | **1.712×** | **8.29 / 9.29 / 8.31 GiB** |
| 2 | 8k | **2.301** | 5.142 | **2.235×** | 4.411 | **1.919×** | 0.52 / 0.58 / 0.52 GiB |
| 2 | 16k | **4.668** | 9.584 | **2.053×** | 8.307 | **1.846×** | 1.04 / 1.16 / 1.04 GiB |
| 2 | 32k | **8.786** | 18.428 | **2.098×** | 16.214 | **1.939×** | 2.07 / 2.32 / 2.08 GiB |
| 2 | 64k | **16.300** | 35.091 | **2.153×** | 32.178 | **1.968×** | 4.14 / 4.64 / 4.15 GiB |
| 4 | 8k | **1.475** | 4.119 | **2.793×** | 3.114 | **2.114×** | 0.26 / 0.29 / 0.26 GiB |
| 4 | 16k | **2.678** | 6.742 | **2.518×** | 5.886 | **2.202×** | 0.52 / 0.58 / 0.52 GiB |
| 4 | 32k | **5.071** | 12.584 | **2.481×** | 11.419 | **2.253×** | 1.04 / 1.16 / 1.04 GiB |
| 4 | 64k | **9.851** | 24.346 | **2.471×** | 22.436 | **2.278×** | 2.07 / 2.32 / 2.08 GiB |
| 8 | 8k | **1.156** | 3.629 | **3.139×** | 2.670 | **2.324×** | 0.13 / 0.14 / 0.13 GiB |
| 8 | 16k | **2.041** | 5.479 | **2.684×** | 5.016 | **2.467×** | 0.26 / 0.29 / 0.26 GiB |
| 8 | 32k | **3.815** | 9.829 | **2.576×** | 9.710 | **2.550×** | 0.52 / 0.58 / 0.52 GiB |
| 8 | 64k | **7.356** | 18.764 | **2.551×** | 19.067 | **2.595×** | 1.04 / 1.16 / 1.04 GiB |

---

## 6. 第五部分：Ch 11 停机四判据审计与剩余优化空间评估

对照《HCU 算子性能优化教程（总论）》第 11 章四项专业停机判据对 `b040099` 进行逐项审计（以 `H=32, S=8192, l2norm=True`, `T_meas = 3,876.5 µs`, `T_full = 2,740.5 µs` 为准）：

1. **判据一（主约束硬屋顶饱和度）**：
   - `gdn_bwd_dqkwg`（`899.5 µs`）：`u_TA = 82.1%`（达 90% TA 实用屋顶的 `91.2%`），`O_idle = 1.10×`，已触 TA 硬上限；
   - `gdn_chunk_o`（`377.3 µs`）：`u_HBM = 80.3%, u_TA = 77.9%`，`O_idle = 1.16×`，已触 HBM + TA 双硬上限；
   - `gdn_bwd_dv_local`（`253.6 µs`）：`u_HBM = 79.9%`，`O_idle = 1.25×`，已触 HBM 硬上限；
   - `gdn_intra`（`360.6 µs`）：3 CTA/CU、`u_HBM = 63.3%, u_TA = 59.7%, u_LDS = 55.9%`，`O_idle = 1.51×`，剩余 `121 µs` 源于不可并行的 16×16 对角求逆与 3 步块前代。
2. **判据二（结构性下界与不可约约束）**：
   - `gdn_state_h`（`557.8 µs`）与 `gdn_bwd_dhu`（`745.1 µs`）受 `NT = 128` 步串行递推链约束，已达到零 `vmcnt(0)`、零 `flat_load`、零 `ds_bpermute`、零溢出、波拆分双缓冲标量的微架构紧致状态；
   - `gdn_bwd_wy`（`682.6 µs`）受不可约活跃寄存器（`>144 VGPR`）锁定 1 wave/SIMD，已完成 `dA` 合并、5 组 GEMM ping-pong 预取与提前全局发射。
3. **判据三（跨核融合空间耗尽）**：
   - 唯一可融合的轻量核 `qk_l2norm_rstd` 已在 Step 9 彻底消失（8 核 → 7 核）；剩余 7 核之间被 `h/dh`（`134 MB` 全局串行依赖）或前/反向 autograd 边界隔开，无无损跨核融合空间。
4. **判据四（理论空间上界 `a%` vs 工程现实可拿空间 `b%`）**：
   - **理论空间上界**：`a = (T_meas - T_full) / T_meas = 1,136.0 / 3,876.5 = 29.3%`（该数字假设 128 步串行递推与 1-wave/SIMD 核均能实现 100% 零空转，物理上不可达）。
   - **工程现实可拿空间 `b%`**：扣除 3 个已饱和核（`bwd_dqkwg/chunk_o/bwd_dv_local` 合计 `< 25 µs`）、2 个串行递推核（若手工汇编排程指令预计 `< 60 µs`）、`bwd_wy` 1-wave/SIMD（`< 40 µs`）及 `intra` 求解链（`< 25 µs`），在不改算法数学定义且不引入手写汇编的前提下，全算子工程可拿剩余空间 **`b ≈ 3%–4%`（`< 150 µs`）**，已充分满足专业停机标准。
