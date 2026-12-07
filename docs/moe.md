# AGGroupGemm 通信融合算子

AGGroupGemm 已接入仓库原有的 Pattern、Ops、Args、Plan 和 Primitive 框架。
核心库不依赖 Torch；Python / PyTorch 绑定是可选适配层。

## 代码组织

- `src/api/moe_api.cpp`：C API 与框架接线。
- `src/family/moe/`：问题描述、显式路线选择和持久 session 管理。
- `src/primitive/hygon/moe/`：设备后端、公共运行时、通信、HIP 内核和汇编资源。
- `python/flash_train/torch/moe.py`：可选 Python 适配。

通信上下文、张量封装、内存管理、路由元数据及资源加载可供其他通信融合算子复用。
当前仅注册 AGGroupGemm；本提交不提供 MoEReduceRS 的公开接口或实现。

## 构建

```bash
cmake -S . -B build/moe -G Ninja \
    -DFTRAIN_PLATFORM_HYGON_HIP=ON -DFTRAIN_HYGON_HIP_ARCHS=gfx936 \
    -DFTRAIN_ENABLE_MOE=ON -DFTRAIN_BUILD_TESTS=ON \
    -DFTRAIN_BUILD_BENCHMARKS=ON
cmake --build build/moe -j8
ctest --test-dir build/moe --output-on-failure -LE multirank
```

`FTRAIN_ENABLE_MOE=OFF` 时仍可编译 SDK，执行入口返回不支持。
`FTRAIN_BUILD_TORCH_BINDINGS=ON` 用于显式构建可选 PyTorch 绑定。
汇编在构建时生成 code object 并嵌入库，默认不需要外部 `.co` 文件。
`FTRAIN_MOE_ASM_DIR` 可显式覆盖汇编资源目录，主要用于调试。

## 路线与布局

| 路线 | 原始权重布局 |
| --- | --- |
| `ag_nn_a2a` | `[E,K,N_local]` |
| `ag_nn_ring` | `[E,K,N_local]` |
| `ag_nn_ring_chunk` | `[E,K,N_local]` |
| `ag_nt_a2a` | `[E,N_local,K]` |
| `ag_nt_a2a_chunk` | `[E,N_local,K]` |
| `ag_nt_ring_chunk` | `[E,N_local,K]` |
| `ag_nt_a2a_chunk_32k` | `[E,N_local,K]` |
| `ag_nt_ring_chunk_32k` | `[E,N_local,K]` |

默认路线为 `ag_nn_ring_chunk`，不根据权重形状自动切换 NN / NT。
`_32k` 路线要求 K=32768，不是 M=32768。
NT chunk / ring 路线要求八卡；原始 `ag_nt_a2a_chunk` 要求 rank 间均分 M。
其他路线的设备数、对齐及 ragged-M 限制由配置校验报告。

## C API 与资源管理

公共类型和分阶段接口声明位于 `include/flash_train/common.h`，
便利执行入口位于 `include/flash_train/flash_train.h`。

1. 通过 `ftrainCollectiveContextCreate()` 创建通信上下文，提供 rank、设备和 CPU 字节 AllGather 回调。
2. 使用 `FTRAIN_AG_GROUP_GEMM_CONFIG_INIT` 初始化配置，填写维度、expert 数及路线。
3. 调用 `ftrainAGGroupGemm(context, &config, input, weight, routing, output, stream)`。
4. 使用 `ftrainCollectiveContextSynchronize()` 等待完成，最后销毁上下文。

所有 rank 的配置和首次调用顺序必须一致。上下文按结构配置缓存 session，
重复执行不重新初始化通信和计算资源。动态 M 应固定 `capacity_m` 并更新
`m_dim`、`rank_m_sizes` 和 `num_rank_m_sizes`；零 capacity 默认归一化为当前 M。

输入为 `[rank_m_sizes[rank],K]`，routing 为 `[M,topk]`，
输出为 `[M*topk,N_local]`。数据、权重和输出使用 BF16，routing 使用 INT32 / INT64。
除 `ag_nn_a2a` 外的路线使用已展开的输入，算子 topk=1。
`FTrainMoeTensor` 携带张量视图、identity 和 version，输入修改后应正确更新版本。

分阶段调用使用 `ftrainPatternAddAGGroupGemm()` 和 `ftrainArgsSetAGGroupGemm()`，
之后走原有 `ftrainPlanCreate()`、`ftrainPlanExecutePrimitive()`。
参数绑定的 stream 用于首次资源准备，执行流由 Plan 执行接口指定。

## Python 适配

`flash_train.torch` 导出 `AGGroupGemm` 和 `moe_is_available()`。
调用前需要初始化 `torch.distributed`，通信组用于交换初始化元数据，
算子数据通信和通算重叠由设备后端执行。使用 context manager 或显式 `close()` 管理资源。

## 正确性和性能测试

- C++ GoogleTest：`tests/api/moe_api_test.cpp`、`tests/api/moe_numerics_test.cpp`。
- Python pytest：`tests/python/torch_moe_test.py`。
- 原生性能 worker：`tests/moe/moe_perf.hip`，A/B 编排在 `tests/moe/run_perf_ab.py`。
- 统一基准入口：`benchmarks/` 下的 `ag_group_gemm` 注册项。

启用 `FTRAIN_TEST_MOE_MULTIRANK=ON` 注册各路线的八卡正确性测试：

```bash
ctest --test-dir build/moe --output-on-failure -R '^ftrain_moe_numerics_'
```

统一基准的 shape 是全局逻辑 M、K、N。AG 在计时前按逻辑 topk 展开并按 rank / expert 排序，
算子 M 为逻辑 M×topk，N 为全局 N/TP，算子 topk=1。
计时包含 AllGather 与 grouped GEMM，参考计算和输出对齐不计入算子时间。
统一使用 `balanced_topk=False`、`unique_topk=False`，并同时记录 mean 与 median。

## gfx936（BW1000）性能优化进展与核心手段

本分支在保持**纯 BF16 精度、数值逐位一致（`12/12` `ftrain_moe_*` 测试通过、`nonfinite=0`）及训练反向 `backward_weight_async` 无损**的前提下，围绕 8× BW1000（`gfx936`）完成了三轮端到端优化，完整技术剖析、PMC 证据与硬件证伪台账见 [AGGroupGemm gfx936 优化进展与手段详述](moe_aggroupgemm_gfx936_opt.md)。

### 三轮演进汇总（Baseline → Round 1 → Round 2 → Round 3 → 最佳提升）

| Route | Shape (`M=N=K`) | Mode | **Baseline GPU 基线** (PR #37 初始) | Round 1 (`同批`) | Round 2 (`同批`) | Round 3 (`同批`) | **最佳 vs Baseline 提升** (直接比 / 同批 ABBA 最佳) |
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

### 最终态（Round 3）洁净 11-Route ABBA 详情（含 `min_r` / `pool` 与 Host Enqueue）

| Route | Shape (`M=N=K`) | Mode | PR #37 `crit_med` | 优化后 `crit_med` (`min_r` / `pool`) | GPU 加速比 | Host Enq (前 → 后) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `ag_nt_ring_chunk` | `16384³` | `equal` | `52.137 ms` | **`43.566 ms`** (`41.184` / `41.747`) | **`1.197× (+16.44%)`** | `15.716 → 0.981 ms` (**16.0×**) |
| `ag_nt_ring_chunk` | `16384³` | `ragged` | `52.328 ms` | **`43.974 ms`** (`41.418` / `41.943`) | **`1.190× (+15.96%)`** | `14.982 → 0.984 ms` (**15.2×**) |
| `ag_nn_ring_chunk` | `16384³` | `ragged` | `43.958 ms` | **`39.397 ms`** (`38.135` / `38.372`) | **`1.116× (+10.38%)`** | `23.723 → 1.087 ms` (**21.8×**) |
| `ag_nn_ring_chunk` | `16384³` | `equal` | `42.892 ms` | **`38.922 ms`** (`37.534` / `37.746`) | **`1.102× (+9.25%)`** | `22.893 → 1.025 ms` (**22.3×**) |
| `ag_nt_ring_chunk` | `8192³` | `equal` | `9.192 ms` | **`8.645 ms`** (`8.587` / `8.600`) | **`1.063× (+5.95%)`** | `4.011 → 0.439 ms` (**9.1×**) |
| `ag_nt_ring_chunk_32k` | `32768³` | `equal` | `422.543 ms` | **`279.805 ms`** (`276.733` / `278.809`) | **`1.510× (+33.78%)`** | `49.033 → 3.415 ms` (**14.4×**) |
| `ag_nt_a2a_chunk_32k` | `32768³` | `equal` | `432.188 ms` | **`295.349 ms`** (`266.509` / `276.234`) | **`1.463× (+31.66%)`** | `57.811 → 38.421 ms` (**1.50×**) |
| `ag_nn_ring_chunk` | `8192³` | `equal` | `8.406 ms` | **`7.623 ms`** (`7.532` / `7.557`) | **`1.103× (+9.31%)`** | `4.223 → 0.436 ms` (**9.7×**) |
| `ag_nt_a2a_chunk` (回归) | `16384³` | `equal` | `61.163 ms` | **`60.050 ms`** (`59.150` / `59.416`) | **`1.019× (+1.82%)`** | `11.050 → 10.356 ms` |
| `ag_nn_ring` (回归) | `16384³` | `equal` | `48.270 ms` | **`47.847 ms`** (`45.315` / `46.031`) | **`1.009× (+0.88%)`** | `16.730 → 16.759 ms` |
| `ag_nn_a2a` (回归) | `16384³` | `equal` | `64.888 ms` | **`62.916 ms`** (`56.079` / `58.303`) | **`1.031× (+3.04%)`** | `25.265 → 21.631 ms` |
| *动态路由冷元数据 `32K` (`METADATA_CACHE=0`)* | `32768³` | `equal` | `421.310 ms` | **`282.674 ms`**（仅比缓存态高 `+2.87 ms`） | **`1.490× (+32.91%)`** | `56.216 → 3.536 ms` (**15.9×**) |

### 核心优化手段一览

1. **32K Split-K=2 + 连续权重打包 `[2, E, N_shard, K/2]` + 融合 FP32 Epilogue**：消除 `64 KiB` 步长别名与 `16 MB > 8 MB L2` 颠簸悬崖，32K 纯 GEMM `359.6 → 212.6 ms`（`1.69×`），L2 命中率 `51.7% → 81.9%`，HBM 读取减少 `127.9 GB`。
2. **32K 流水线 Half-K AllGather + 原地零额外显存重排 + 反向无损恢复**：Phase A（`X_half0`）与 Pass 0 重叠，Phase B（`X_half1`）粗粒度 `805 MB` 传输隐藏于 Pass 0 尾部，Pass 1 无 SDMA 争用全速执行；`backward_weight_async()` 自动还原布局。
3. **异步持久化传输提交线程 + 独立 HSA 硬件队列 + `hipStreamWriteValue32` 直写**：Host Enqueue 提速 `9×–22×`，消除起跑与同步气泡。
4. **640 线程汇编内核合并加载 `B` + 零冲突 XOR `ds_bpermute_b32` + 扩展至 `K ≥ 8192`**：`16K ag_nt` 纯 GEMM `36.29 → 27.62 ms`（`1.31×`），`LDS conf/inst` 由 `0.75` 降至 `0.27`。
5. **到达阶段分桶排布（`FTRAIN_AG_STAGE_BUCKET_ORDER`）**：在 `8K`/`16K` Ring-Chunk 路径按 chunk 到达阶段排序 tile，`ag_nn 8K` 达 HSW 物理线速 `89.1%`（`7.623 ms`），`ag_nn 16K` 突破 `39 ms`。
6. **非原子 Claim Fast-Skip + 去 `glc` + `s_sleep 16` 轮询退避 + 并行 Chunk 元数据**：降低原子争用与跨卡尾抖动。
7. **动态路由冷元数据核函数 256 线程并行化**：`build_expert_rank_offsets_kernel` 与 `build_expert_rank_tile_descriptors_kernel` 并行化，消除真实动态路由训练下的单线程瓶颈。
8. **跨卡内存序与死锁修复（`ag_copy_remote.hip`）**：补齐 `__threadfence_system()` 与 release 系统作用域原子语义。
