# flash-train KDA 独立交付包使用说明（gfx936 + gfx938 / DTK 26.10 / PyTorch 2.11）

本分支（`release/kda-dtk2610-torch211`）用于独立交付 **KDA（Kimi Delta Attention）** 的 `flash-train` wheel 包与接入说明。

- **源码基线**：基于 `feat/kda-gfx936-gfx938-cp-varlen`（PR `#57`），KDA 内核、C++ API 与 PyTorch 绑定与开源仓 `HYGON-AI/flash-train@zhipu` 及 `release/kda-dtk2610-torch213` 保持一致（`libflash_train.so` 与设备 `.hip_fatbin` 与 torch 2.13 发布包逐位相同）；不含当前 `zhipu` 分支中受 AICC 编译阻塞的其他算子代码，可稳定独立构建。
- **硬件支持**：**单个胖包（fat wheel）同时支持 `gfx936`（BW1000）与 `gfx938`（BW1100 / BW1102 / BW1300）**，编译目标为 `FTRAIN_HYGON_HIP_ARCHS="gfx936;gfx938"`，运行时按 `gcnArchName` 自动分派（gfx936 走 mk3 基线，gfx938 走 gfx938 专属优化），调用方无需区分卡型。
- **功能范围**：BF16、K = V = 128、前向 + 反向、定长与 packed 变长（`cu_seqlens`）、Chunkwise Context Parallel（`CP = 1` 与 `CP > 1`，支持定长及 packed `contiguous` 布局）。

---

## 1. 预编译 wheel 适配环境与注意事项

| 项目 | 预编译 wheel 环境 |
|---|---|
| DTK | `26.10`（HIP `7.2.26365`） |
| PyTorch | `2.11.0` |
| Python | `3.12`（`cp312`） |
| 目标架构 | `gfx936;gfx938`（单包同时支持） |
| 构建参考镜像 | `megatron:0.18.2-ubuntu22.04-dtk2610-py3.12-20260928-1056`（并已在 `pytorch:2.11.0-ubuntu22.04-dtk26.10-py3.12-minimal` 上复验通过） |
| 预编译包下载 | [kda-gfx936-gfx938-dtk2610-torch211](https://github.com/LearnMF/flash-train/releases/tag/kda-gfx936-gfx938-dtk2610-torch211)（附件 `flash_train-0.1.0-cp312-cp312-linux_x86_64.whl`，MD5 `7cbca5f668360509b4b595a3462d50cb`） |

**重要提示**：
1. **ABI 绑定**：`_flash_train_torch*.so` 通过 `pybind11` 动态链接 `libtorch` / `libtorch_python`，因此预编译 wheel 绑定 **DTK 26.10 + PyTorch 2.11.x + Python 3.12**。若目标容器的 Python / PyTorch / DTK 版本不同（例如 PyTorch 2.13 请改用 [`kda-gfx936-gfx938-dtk2610-torch213`](https://github.com/LearnMF/flash-train/releases/tag/kda-gfx936-gfx938-dtk2610-torch213)），或直接按第 5 节从本分支源码重编（约 2–3 分钟）。
2. **包内容与覆盖提示**：本独立交付包只包含 **KDA**（及基础 GEMM 样例），不包含 GDN / DSA / mHC。执行 `--force-reinstall` 会覆盖容器内原有的 `flash-train` 包。
3. **无需额外安装 `hip_kda`**：KDA 的手写 HIP 内核（G2）已打进 `flash_train/libflash_train.so`，训练时也**无需设置任何 `FTRAIN_*` 环境变量**。

---

## 2. 安装与快速冒烟验证

### 2.1 下载并安装预编译 wheel

```bash
# 从 Release 下载（也可直接取集群/飞书分发的同名文件）
curl -fLO https://github.com/LearnMF/flash-train/releases/download/kda-gfx936-gfx938-dtk2610-torch211/flash_train-0.1.0-cp312-cp312-linux_x86_64.whl
python3 -m pip install --no-deps --force-reinstall flash_train-0.1.0-cp312-cp312-linux_x86_64.whl
```

### 2.2 一行导入检查

```bash
python3 -c "import flash_train.torch as ft; print(ft.__file__, ft.chunk_kda)"
```

正常应打印出 `.../site-packages/flash_train/torch/__init__.py <function chunk_kda at ...>`。

### 2.3 GPU 前向 + 反向最小冒烟测试（gfx936 / gfx938 通用）

```bash
python3 - <<'PY'
import torch
from flash_train.torch import chunk_kda

B, T, H, D = 1, 4096, 12, 128
q = torch.randn(B, T, H, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
k = torch.randn_like(q, requires_grad=True)
v = torch.randn_like(q, requires_grad=True)
g = torch.randn_like(q, requires_grad=True)
beta = torch.rand(B, T, H, device="cuda", dtype=torch.float32, requires_grad=True)
A_log = torch.zeros(H, device="cuda", dtype=torch.float32, requires_grad=True)
dt_bias = torch.zeros(H * D, device="cuda", dtype=torch.float32, requires_grad=True)

o, _ = chunk_kda(
    q, k, v, g, beta,
    A_log=A_log, dt_bias=dt_bias,
    lower_bound=-5.0,
    use_qk_l2norm_in_kernel=True,
    use_gate_in_kernel=True,
    safe_gate=True,
)
o.sum().backward()
torch.cuda.synchronize()
print("device:", torch.cuda.get_device_name(0))
print("module:", chunk_kda.__module__, "out:", tuple(o.shape), "dq_norm:", q.grad.float().norm().item())
PY
```

---

## 3. 在 Megatron 中接入 KDA

`flash_train.torch.chunk_kda` 与 FLA 的 `fla.ops.kda.chunk_kda` 接口对齐，输入形状为 `[B, T, H, 128]`，返回 `(o, None)`。Megatron 侧**只需替换 import**，原有参数、启动脚本与 `cp_context` 构造代码均无需改动。

### 3.1 Megatron-LM-k3

修改 `megatron/core/ssm/gated_delta_net/kda.py` 顶部 import：

```python
try:
    from flash_train.torch import chunk_kda       # 原来：from fla.ops.kda import chunk_kda
    HAVE_FLA_KDA = HAVE_FLA                        # 卷积、归一化与 CP 辅助函数仍沿用 FLA
except ImportError:
    chunk_kda = None
    HAVE_FLA_KDA = False
```

### 3.2 Megatron-Bridge

修改 `megatron/bridge/models/kimi/kimi_k3_ops.py` 中的 `kda()`：

```python
def kda(q, k, v, g, beta, a_log, dt_bias, lower_bound, *, cu_seqlens=None):
    from flash_train.torch import chunk_kda       # 原来：from fla.ops.kda import chunk_kda
    output, _ = chunk_kda(
        q=q, k=k, v=v, g=g, beta=beta,
        A_log=a_log, dt_bias=dt_bias,
        initial_state=None, output_final_state=False,
        use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True, safe_gate=True,
        lower_bound=lower_bound,
        transpose_state_layout=True,
        cu_seqlens=cu_seqlens,                    # packed 变长序列时传 int32 [N+1]，此时 B 须为 1
    )
    return output
```

### 3.3 确认实际执行了 flash-train 内核

1. **检查模块来源**：打印 `chunk_kda.__module__`，应为 `flash_train.torch.kda`。
2. **查看 profiler**：flash-train 路径下的 HIP kernel 均以 `g2::` 开头（如 `g2::p3_wy_s4b_kernel`、`g2::r4::g2_fwd_prep_a_kernel`），不会出现 FLA 的 Triton kernel（`chunk_kda_*` / `chunk_gated_delta_rule_*`）。

---

## 4. 直接调用 API 与约束要点

- **两种入口**：
  - `flash_train.torch.chunk_kda(...)`：与 FLA 完全对齐，输入 `[B, T, H, 128]`，支持 `cu_seqlens`（此时 `B=1`）和 `cp_context`（`fla.ops.cp.build_cp_context` 构造的 chunkwise CP 上下文）。
  - `flash_train.torch.kimi_delta_attention(...)`：打包 THD 布局 `[T, H, 128]`，通过 `cu_seqlens` 切分多条序列。
- **显存与重算策略（`disable_recompute`）**：
  - 默认（`None`）由算子自动选择：每卡 `H <= 64` 时前向保存 `h`（速度最优）；`H > 64` 时自动切换低显存模式；在 `no_grad`（如全层重算第一次前向）下不保存任何中间状态。
  - 若显存极度紧张，可显式传 `disable_recompute=False`（显存与 FLA 默认一致）；三种档位输出与梯度**逐位一致**。
- **已知约束**（不满足时显式抛异常，不静默回退）：
  - 仅支持 `K = V = 128`、BF16，且仅在 `gfx936` / `gfx938` 上支持。
  - Context Parallel 仅支持 **chunkwise CP** + **`contiguous` 布局**（支持定长与 packed 变长）；不支持 `zigzag` 布局、不支持 headwise CP、不支持 `cp_context` 与 `initial_state` / `output_final_state=True` 混用。
  - 开启 TP / CP 时请保持 `CUDA_DEVICE_MAX_CONNECTIONS=1`；packed 变长 + `torch.compile` 场景建议调大 `DYNAMO_CACHE_SIZE_LIMIT`（如 `512`）。

完整 API、C 接口、CP 原理及调试参数请参考 [docs/usage.md](docs/usage.md)。

---

## 5. 其他镜像下的源码编译方法

如果你的容器不是 `DTK 26.10 + PyTorch 2.11.0 + Python 3.12`，直接在目标容器里执行以下命令从本分支编译即可（单包仍同时包含 `gfx936;gfx938`）：

```bash
git clone -b release/kda-dtk2610-torch211 https://github.com/LearnMF/flash-train.git
cd flash-train

python3 -m pip install "scikit-build-core>=1.0" "cmake>=3.29" ninja pybind11
# Ubuntu 22.04 镜像若缺 librt.so 开发软链，需先补齐：
[ -e /usr/lib/x86_64-linux-gnu/librt.so ] || ln -s /lib/x86_64-linux-gnu/librt.so.1 /usr/lib/x86_64-linux-gnu/librt.so

PYTHON=python3 bash build_wheel.sh
python3 -m pip install --no-deps --force-reinstall dist/flash_train-*.whl
```

> 默认编译目标为 `gfx936;gfx938`。如需限定单卡型加速编译，可传 `FTRAIN_HYGON_HIP_ARCHS=gfx936` 或 `gfx938`。

---

## 6. 本次发包构建与验证记录（2026-12-09）

### 6.1 构建产物核验

- **构建节点与镜像**：`bw52`（8×BW1000 / `gfx936`），镜像 `megatron:0.18.2-ubuntu22.04-dtk2610-py3.12-20260928-1056`
- **环境版本**：`Python 3.12.12`、`PyTorch 2.11.0`、`DTK 26.10`（`HIP 7.2.26365`）、HIP 编译器 `/opt/dtk/llvm/bin/clang++`（17.0.0）
- **Wheel 产物**：`flash_train-0.1.0-cp312-cp312-linux_x86_64.whl`（2,593,653 B / 2.47 MiB）
  - **MD5**：`7cbca5f668360509b4b595a3462d50cb`
  - **SHA256**：`a14a1dfaafc5f187ab5353c456f957d718ac3b9866fb71d5f35ab59fb3be0ec8`
- **双架构目标码与核心库一致性核验**（`libflash_train.so`）：
  - 确认同时内嵌 `hipv4-amdgcn-amd-amdhsa--gfx936` 与 `hipv4-amdgcn-amd-amdhsa--gfx938` 两套设备代码；
  - `libflash_train.so`（SHA256 `1da76537c609e145e268e7f78cd7ba1945bb01ec2403634e22c8f3afb62855bd`）及 `.hip_fatbin`（SHA256 `673cfe7f07554052e94d226635d4edc821b36ab1866baa111eaa1f02ca56d0b4`）与 `torch 2.13` 发布包**逐位相同**。

### 6.2 单元测试与多卡 Chunkwise CP 精度核验（gfx936 + gfx938 双平台全通过）

#### A. `bw52`（BW1000 64G / `gfx936`）
- **全量 Python 单元测试**：`pytest tests/python/` **137 passed**（耗时 140.20 s，0 failed）。
- **文档冒烟脚本**：第 2.3 节脚本通过（`device: BW1000 64G`，`module: flash_train.torch.kda`）。
- **多卡 Chunkwise CP 数值校验**（`torchrun` 2 卡 / 4 卡 vs 单卡全序列参考，`T=4096, H=24, D=128`）：

| 用例 | `o` / `dq` / `dk` / `dv` / `dg` / `dbeta` 相对误差 | `dA_log` 相对误差 | `ddt_bias` 相对误差 |
|---|---|---|---|
| `CP2` 定长（`4096`） | **`0.00e+00`**（逐位一致） | `1.46e-07` | `2.43e-03` |
| `CP2` packed 变长（`[0, 1024, 2560, 4096]`） | **`0.00e+00`**（逐位一致） | `1.08e-07` | `2.38e-03` |
| `CP4` 定长（`4096`） | **`0.00e+00`**（逐位一致） | `1.66e-07` | `2.30e-03` |
| `CP4` packed 变长（`[0, 1024, 2560, 4096]`） | **`0.00e+00`**（逐位一致） | `1.70e-07` | `2.36e-03` |

#### B. `nmz5`（BW1100 / `gfx938`）
- **全量 Python 单元测试**（在 `pytorch:2.11.0-ubuntu22.04-dtk26.10-py3.12-minimal` / `torch 2.11.0+dtk2610.2611121723` 验证）：`pytest tests/python/` **137 passed**（耗时 134.90 s，0 failed）。
- **文档冒烟脚本**：第 2.3 节脚本通过（`device: BW1100`，`module: flash_train.torch.kda`）。
- **多卡 Chunkwise CP 数值校验**（`torchrun` 2 卡 / 4 卡 vs 单卡全序列参考，`T=4096, H=24, D=128`）：

| 用例 | `o` / `dq` / `dk` / `dv` / `dg` / `dbeta` 相对误差 | `dA_log` 相对误差 | `ddt_bias` 相对误差 |
|---|---|---|---|
| `CP2` 定长（`4096`） | **`0.00e+00`**（逐位一致） | `9.83e-08` | `2.37e-03` |
| `CP2` packed 变长（`[0, 1024, 2560, 4096]`） | **`0.00e+00`**（逐位一致） | `1.29e-07` | `2.36e-03` |
| `CP4` 定长（`4096`） | **`0.00e+00`**（逐位一致） | `1.07e-07` | `2.37e-03` |
| `CP4` packed 变长（`[0, 1024, 2560, 4096]`） | **`0.00e+00`**（逐位一致） | `1.42e-07` | `2.35e-03` |

> `ddt_bias` 约 `2.3–2.4e-3` 源于分段求和时每段舍入到 bf16，与 FLA Chunkwise CP 契约一致。

### 6.3 性能无回退对比（`torch 2.11` 新包 vs `torch 2.13` 原发布包）

在同机同空闲单卡（`HIP_VISIBLE_DEVICES=1`）上采用受控 **ABBA** 交替顺序（`2.11 → 2.13 → 2.13 → 2.11`，每轮 5 warmup + 15 iter 中位数，前向 + 反向训练口径）实测 10 组定长与 packed 变长形态：

#### A. `bw52`（BW1000 64G / `gfx936`）

| 形态 | `torch 2.11` 均值 | `torch 2.13` 均值 | 对比（`2.13 / 2.11`） | 峰值显存（2.11 / 2.13） |
|---|---|---|---|---|
| `4K_H12_dense` | `1.858 ms` | `1.858 ms` | `1.0000×` | `399.2 / 399.2 MB` |
| `8K_H12_dense` | `3.188 ms` | `3.189 ms` | `1.0005×` | `802.4 / 802.4 MB` |
| `8K_H24_dense` | `6.022 ms` | `6.020 ms` | `0.9996×` | `1607.8 / 1607.8 MB` |
| `8K_H48_dense` | `11.625 ms` | `11.634 ms` | `1.0007×` | `3203.6 / 3203.6 MB` |
| `16K_H24_dense` | `11.537 ms` | `11.541 ms` | `1.0004×` | `3203.5 / 3203.5 MB` |
| `32K_H12_dense` | `10.820 ms` | `10.819 ms` | `0.9998×` | `3205.5 / 3205.5 MB` |
| `32K_H24_dense` | `22.480 ms` | `22.505 ms` | `1.0011×` | `6393.1 / 6393.1 MB` |
| `32K_H48_dense` | `41.691 ms` | `41.469 ms` | `0.9947×` | `12774.2 / 12774.2 MB` |
| `8K_H24_varlen` | `5.887 ms` | `5.890 ms` | `1.0004×` | `1618.0 / 1618.0 MB` |
| `16K_H48_varlen` | `21.697 ms` | `21.696 ms` | `0.9999×` | `6416.6 / 6416.6 MB` |

#### B. `nmz5`（BW1100 / `gfx938`）

| 形态 | `torch 2.11` 均值 | `torch 2.13` 均值 | 对比（`2.13 / 2.11`） | 峰值显存（2.11 / 2.13） |
|---|---|---|---|---|
| `4K_H12_dense` | `1.470 ms` | `1.487 ms` | `1.0112×` | `399.2 / 399.2 MB` |
| `8K_H12_dense` | `2.683 ms` | `2.701 ms` | `1.0067×` | `802.4 / 802.4 MB` |
| `8K_H24_dense` | `5.010 ms` | `5.044 ms` | `1.0068×` | `1607.8 / 1607.8 MB` |
| `8K_H48_dense` | `9.607 ms` | `9.636 ms` | `1.0031×` | `3203.6 / 3203.6 MB` |
| `16K_H24_dense` | `9.857 ms` | `9.859 ms` | `1.0002×` | `3203.5 / 3203.5 MB` |
| `32K_H12_dense` | `9.797 ms` | `9.787 ms` | `0.9990×` | `3205.5 / 3205.5 MB` |
| `32K_H24_dense` | `19.300 ms` | `19.308 ms` | `1.0005×` | `6393.1 / 6393.1 MB` |
| `32K_H48_dense` | `37.016 ms` | `37.136 ms` | `1.0032×` | `12774.2 / 12774.2 MB` |
| `8K_H24_varlen` | `5.182 ms` | `5.181 ms` | `0.9998×` | `1618.0 / 1618.0 MB` |
| `16K_H48_varlen` | `18.986 ms` | `18.987 ms` | `1.0001×` | `6416.6 / 6416.6 MB` |

**结论**：两个架构上 `torch 2.11` 与 `torch 2.13` 耗时完全一致（误差在 `±1%` 测量噪声内）、峰值显存逐字节相同、输出与梯度范数完全一致，无任何性能回退。
