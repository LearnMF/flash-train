# flash-train KDA 独立交付包使用说明（gfx936 + gfx938 / DTK 26.10 / PyTorch 2.13）

本分支（`release/kda-dtk2610-torch213`）用于独立交付 **KDA（Kimi Delta Attention）** 的 `flash-train` wheel 包与接入说明。

- **源码基线**：基于 `feat/kda-gfx936-gfx938-cp-varlen`（PR `#57`），KDA 内核、C++ API 与 PyTorch 绑定与开源仓 `HYGON-AI/flash-train@zhipu` 保持一致；不含当前 `zhipu` 分支中受 AICC 编译阻塞的其他算子代码，可稳定独立构建。
- **硬件支持**：**单个胖包（fat wheel）同时支持 `gfx936`（BW1000）与 `gfx938`（BW1100 / BW1102 / BW1300）**，编译目标为 `FTRAIN_HYGON_HIP_ARCHS="gfx936;gfx938"`，运行时按 `gcnArchName` 自动分派（gfx936 走 mk3 基线，gfx938 走 gfx938 专属优化），调用方无需区分卡型。
- **功能范围**：BF16、K = V = 128、前向 + 反向、定长与 packed 变长（`cu_seqlens`）、Chunkwise Context Parallel（`CP = 1` 与 `CP > 1`，支持定长及 packed `contiguous` 布局）。

---

## 1. 预编译 wheel 适配环境与注意事项

| 项目 | 预编译 wheel 环境 |
|---|---|
| DTK | `26.10`（HIP `7.2.26365`） |
| PyTorch | `2.13.0` |
| Python | `3.12`（`cp312`） |
| 目标架构 | `gfx936;gfx938`（单包同时支持） |
| 构建参考镜像 | `megatron:0.19.2-ubuntu22.04-dtk2610-py3.12-20261127-0829` |
| 预编译包下载 | [kda-gfx936-gfx938-dtk2610-torch213](https://github.com/LearnMF/flash-train/releases/tag/kda-gfx936-gfx938-dtk2610-torch213)（附件 `flash_train-0.1.0-cp312-cp312-linux_x86_64.whl`，MD5 `273b0bc95a5bbfcdea45ad5f19482be7`） |

**重要提示**：
1. **ABI 绑定**：`_flash_train_torch*.so` 通过 `pybind11` 动态链接 `libtorch` / `libtorch_python`，因此预编译 wheel 绑定 **DTK 26.10 + PyTorch 2.13.x + Python 3.12**。若目标容器的 Python / PyTorch / DTK 版本不同，请直接按第 5 节从本分支源码重编（约 2–3 分钟）。
2. **包内容与覆盖提示**：本独立交付包只包含 **KDA**（及基础 GEMM 样例），不包含 GDN / DSA / mHC。执行 `--force-reinstall` 会覆盖容器内原有的 `flash-train` 包。
3. **无需额外安装 `hip_kda`**：KDA 的手写 HIP 内核（G2）已打进 `flash_train/libflash_train.so`，训练时也**无需设置任何 `FTRAIN_*` 环境变量**。

---

## 2. 安装与快速冒烟验证

### 2.1 下载并安装预编译 wheel

```bash
# 从 Release 下载（也可直接取集群/飞书分发的同名文件）
curl -fLO https://github.com/LearnMF/flash-train/releases/download/kda-gfx936-gfx938-dtk2610-torch213/flash_train-0.1.0-cp312-cp312-linux_x86_64.whl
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

如果你的容器不是 `DTK 26.10 + PyTorch 2.13.0 + Python 3.12`，直接在目标容器里执行以下命令从本分支编译即可（单包仍同时包含 `gfx936;gfx938`）：

```bash
git clone -b release/kda-dtk2610-torch213 https://github.com/LearnMF/flash-train.git
cd flash-train

python3 -m pip install "scikit-build-core>=1.0" "cmake>=3.29" ninja pybind11
# Ubuntu 22.04 镜像若缺 librt.so 开发软链，需先补齐：
[ -e /usr/lib/x86_64-linux-gnu/librt.so ] || ln -s /lib/x86_64-linux-gnu/librt.so.1 /usr/lib/x86_64-linux-gnu/librt.so

PYTHON=python3 bash build_wheel.sh
python3 -m pip install --no-deps --force-reinstall dist/flash_train-*.whl
```

> 默认编译目标为 `gfx936;gfx938`。如需限定单卡型加速编译，可传 `FTRAIN_HYGON_HIP_ARCHS=gfx936` 或 `gfx938`。

---

## 6. 本次发包构建与验证记录（2026-12-04）

### 6.1 构建产物核验

- **构建节点与镜像**：`bw52`（8×BW1000 / `gfx936`），镜像 `megatron:0.19.2-ubuntu22.04-dtk2610-py3.12-20261127-0829`
- **环境版本**：`Python 3.12.12`、`PyTorch 2.13.0`、`DTK 26.10`（`HIP 7.2.26365`）、HIP 编译器 `/opt/dtk/llvm/bin/clang++`（17.0.0）
- **Wheel 产物**：`flash_train-0.1.0-cp312-cp312-linux_x86_64.whl`（2,593,287 B / 2.5 MiB）
  - **MD5**：`273b0bc95a5bbfcdea45ad5f19482be7`
  - **SHA256**：`ebd7936c41310d8c116f5891645fd49412dc4ea0933cc14ae58f444e5de9ae26`
- **双架构目标码核验**（`libflash_train.so`）：确认同时内嵌 `hipv4-amdgcn-amd-amdhsa--gfx936` 与 `hipv4-amdgcn-amd-amdhsa--gfx938` 两套设备代码。

### 6.2 单元测试与多卡 Chunkwise CP 精度核验（bw52 / gfx936）

- **全量 Python 单元测试**：`pytest tests/python/` **137 passed**（耗时 147.5 s，0 failed）。
- **文档冒烟脚本**：直接执行第 2.3 节脚本通过（`device: BW1000 64G`，`module: flash_train.torch.kda`）。
- **多卡 Chunkwise CP 数值校验**（`torchrun` 2 卡 / 4 卡 vs 单卡全序列参考，`T=4096, H=24, D=128`）：

| 用例 | `o` / `dq` / `dk` / `dv` / `dg` / `dbeta` 相对误差 | `dA_log` 相对误差 | `ddt_bias` 相对误差 |
|---|---|---|---|
| `CP2` 定长（`4096`） | **`0.00e+00`**（逐位一致） | `1.46e-07` | `2.43e-03` |
| `CP2` packed 变长（`[0, 1024, 2560, 4096]`） | **`0.00e+00`**（逐位一致） | `1.08e-07` | `2.38e-03` |
| `CP4` 定长（`4096`） | **`0.00e+00`**（逐位一致） | `1.65e-07` | `2.30e-03` |
| `CP4` packed 变长（`[0, 1024, 2560, 4096]`） | **`0.00e+00`**（逐位一致） | `1.58e-07` | `2.36e-03` |

> `ddt_bias` 约 `2.3–2.4e-3` 源于分段求和时每段舍入到 bf16，与 FLA Chunkwise CP 契约一致。

### 6.3 Megatron-LM-k3 端到端小规模训练验证（bw52 / 8×gfx936）

基于 `Megatron-LM-k3`（`KDA_IMPL=ft`，确认 `chunk_kda.__module__ == flash_train.torch.kda`，mock varlen 数据，BF16，Adam，GBS=8，MBS=1，EP=4，seed 20261010）：

| 配置 | 层模式 | 并行与序列 | 步数 | 稳态步时（中位数） | 吞吐（TFLOP/s/GPU） | Rank 0 峰值 reserved | `lm loss`（首步 → 末步） | 异常/NaN |
|---|---|---|---|---|---|---|---|---|
| 混合层基线（含 KDA + MLA + MoE + MTP） | `K-KE+E/+E` | `TP2 / CP1 / 2K`，`H_kda=32` | 6 | `317.5 ms`（iter 3–6） | `17.0` | `4650 MB` | `10.825 → 8.420` | `0 / 0` |
| KDA-only 定长 CP2 | `K-KEKE/KE` | `TP4 / CP2 / 32K`，`H_kda=96` | 8 | **`2124.1 ms`**（iter 3–8） | **`75.4`** | `16760 MB` | `10.801 → 9.633`（第 6 步 `9.711`） | `0 / 0` |
| KDA-only packed 变长 CP2 | `K-KEKE/KE` | `TP4 / CP2 / 32K`（`min=512, mean=4096`），`H_kda=96` | 8 | `279.5–301.0 ms`（iter 5–6，已命中编译缓存¹） | `56.2–59.6` | `17450 MB` | `10.794 → 8.174` | `0 / 0` |

¹ packed 变长场景下每个 step 的动态 shape 变化会触发 Megatron `--attn-res-impl compile` 的 `torch.compile` 重编译（已按说明设置 `DYNAMO_CACHE_SIZE_LIMIT=512`；命中缓存的 iter 5–6 稳态步时为 `280–301 ms`）。

> **关于 `gfx938` 实测说明**：本次 `libflash_train.so` 已确认完整编入 `gfx938` 设备目标码且源码与此前在 `nmz5`（BW1102 / `gfx938`）通过 137 项测试及 CP2/CP4 校验的代码完全一致；今日因 `nmz5` 节点驱动挂起暂未在其上复跑本 wheel，待可用 `gfx938` 节点恢复后可直接用同一 wheel 在 `gfx938` 上跑第 2.3 节冒烟脚本复核。

