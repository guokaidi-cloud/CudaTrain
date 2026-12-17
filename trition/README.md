# Triton 入门：向量加法 kernel

目录按需求命名为 `trition/`；编程语言和 Python 包的名称是 **Triton**，代码中使用 `import triton`。

从 [vector_add.py](vector_add.py) 开始，目标是计算 `out[i] = a[i] + b[i]`。这个例子没有归约、线程间通信或 Tensor Core 操作，适合先掌握数据分块、指针运算、mask 和 kernel 启动。

它与仓库已有的 [CUDA 向量加法](../ElementWise/add.cu) 对应，可以边读边比较。

## 1. 环境准备与运行

需要 NVIDIA GPU、可用的驱动、CUDA 版 PyTorch，以及支持该 GPU 的 Triton。这个 Python 示例独立运行，无需修改仓库的 CMake，也不需要手动调用 `nvcc`。

如果已有可用的 PyTorch/Triton 环境，直接使用该环境。新环境可以这样准备（在本仓库根目录执行）：

```bash
cd trition
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

先按 [PyTorch 官方安装选择器](https://pytorch.org/get-started/locally/) 选择与你的平台和驱动兼容的 CUDA 版 PyTorch，再安装 Triton：

```bash
python -m pip install triton
python -c "import torch, triton; print(torch.__version__, triton.__version__); print('CUDA available:', torch.cuda.is_available())"
```

`CUDA available` 应为 `True`。安装方式和兼容性以 [Triton 官方安装文档](https://triton-lang.org/main/getting-started/installation.html) 为准。**Thor / Jetson 等 ARM64 平台**还需要匹配设备系统、CUDA 和 GPU 架构的包；不能直接套用 x86_64 的 wheel，也不能仅凭 `nvidia-smi` 成功就判断 PyTorch 可用。

在 `trition/` 下运行：

```bash
# 默认长度故意不是 1024 的整数倍，便于检查尾部 mask。
python vector_add.py

# 改变每个 program 处理的元素数量和数据类型。
python vector_add.py --size 2500 --block-size 256 --dtype float16

# 先验证，再对比 Triton / PyTorch 的执行时间和逻辑有效带宽。
python vector_add.py --size 16777216 --block-size 1024 --benchmark
```

脚本先用 float32、float16 分别检查 `0、1、BLOCK_SIZE-1、BLOCK_SIZE、BLOCK_SIZE+1、98435` 这些长度，再验证指定长度并打印误差。首次执行会触发 JIT 编译，耗时较长是正常的。

本示例只接受同设备、同类型、形状相同且连续的一维 float32/float16 CUDA 张量；不实现广播、任意 stride 或自动求导。遇到非连续张量时，可在调用前显式 `.contiguous()`；需要训练时应另行实现 autograd 接口。

### 本机 Thor 的运行方式（已验证）

2026-11-20 实测环境：NVIDIA Thor（计算能力 11.0）、CUDA Toolkit 13.0、PyTorch `2.10.0+cu130`、Triton `3.6.0`。

本机系统 Python 没有安装这两个包，验证时复用了现有虚拟环境。下面的命令可以直接运行示例：

```bash
cd /home/nvidia/synapx/kaidiguo/CudaTrain
TRITON_PTXAS_BLACKWELL_PATH=/usr/local/cuda/bin/ptxas \
  /home/nvidia/synapx/kaidiguo/policy-infra/.venv/bin/python \
  trition/vector_add.py
```

当前这份 Triton 包自带的 `ptxas-blackwell` 会报 `Value 'sm_110a' is not defined for option 'gpu-name'`。指定系统 CUDA 13.0 的 `ptxas` 后验证通过。`TRITON_PTXAS_BLACKWELL_PATH` 是此版本 Blackwell 编译路径使用的覆盖变量，仅设置 `TRITON_PTXAS_PATH` 不会覆盖这一路径；可对照 [Triton 3.6.0 的工具配置源码](https://github.com/triton-lang/triton/blob/v3.6.0/python/triton/knobs.py) 查看。这个环境变量只作用于本次命令。

已验证四种 `BLOCK_SIZE` × 两种浮点类型 × 六种边界长度，共 48 组；默认示例和 float16 示例的最大绝对误差均为 0。另已运行 `N=16777216` 的性能对比和空输入的跳过计时分支。以后切换 Python 环境或 Triton 版本时，请重新运行检查。

## 2. 建议按这个顺序读代码

1. **`vector_add_kernel`：GPU 上的计算。** `@triton.jit` 标记需要编译的函数；函数中的 `tl.*` 是 Triton 的 GPU 运算接口。
2. **`vector_add`：CPU 上的启动代码。** Python/PyTorch 检查输入、分配输出，然后用 `kernel[grid](...)` 提交任务。
3. **`check_correctness`：检查结果。** 把 `a + b` 作为参考，特别关注非整块长度。
4. **`benchmark`：测量性能。** 预分配两个实现的输出，先编译、预热，再用 `triton.testing.do_bench` 重复计时。

PyTorch 在这里负责创建和管理张量；向量加法由自定义 Triton kernel 执行。返回输出张量时 GPU 可能还在异步工作；同一 CUDA stream 的后续运算会遵守顺序，`.cpu()`、`.item()` 等操作会在需要时等待结果。

## 3. 理解 program、BLOCK_SIZE 和 mask

CUDA 入门时通常从“一个线程处理一个元素”开始，Triton 则让你描述“一个 program 处理一块元素”。编译器负责把这块工作映射到线程和指令。

例如，`N=2500`、`BLOCK_SIZE=1024`：

| program id | 生成的元素索引 | 实际有效范围 |
|---|---|---|
| 0 | 0～1023 | 全部有效 |
| 1 | 1024～2047 | 全部有效 |
| 2 | 2048～3071 | 2048～2499；剩下的位置由 mask 屏蔽 |

- `tl.program_id(axis=0)`：获取当前 program 在一维 grid 中的编号。
- `tl.arange(0, BLOCK_SIZE)`：生成整块的相对索引，是一个 Triton 张量表达式，不是 Python 循环。
- `a_ptr + indices`：按元素类型计算一组地址；无需自己乘 `sizeof(float)`。
- `tl.load(..., mask=valid, other=0.0)`：有效位置读取内存，无效位置不读取并返回 0。
- `tl.store(..., mask=valid)`：只写有效位置；不能因为读时用了 mask 就省略写时的 mask。
- `triton.cdiv(N, BLOCK_SIZE)`：向上取整，确保最后不足一块的数据也有 program 处理。
- `BLOCK_SIZE: tl.constexpr`：编译期常量，可用于 `tl.arange` 的形状；修改它可能产生新的编译版本。

这个示例只允许 `BLOCK_SIZE=128/256/512/1024`，均为 2 的幂，符合这里的 `tl.arange` 用法。

**`BLOCK_SIZE` 是每个 program 的元素数，不是线程数。** NVIDIA GPU 上这里设置 `num_warps=4`，通常对应 128 个线程；`BLOCK_SIZE=1024` 时每个线程会承担多个元素。不要将 `tl.arange` 中的每个位置理解成一个独立线程。

## 4. 和 CUDA 写法对照

| 概念 | CUDA 朴素向量加法 | 本例 Triton |
|---|---|---|
| 工作单位 | 一个线程处理一个元素 | 一个 program 处理一块元素 |
| 块编号 | `blockIdx.x` | `tl.program_id(0)` |
| 元素索引 | `blockIdx.x * blockDim.x + threadIdx.x` | `program_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)` |
| 边界保护 | `if (idx < n)` | `tl.load` 和 `tl.store` 的 `mask` |
| 启动 | `kernel<<<grid, block>>>(...)` | `kernel[grid](..., BLOCK_SIZE=..., num_warps=4)` |

这里的对照用于理解，不表示 `BLOCK_SIZE` 与 CUDA 的 `blockDim.x` 一一相等。也无需给这个 kernel 添加线程同步：不同 program 的写入范围互不重叠，每个输出只依赖同一位置的两个输入。

## 5. 怎么看性能结果

对于 float32，每个元素逻辑上读两个 4 字节输入、写一个 4 字节输出，因此逻辑有效带宽为：

```text
GB/s = (3 × N × element_size) / (耗时毫秒 × 10^-3) / 10^9
```

脚本的计时排除了首次 JIT 编译和输出张量分配。小数组容易受启动开销影响；连续重复测试时缓存也会影响结果，所以这里的带宽不能直接当作物理 DRAM 带宽。向量加法是学习用例，不保证比 PyTorch 更快；先保证正确，再比较不同长度与 `BLOCK_SIZE`。

## 6. 学习链接与推荐顺序

以下链接核验于 **2026-11-20**；官方 `main` 文档会随开发更新，API 行为应结合安装版本查看。

| 顺序 | 官方资料 | 建议重点 |
|---|---|---|
| 1 | [Vector Addition](https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html) | 对照本例理解 program、索引、mask 和计时 |
| 2 | [triton.language API](https://triton-lang.org/main/python-api/triton.language.html) | 遇到不熟悉的 `tl.load`、`tl.store`、`tl.arange` 时查阅 |
| 3 | [Fused Softmax](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html) | 学习归约，以及融合运算如何减少中间数据读写 |
| 4 | [Matrix Multiplication](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html) | 学习二维分块、stride、`tl.dot` 和自动调优 |
| 5 | [Debugging Triton](https://triton-lang.org/main/programming-guide/chapter-3/debugging.html) | 使用打印、断言和解释器排查问题 |
| 查阅 | [官方教程目录](https://triton-lang.org/main/getting-started/tutorials/index.html) | 继续学习 LayerNorm、Attention 等算子 |
| 查阅 | [Triton 源码仓库](https://github.com/triton-lang/triton) | 查兼容性、教程源码和版本变更 |

这个示例的编程模型可与官方 Vector Addition 教程对照学习；本目录补充了中文注释、输入约束、边界检查用例和命令行运行方式。

## 7. 动手练习

1. 分别运行 `--size 1023`、`1024`、`1025`，用纸笔算出 grid 和最后一块的 mask。
2. 保持长度不变，尝试四种 `--block-size` 并加上 `--benchmark`，观察元素数与线程数的区别。
3. 将计算改为 `tl.maximum(a + b, 0.0)`，同步把参考结果改成 `torch.relu(a + b)`，练习融合 Add + ReLU。
4. 读完 Softmax 教程后，再尝试一行一个 program 的归约。

调试时可在 kernel 中临时加入 `tl.device_print("indices", indices)`，只用小规模输入观察。解释器模式的用法和限制见上面的调试文档；本脚本按 CUDA 执行设计，不能只设置 `TRITON_INTERPRET=1` 就假定它支持无 GPU 运行。
