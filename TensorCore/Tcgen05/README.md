# Thor 上的 tcgen05 异步矩阵乘与 TMEM

两个独立的 CUDA C++ 教学 demo，直接使用内联 PTX，仅依赖 CUDA Toolkit，不需要 PyTorch、CUTLASS 或 FlashRT。

## 它们分别是什么

- **`tcgen05.mma`**：第五代 Tensor Core 的矩阵乘累加指令。一个线程可以发起一个 tile 的矩阵乘，指令发起后，线程可以继续做与结果无关的工作；读取结果前必须等待完成。
- **TMEM（Tensor Memory）**：SM 内供 Tensor Core 使用的专用片上存储。MMA 的累加结果留在 TMEM，普通 CUDA 线程用 `tcgen05.ld` 读到寄存器后继续计算。它有专门的地址格式和访问指令，不能当普通 CUDA 指针直接读写。
- **两者的配合**：Tensor Core 在 TMEM 中累加，CUDA 线程可以同时准备数据或做其他计算，最终通过 barrier 交接结果。FA4 用更复杂的流水线把矩阵乘、softmax 和数据搬运组合起来。

本机实测为 NVIDIA Thor，计算能力 11.0，**20 个 SM**，每个 warp 32 个线程。`sm_110a` 是编译目标，110 不是 SM 数量。

## 两个 demo

| 文件 | 演示内容 | 校验方法 |
| --- | --- | --- |
| [tmem_roundtrip.cu](tmem_roundtrip.cu) | 分配 128×32 FP32 TMEM，写入、等待、读取到寄存器，计算 `2*x+1`，释放 TMEM | 逐元素与 CPU 结果比较 |
| [tcgen05_async_mma.cu](tcgen05_async_mma.cu) | 计算 `C=A*B^T`，A `[128,64]`、B `[64,64]`、C `[128,64]`；FP16 输入、FP32 累加 | 与 CPU double 累加参考比较，同时校验独立整数工作的 checksum |
| [common.cuh](common.cuh) | TMEM PTX 封装、CUDA 错误检查、参数处理和 CUDA Event 计时 | 两个 demo 共用 |

每个 CTA 有 128 个线程（4 个 warp），负责一个独立 tile。每个 warp 通过 `tcgen05.ld/st` 访问其对应的 32 行。TMEM demo 每个 CTA 分配 16 KiB，MMA demo 为 32 KiB。

## 编译

本机已用 **CUDA 13.0 / nvcc 13.0.48** 编译并运行通过。在仓库根目录执行 `bash compile.sh` 即可自动检测 Thor，生成 `build/bin/tmem_roundtrip` 和 `build/bin/tcgen05_async_mma`。

也可以只构建本目录的两个 demo，后文命令采用这种独立构建方式。

```bash
cd /home/nvidia/synapx/kaidiguo/CudaTrain/TensorCore/Tcgen05
bash build.sh
```

生成两个可执行文件：`build/tmem_roundtrip` 和 `build/tcgen05_async_mma`。

也可以分别编译：

```bash
/usr/local/cuda/bin/nvcc -std=c++17 -O3 -lineinfo \
  -gencode arch=compute_110a,code=sm_110a \
  tmem_roundtrip.cu -o build/tmem_roundtrip

/usr/local/cuda/bin/nvcc -std=c++17 -O3 -lineinfo \
  -gencode arch=compute_110a,code=sm_110a \
  tcgen05_async_mma.cu -o build/tcgen05_async_mma
```

手动编译前先执行 `mkdir -p build`。`build.sh` 支持通过 `NVCC=/其他路径/nvcc bash build.sh` 指定编译器。

这里明确只生成 `sm_110a`。本机 CUDA 13.0 单独使用 `-arch=sm_110a` 时，还会尝试生成不支持这些指令的通用 `sm_110` 版本，导致 PTX 汇编报错；请使用上面的完整 `-gencode` 参数。二进制面向 Thor，不适用于所有叫 Blackwell 的 GPU。

## 运行

```bash
cd /home/nvidia/synapx/kaidiguo/CudaTrain/TensorCore/Tcgen05
./build/tmem_roundtrip
./build/tcgen05_async_mma
```

默认运行 32 个 CTA，校验后预热 5 次，再对 100 次 kernel 调用计时。成功时打印 `PASS`；校验或 CUDA 调用失败会打印 `FAIL` 并返回非零退出码。

调整参数：

```bash
./build/tmem_roundtrip --blocks 1 --iterations 100 --seed 7
./build/tcgen05_async_mma --blocks 32 --iterations 100 --seed 7 --work 128
./build/tcgen05_async_mma --blocks 256 --iterations 100 --seed 2026 --work 1024
```

`--blocks` 为独立 tile 的数量；`--seed` 改变输入；`--iterations` 控制计时重复次数；MMA 的 `--work` 控制每个线程执行多少轮独立整数运算。`--help` 查看范围。

## 怎么看异步和 TMEM 的代码

TMEM demo 的顺序：

```text
warp 0 集体 alloc
    → CTA 同步，取得 TMEM 地址
    → 四个 warp 写入自己的 TMEM 行
    → wait::st + fence + CTA 同步
    → ld + wait::ld，读到寄存器
    → 普通 CUDA 运算 2*x+1
    → 最终结果写到 global memory
    → CTA 同步，warp 0 集体 dealloc/relinquish
```

MMA demo 的顺序：

```text
global memory 中的 FP16 A/B
    → CUDA 线程搬到 shared memory，并排成 MMA 要求的布局
    → 同步并发布 shared memory 写入
    → thread 0 发起 4 次 tcgen05.mma（每次 K=16）
    → commit：全部 MMA 完成后由硬件通知 mbarrier
    → 执行独立整数工作
    → 等待 mbarrier + tcgen05 fence
    → 从 TMEM 读取 FP32 C 到寄存器
    → 写最终结果到 global memory
```

它同时运行两种版本，工作量和输出相同：

- `wait_immediate`：发起 MMA → 等待 → 独立工作 → 读取结果。
- `work_before_wait`：发起 MMA → 独立工作 → 等待 → 读取结果。

`wait_mma()` 等待的是整个 MMA 队列完成，`tcgen05.wait::ld` 等待的是 TMEM 读取完成；单独的 `__syncthreads()` 不能代替这些异步完成等待。矩阵结果不依赖的工作可以放在等待之前。

**这是机制演示，短小 tile 不保证“等待前执行独立工作”更快。** 计时包含 shared memory 整理、同步、TMEM 分配/读取/释放和 kernel 发起间隙；不含 CPU 参考计算和主机与设备之间的数据传输。它不是纯 MMA 指令延迟，也不是 FA4 性能基准。demo 使用普通 CUDA load/store 准备 shared memory，没有实现 TMA、多级双缓冲或 softmax 流水线。

设备全局输入输出 buffer 在主机初始化时 `cudaMalloc` 一次，所有重复调用复用。kernel 内的 `tcgen05.alloc/dealloc` 是 **CTA 的片上 TMEM 资源管理**，与主机的 `cudaMalloc/cudaFree` 不同；这块 TMEM 随 CTA 生命周期使用，不能在主机初始化后跨 kernel 永久保留地址。

## 已完成的验证

2026-11-16，在本机 Thor 上：

| 配置 | TMEM | MMA 两种等待顺序 |
| --- | --- | --- |
| 1 CTA，seed=0，work=0 | 通过 | 通过 |
| 32 CTA，seed=7，work=128 | 通过 | 通过 |
| 256 CTA，seed=2026，work=1024 | 通过 | 通过 |

本组输入是 FP16 可精确表示的小数，各配置的矩阵和 TMEM 输出最大绝对误差均为 **0**；独立工作 checksum 全部通过。这不表示任意浮点输入与任意累加顺序都能逐位一致。

两个程序均通过 Compute Sanitizer 的 `memcheck`、`synccheck`（各 32 CTA），每项 `ERROR SUMMARY: 0 errors`。复现命令：

```bash
for demo in tmem_roundtrip tcgen05_async_mma; do
  /usr/local/cuda/bin/compute-sanitizer --tool memcheck --error-exitcode 99 \
    ./build/$demo --blocks 32 --iterations 2
  /usr/local/cuda/bin/compute-sanitizer --tool synccheck --error-exitcode 99 \
    ./build/$demo --blocks 32 --iterations 2
done
```

结果保存在 `build/validation.log`，检查器日志为 `build/{程序名}_{memcheck,synccheck}.log`。反汇编 `build/tcgen05_async_mma.sass` 确认每个模式包含 4 条原生 `UTCHMMA` 和对应 `UTCBAR` 指令。

## 官方参考

- [CUDA 13.0 / PTX ISA 9.0](https://docs.nvidia.com/cuda/archive/13.0.0/parallel-thread-execution/index.html)：9.7.16，TMEM 地址、描述符、访问限制、MMA 与异步同步规则。
- [CUTLASS Blackwell MMA 教程](https://github.com/NVIDIA/cutlass/blob/main/examples/cute/tutorial/blackwell/01_mma_sm100.cu)：使用 CuTe 抽象实现相同的硬件机制。
- [FlashAttention-4 作者说明](https://tridao.me/blog/2026/flash4/)：TMEM、异步 MMA 和 softmax 的流水线配合。
