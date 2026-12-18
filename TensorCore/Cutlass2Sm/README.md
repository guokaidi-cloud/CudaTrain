# Thor 上的 CUTLASS 2-SM GEMM

这个示例用 50 个 token 的线性投影解释两个 SM 如何协作计算一块输出。打开 [gemm.cuh](gemm.cuh) 可以看到 CUTLASS 模板和参数，打开 [main.cu](main.cu) 可以看到权重预打包、cuBLAS 校验与计时。示例只使用合成输入，无需模型权重。

## 编译和运行

在仓库根目录执行。已验证的环境为 NVIDIA Thor、CUDA 13.0、CMake 3.28 和 CUTLASS 4.4.2。脚本会[自动检测 GPU 和 CUTLASS 路径](../../README.md#一键编译-cuda-示例)。

```bash
bash compile.sh
./build/bin/cutlass_2sm_gemm
```

如需单独构建这个示例，将 `CUTLASS_ROOT` 指向含有 `include/` 和 `tools/util/include/` 的 [CUTLASS 源码目录](https://github.com/NVIDIA/cutlass)。

```bash
cmake -S . -B build/2sm -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=110 -DCUTLASS_ROOT=/path/to/cutlass
cmake --build build/2sm --target cutlass_2sm_gemm -j2
./build/2sm/bin/cutlass_2sm_gemm
```

## 对比不同的 CTA cluster

在仓库根目录运行以下命令。普通 `bash compile.sh` 仍只编译原有的 GEMM 基线，额外的静态模板按需编译。

```bash
bash compile.sh --clusters -j 4
python3 TensorCore/Cutlass2Sm/sweep.py --rounds 7 --iterations 1000
```

脚本只使用 Python 标准库。它对每个组合使用相同的输入和原始权重，先逐元素核对 cuBLAS 结果，再执行预热和计时。每轮以固定随机种子打乱各组合的执行顺序。表格显示每轮平均耗时的中位数（µs），delta 为相对 `2x1x1` 的耗时变化，负值更快。每轮数据保存在 `build/clusters-时间戳.csv`。用 `--csv 文件名` 指定新文件，已有文件不会被覆盖。

```bash
# 只比较沿输出通道方向扩展的组合。脚本总会补上基线。
python3 TensorCore/Cutlass2Sm/sweep.py --clusters 4x1x1 8x1x1
# 单独运行一个组合
./build/bin/cutlass_2sm_gemm_4x1x1 --iterations 1000
```

每个组合独立编译，固定 FP16、FP32 累加、2-SM MMA、`Tile<256,64,64>` 和 K 方向的 cluster 大小 1。cluster 内每两个 CTA 负责一块输出。第一维沿输出通道方向排列，第二维沿 token 方向排列。

| Cluster | CTA 数 | 每个 cluster 的输出块排列（通道 × token 方向） |
|---|---:|---|
| 2×1×1 | 2 | 1 × 1 |
| 4×1×1 | 4 | 2 × 1 |
| 8×1×1 | 8 | 4 × 1 |
| 2×2×1 | 4 | 1 × 2 |
| 4×2×1 | 8 | 2 × 2 |
| 2×4×1 | 8 | 1 × 4 |

50 个 token 只需要一列 64 宽的输出块。第二维大于 1 时，cluster 会包含没有有效 token 的位置。第一维较大也可能造成尾部空块，例如 QKV 需要 10 个输出块，而 `8x1x1` 每组有 4 个。比较 `4x1x1` 和 `2x2x1` 可以固定 CTA 数，观察方向的影响。

本实验将 cluster 限制为最多 8 个 CTA，第一维必须为偶数。另两个候选 `2x3x1` 和 `6x1x1` 在 Thor、CUTLASS 4.4.2 和本 Tile 下无法通过 TMA 描述符的分块整除检查，故未纳入测试。

## 联合调优 Tile 和 Cluster

```bash
bash compile.sh --tune -j 12
python3 TensorCore/Cutlass2Sm/tune.py --confirm-rounds 7
```

调优使用 8 种 Tile（通道 128/256，token 32/64，K 步长 64/128）和上面的 6 种 Cluster，共 48 个静态配置。保留原有的 6 个可执行文件名。其他配置在文件名里标明 Tile，例如 `build/bin/cutlass_2sm_gemm_4x1x1_tile_128x32x64`。默认同时生成 PTX 和 SASS。

- `single` 连续发射单个 GEMM，复用同一份权重。
- `graph18` 在一张 CUDA Graph 中串行执行 18 个相同形状的 GEMM。输入相同，18 份权重内容相同但地址不同，输出也分别存储。每个输出均与 cuBLAS 参考结果比较。计时按 GEMM 次数归一化。这个测试同时改变了发射方式和权重工作集，无法单独量化缓存影响。
- 默认初筛打乱全部组合，每个投影和模式测 5 批，每批 540 次 GEMM。选取每项前两名的并集，以及原 Tile 的 2×1×1、4×1×1 两个对照组，每轮重新打乱复测。默认复测 5 轮，每轮 1800 次，示例命令增加到 7 轮。每种模式计时前预热 20 次发射。
- `build/tune-时间戳/` 下的 `raw.csv` 保存每批均值，`screen.csv` 和 `confirm.csv` 分别按初筛和复测的中位数排名。单位为微秒。耗时降幅为正表示更快，两个对照组固定使用 Tile 256×64×64。可用 `--output` 指定新目录。运行 `python3 TensorCore/Cutlass2Sm/tune.py --help` 查看其余参数。

## 为什么 GEMM 参数是 N、50、K

从模型看，输入为行主序的 `X[50,K]` 和 `W[N,K]`，输出为 `Y[50,N] = X × Wᵀ`。将等式转置，得到 `Yᵀ = W × Xᵀ`。这样就可以把较长的输出通道维 N 放在 CUTLASS 的第一维，较短的 50 放在第二维。

| 角色 | GPU 上的行主序缓冲区 | CUTLASS 的列主序矩阵 |
|---|---|---|
| A | 预先转置并连续存放的 Wᵀ，形状 [K,N] | W，形状 [N,K] |
| B | X，形状 [50,K] | Xᵀ，形状 [K,50] |
| D | Y，形状 [50,N] | Yᵀ，形状 [N,50] |

例如，权重 `W[i,j]` 存在 `packed[j*N+i]`。同一个地址既是行主序 [K,N] 的第 j 行第 i 列，也是列主序 [N,K] 的第 i 行第 j 列。权重只在准备阶段搬一次，X 和 Y 直接复用原内存。CuTe 描述 B 的步长时按「输出列、归约维、批次」传入 `{50,K,1}`。

## 两个 SM 怎么分工

- `Tile<256,64,64>` 定义一个输出块有 256 个通道、64 个 token 位置，每次沿 K 推进 64。这里仅有 50 个有效位置，CUTLASS 处理边界。
- `Cluster<2,1,1>` 和两个 `2Sm` 调度策略让两个线程块（CTA）在两个 SM 上协作处理一个输出块。整次矩阵乘可以同时调度多组 CTA。
- `Main` 使用 TMA 搬运数据，以 Tensor Core 做 FP16 乘法和 FP32 累加。`StageCountAutoCarveout` 扣除收尾阶段的共享内存用量，再决定主循环的流水线级数。
- `Epi` 负责写回。这里 α=1、β=0，不读原输出，也不加偏置，最终写回 FP16。`kAlignment=8` 表示按 8 个 FP16 元素对齐，共 16 字节。
- `Sm100` 是这里选用的 CUTLASS 算子架构标签。实际生成的设备代码由编译选项指定为 Thor 的 `sm_110a`。

| 投影 | 输入 X | 输出 Y | 输出块数 | K 方向迭代数 |
|---|---|---|---:|---:|
| QKV | 50 × 1024 | 50 × 2560 | 10 | 16 |
| Gate/Up | 50 × 1024 | 50 × 8192 | 32 | 16 |
| Down | 50 × 4096 | 50 × 1024 | 4 | 64 |

QKV 将三个投影沿输出通道合并。Gate/Up 同样合并两组权重，输出仍需另做激活与逐元素乘法。该示例只覆盖这三次 GEMM，不包含 RoPE、KV 缓存管理或 Attention。

## 如何读结果

每个形状先用原始权重调用 cuBLAS，再用预打包的权重调用 CUTLASS。程序逐元素比较结果，出现差异会打印坐标并以非零状态退出。测试数据取自 [-8,8] 内的整数除以 32，任意 FP32 部分和的分子绝对值最多为 4096 × 8 × 8，能精确表示。因此这里可以直接比较两个 FP16 输出。真实模型权重需要另设误差容限。

每行 `PASS` 给出校验元素数和平均耗时。初始化算子并分配工作区后，程序预热 20 次，用 CUDA Event 计时，默认重复 200 次。计时只覆盖重复运行的 CUTLASS GEMM，排除了权重打包、内存分配、主机拷贝和 cuBLAS 校验。相同权重连续使用有利于缓存命中，单次计时无法直接代表整个模型的延迟。

## 如何确认用到了双 CTA 指令

通过 `bash compile.sh --clusters` 构建后，可以直接查询各个组合的汇编。以下命令检查 4×1×1 中的双 CTA 矩阵乘加和 TMA 多播。

```bash
grep -nE 'UTCHMMA\.2CTA|UTMALDG.*MULTICAST' build/asm/cutlass_2sm_gemm_4x1x1.sass
grep -nF 'tcgen05.mma.cta_group::2' build/asm/cutlass_2sm_gemm_4x1x1.ptx
```

在 Thor 上执行 `bash compile.sh` 后，可以查看设备端的反汇编并检查越界访问。单独构建时请使用 `build/2sm/bin/` 下的程序。

```bash
cuobjdump --dump-sass ./build/bin/cutlass_2sm_gemm | grep -m 3 'UTCHMMA\.2CTA'
compute-sanitizer --tool memcheck --error-exitcode 1 ./build/bin/cutlass_2sm_gemm
```

本次验证在反汇编中看到了 `UTCHMMA.2CTA`，三种形状共校验 588,800 个元素，memcheck 报告 0 个错误。性能测试请直接运行可执行文件，检测工具会增加执行时间。
