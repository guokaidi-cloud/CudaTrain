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

每行 `PASS` 给出校验元素数和平均耗时。初始化算子并分配工作区后，程序预热 20 次，用 CUDA Event 计时 200 次。计时只覆盖重复运行的 CUTLASS GEMM，排除了权重打包、内存分配、主机拷贝和 cuBLAS 校验。相同权重连续使用有利于缓存命中，单次计时无法直接代表整个模型的延迟。

## 如何确认用到了双 CTA 指令

在 Thor 上执行 `bash compile.sh` 后，可以查看设备端的反汇编并检查越界访问。单独构建时请使用 `build/2sm/bin/` 下的程序。

```bash
cuobjdump --dump-sass ./build/bin/cutlass_2sm_gemm | grep -m 3 'UTCHMMA\.2CTA'
compute-sanitizer --tool memcheck --error-exitcode 1 ./build/bin/cutlass_2sm_gemm
```

本次验证在反汇编中看到了 `UTCHMMA.2CTA`，三种形状共校验 588,800 个元素，memcheck 报告 0 个错误。性能测试请直接运行可执行文件，检测工具会增加执行时间。
