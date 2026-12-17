"""Triton 入门：一维向量加法。先看 kernel，再看 Python 启动函数。"""

import argparse

import torch
import triton
import triton.language as tl
import triton.testing


BLOCK_SIZES = (128, 256, 512, 1024)


@triton.jit
def vector_add_kernel(a_ptr, b_ptr, out_ptr, count, BLOCK_SIZE: tl.constexpr):
    # 1. 当前 program 负责一块数据；不同 program 处理不同的块。
    block_id = tl.program_id(axis=0)

    # 2. 一次生成整块的元素索引，而不是像 CUDA 那样手写 threadIdx。
    indices = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    # 3. 最后一块可能不满。读和写都要用 mask 防止越界。
    valid = indices < count
    a = tl.load(a_ptr + indices, mask=valid, other=0.0)
    b = tl.load(b_ptr + indices, mask=valid, other=0.0)

    # 4. 对整块逐元素相加；实际线程映射和指令生成交给编译器。
    result = a + b
    tl.store(out_ptr + indices, result, mask=valid)


def vector_add(a: torch.Tensor, b: torch.Tensor, block_size: int = 1024):
    """计算 out = a + b；仅支持同设备、同类型、连续的一维 CUDA 浮点张量。

    教学范围：float32 / float16，不实现广播、任意 stride 或 autograd。
    """
    if not a.is_cuda or not b.is_cuda:
        raise ValueError("输入必须是 CUDA 张量")
    if a.device != b.device:
        raise ValueError("两个输入必须在同一块 GPU 上")
    if a.ndim != 1 or b.ndim != 1 or a.shape != b.shape:
        raise ValueError("输入必须是一维且形状相同，不支持广播")
    if not a.is_contiguous() or not b.is_contiguous():
        raise ValueError("输入必须连续；可先调用 .contiguous()")
    if a.dtype != b.dtype or a.dtype not in (torch.float32, torch.float16):
        raise ValueError("输入类型必须相同，且为 float32 或 float16")
    if a.requires_grad or b.requires_grad:
        raise ValueError("本示例不支持自动求导；可用 .detach() 进行前向学习")
    if block_size not in BLOCK_SIZES:
        raise ValueError(f"block_size 必须是 {BLOCK_SIZES} 之一")

    output = torch.empty_like(a)
    count = a.numel()
    if count == 0:
        return output  # 空张量无需启动 kernel，避免零大小 grid。

    # 向上取整。例如 count=2500、BLOCK_SIZE=1024 时，启动 3 个 program。
    grid = (triton.cdiv(count, block_size),)
    with torch.cuda.device(a.device):
        # 张量参数自动转换为设备指针；BLOCK_SIZE 是编译期常量。
        vector_add_kernel[grid](
            a, b, output, count, BLOCK_SIZE=block_size, num_warps=4
        )
    # GPU 执行是异步的；后续同一 CUDA stream 上的操作会按顺序执行。
    return output


def check_correctness(block_size: int):
    """和 PyTorch 对照，重点观察整块边界两侧的长度。"""
    sizes = (0, 1, block_size - 1, block_size, block_size + 1, 98435)
    for dtype in (torch.float32, torch.float16):
        for size in sizes:
            a = torch.randn(size, device="cuda", dtype=dtype)
            b = torch.randn_like(a)
            actual = vector_add(a, b, block_size)
            rtol, atol = (1e-5, 1e-6) if dtype == torch.float32 else (1e-3, 1e-3)
            torch.testing.assert_close(actual, a + b, rtol=rtol, atol=atol)
    print(f"正确性检查通过：float32 / float16，长度 {sizes}")


def benchmark(a: torch.Tensor, b: torch.Tensor, block_size: int):
    """预分配输出，避免把输出分配差异混进两个实现的比较。"""
    if a.numel() == 0:
        print("空张量跳过性能测试")
        return

    out_triton = torch.empty_like(a)
    out_torch = torch.empty_like(a)
    grid = (triton.cdiv(a.numel(), block_size),)

    def launch_triton():
        vector_add_kernel[grid](
            a, b, out_triton, a.numel(), BLOCK_SIZE=block_size, num_warps=4
        )

    with torch.cuda.device(a.device):
        # 先编译并执行一次，排除首次 JIT 编译；do_bench 还会预热并重复计时。
        launch_triton()
        torch.add(a, b, out=out_torch)
        torch.testing.assert_close(out_triton, out_torch)
        triton_ms = triton.testing.do_bench(launch_triton)
        torch_ms = triton.testing.do_bench(lambda: torch.add(a, b, out=out_torch))

    # 每个元素读 a、读 b、写 out，共 3 次元素大小的逻辑内存流量。
    logical_bytes = 3 * a.numel() * a.element_size()
    for name, elapsed_ms in (("Triton", triton_ms), ("PyTorch", torch_ms)):
        gbps = logical_bytes / (elapsed_ms * 1e-3) / 1e9
        print(f"{name:7s}: {elapsed_ms * 1000:9.3f} us，逻辑有效带宽 {gbps:9.2f} GB/s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=98435, help="向量长度，允许为 0")
    parser.add_argument("--block-size", type=int, choices=BLOCK_SIZES, default=1024)
    parser.add_argument("--dtype", choices=("float32", "float16"), default="float32")
    parser.add_argument("--benchmark", action="store_true", help="额外运行性能测试")
    args = parser.parse_args()
    if args.size < 0:
        parser.error("--size 必须大于或等于 0")
    if not torch.cuda.is_available():
        parser.exit(1, "需要可用的 NVIDIA GPU 和 CUDA 版 PyTorch；请阅读 README.md 的环境准备。\n")

    torch.manual_seed(0)
    print(f"GPU: {torch.cuda.get_device_name()}")
    print(f"PyTorch: {torch.__version__}，Triton: {triton.__version__}")
    check_correctness(args.block_size)

    dtype = getattr(torch, args.dtype)
    a = torch.randn(args.size, device="cuda", dtype=dtype)
    b = torch.randn_like(a)
    result = vector_add(a, b, args.block_size)
    torch.testing.assert_close(result, a + b)
    max_error = (result - (a + b)).abs().max().item() if args.size else 0.0
    print(f"N={args.size}，BLOCK_SIZE={args.block_size}，dtype={args.dtype}")
    print(f"最大绝对误差：{max_error:.6g}")
    print(f"前 8 个结果：{result[:8].cpu().tolist()}")

    if args.benchmark:
        benchmark(a, b, args.block_size)


if __name__ == "__main__":
    main()
