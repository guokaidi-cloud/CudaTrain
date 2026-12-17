#include "common.cuh"
#include <cuda_fp16.h>

constexpr int M = 128;
constexpr int N = 64;
constexpr int K = 64;
constexpr int InstructionK = 16;

// A 以逻辑 [M,K]、B 以逻辑 [N,K] 输入，因此计算的是 C=A*B^T。
// shared memory 使用无 swizzle 的 K-major canonical 8x2 布局，每个向量是 8 个 half。
// 对于单个 k16 tile：前 8 个 half 按行排列，后 8 个 half 在各 8 行组的另一半。
__host__ __device__ constexpr int packed_index(int row, int k, int rows) {
    return (k / 16) * (rows * 16) + (row / 8) * 128 +
           ((k % 16) / 8) * 64 + (row % 8) * 8 + k % 8;
}

__device__ __forceinline__ uint64_t matrix_descriptor(const __half* pointer) {
    // 地址/stride 的单位都是 16 字节；bit46 必须为 1（descriptor version）。
    constexpr uint64_t leading_offset = 128 / 16;  // 相邻两个 k8 向量相距 128B。
    constexpr uint64_t stride_offset = 256 / 16;   // 相邻两个 8 行组相距 256B。
    return (static_cast<uint64_t>(smem_address(pointer)) >> 4) |
           (leading_offset << 16) | (stride_offset << 32) | (1ull << 46);
}

__device__ __forceinline__ void issue_mma(uint32_t destination, uint64_t a, uint64_t b, bool accumulate) {
    // FP16 A/B，FP32 D；M=128、N=64，A/B 都是 K-major；K=16 由 kind::f16 隐含。
    constexpr uint32_t instruction = (1u << 4) | ((N / 8) << 17) | ((M / 16) << 24);
    asm volatile("{\n"
                 " .reg .pred accumulate;\n"
                 " setp.ne.u32 accumulate, %4, 0;\n"
                 " tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, accumulate;\n"
                 "}\n" :: "r"(destination), "l"(a), "l"(b), "r"(instruction),
                 "r"(static_cast<uint32_t>(accumulate)) : "memory");
}

__device__ __forceinline__ void wait_mma(uint32_t barrier) {
    const unsigned long long start = clock64();
    while (true) {
        uint32_t completed;
        asm volatile("{\n .reg .pred done;\n"
                     " mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 done, [%1], 0;\n"
                     " selp.u32 %0, 1, 0, done;\n }"
                     : "=r"(completed) : "r"(barrier) : "memory");
        if (completed) break;
        if (clock64() - start > 5000000000ull) {
            if (threadIdx.x == 0) printf("MMA barrier timed out in CTA %u\n", blockIdx.x);
            asm volatile("trap;");
        }
    }
    tmem_after_sync();  // 必须等待 MMA 真正完成，再允许 tcgen05.ld 读取结果。
}

__host__ __device__ uint32_t independent_work(uint32_t value, int rounds) {
    // 独立于矩阵乘输出的整数工作，结果也回传校验，防止编译器消除。
#ifdef __CUDA_ARCH__
#pragma unroll 1
#endif
    for (int i = 0; i < rounds; ++i) value = value * 1664525u + 1013904223u;
    return value;
}

template <bool Overlap>
__global__ void async_mma(const __half* a, const __half* b, float* output,
                          uint32_t* checksums, int work, uint32_t seed) {
    __shared__ __align__(128) __half shared_a[M * K];
    __shared__ __align__(128) __half shared_b[N * K];
    __shared__ __align__(8) uint64_t completion;
    __shared__ uint32_t base;
    const int thread = threadIdx.x;
    const int warp = thread / 32;
    const size_t block = blockIdx.x;
    for (int i = thread; i < M * K; i += M)
        shared_a[packed_index(i / K, i % K, M)] = a[block * M * K + i];
    for (int i = thread; i < N * K; i += M)
        shared_b[packed_index(i / K, i % K, N)] = b[block * N * K + i];
    const uint32_t barrier = smem_address(&completion);
    if (thread == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(barrier) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if (warp == 0) tmem_alloc(&base, N);  // 一个 128x64 FP32 accumulator，32 KiB。
    __syncthreads();
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    tmem_after_sync();

    if (thread == 0) {
        // mma 和 commit 是单线程发起；其他 warp 可以执行独立工作。
        for (int k = 0; k < K; k += InstructionK)
            issue_mma(base, matrix_descriptor(shared_a + (k / 16) * M * 16),
                      matrix_descriptor(shared_b + (k / 16) * N * 16), k != 0);
        asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                     :: "r"(barrier) : "memory");
    }

    if constexpr (!Overlap) wait_mma(barrier);
    // 两种模式工作量完全相同，只改变 wait 与独立工作的先后顺序。
    const uint32_t checksum = independent_work(seed + static_cast<uint32_t>(block * M + thread), work);
    checksums[block * M + thread] = checksum;
    if constexpr (Overlap) wait_mma(barrier);

    const uint32_t warp_base = base + ((warp * 32) << 16);
    for (int column = 0; column < N; ++column)
        output[(block * M + thread) * N + column] = tmem_load(warp_base + column);
    tmem_before_sync();
    __syncthreads();
    if (warp == 0) tmem_free(base, N);
    if (thread == 0)
        asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(barrier) : "memory");
}

int main(int argc, char** argv) try {
    const Options options = parse_options(argc, argv);
    check_thor();
    const size_t a_count = static_cast<size_t>(options.blocks) * M * K;
    const size_t b_count = static_cast<size_t>(options.blocks) * N * K;
    const size_t c_count = static_cast<size_t>(options.blocks) * M * N;
    std::vector<__half> a(a_count), b(b_count);
    std::vector<float> reference(c_count), output(c_count);
    // 确定性的有正有负输入，所有值均可由 FP16 精确表示；CPU 用 double 累加作参考。
    for (size_t i = 0; i < a_count; ++i)
        a[i] = __float2half(static_cast<float>(static_cast<int>((i * 17 + options.seed * 3) % 37) - 18) / 16);
    for (size_t i = 0; i < b_count; ++i)
        b[i] = __float2half(static_cast<float>(static_cast<int>((i * 13 + options.seed * 7) % 43) - 21) / 16);
    for (int block = 0; block < options.blocks; ++block)
        for (int row = 0; row < M; ++row)
            for (int column = 0; column < N; ++column) {
                double sum = 0;
                for (int k = 0; k < K; ++k)
                    sum += static_cast<double>(__half2float(a[(block * M + row) * K + k])) *
                           __half2float(b[(block * N + column) * K + k]);
                reference[(block * M + row) * N + column] = static_cast<float>(sum);
            }
    DeviceBuffer<__half> device_a(a_count), device_b(b_count);
    DeviceBuffer<float> device_c(c_count);
    DeviceBuffer<uint32_t> device_checksums(static_cast<size_t>(options.blocks) * M);
    CUDA_CHECK(cudaMemcpy(device_a.data, a.data(), a_count * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(device_b.data, b.data(), b_count * sizeof(__half), cudaMemcpyHostToDevice));
    auto immediate = [&] {
        async_mma<false><<<options.blocks, M>>>(device_a.data, device_b.data, device_c.data,
                                               device_checksums.data, options.work, options.seed);
        CUDA_CHECK(cudaGetLastError());
    };
    auto overlap = [&] {
        async_mma<true><<<options.blocks, M>>>(device_a.data, device_b.data, device_c.data,
                                              device_checksums.data, options.work, options.seed);
        CUDA_CHECK(cudaGetLastError());
    };
    auto validate = [&](const char* mode) {
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(output.data(), device_c.data, c_count * sizeof(float), cudaMemcpyDeviceToHost));
        float error = max_error(output, reference);
        if (error > 1e-5f) throw std::runtime_error(std::string(mode) + " MMA error=" + std::to_string(error));
        std::vector<uint32_t> checksums(static_cast<size_t>(options.blocks) * M);
        CUDA_CHECK(cudaMemcpy(checksums.data(), device_checksums.data, checksums.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < checksums.size(); ++i)
            if (checksums[i] != independent_work(static_cast<uint32_t>(options.seed + i), options.work))
                throw std::runtime_error(std::string(mode) + " independent-work checksum mismatch");
        std::cout << "PASS " << mode << ": checked " << c_count << " matrix values + " << checksums.size()
                  << " checksums, max_abs_error=" << error << '\n';
    };
    std::cout << "C=A*B^T: A[128,64], B[64,64], C[128,64]; FP16 inputs / FP32 accumulation\n"
              << options.blocks << " CTAs, seed=" << options.seed << ", independent work=" << options.work << '\n';
    immediate(); validate("wait_immediate");
    overlap(); validate("work_before_wait");
    const float serial_us = benchmark_us(immediate, options.iterations);
    const float overlap_us = benchmark_us(overlap, options.iterations);
    std::cout << "Kernel average: wait_immediate=" << serial_us << " us, work_before_wait=" << overlap_us << " us\n"
                 "Teaching example: timings include staging, barriers, TMEM alloc/load/free and launches;\n"
                 "these small tiles do not guarantee a speedup from overlap.\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
}
