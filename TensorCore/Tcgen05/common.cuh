#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

// 本示例直接使用 PTX，避免旧版 cuda::ptx 包装器的 SM101/SM110 宏差异。
// 指令和同步规则：CUDA 13.0 PTX ISA 9.0，章节 9.7.16。
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 1100
#error "Build with -gencode arch=compute_110a,code=sm_110a (CUDA 13.0 or newer)."
#endif

inline void cuda_check(cudaError_t error, const char* call, int line) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string(call) + " at line " +
                                 std::to_string(line) + ": " + cudaGetErrorString(error));
    }
}
#define CUDA_CHECK(call) cuda_check((call), #call, __LINE__)

template <class T> struct DeviceBuffer {
    T* data = nullptr;
    explicit DeviceBuffer(size_t count) { CUDA_CHECK(cudaMalloc(&data, count * sizeof(T))); }
    ~DeviceBuffer() { if (data) cudaFree(data); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

struct Options {
    int blocks = 32;
    int iterations = 100;
    int seed = 7;
    int work = 128;
};

inline Options parse_options(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        std::string key = argv[i];
        if (key == "--help") {
            std::cout << "Options: --blocks 1..256 --iterations 1..10000 --seed 0..1000000\n"
                         "MMA demo only: --work 0..4096 (independent integer operations per thread)\n";
            std::exit(0);
        }
        if (++i >= argc) throw std::runtime_error("Missing value for " + key);
        std::string value = argv[i];
        size_t end = 0;
        int number = std::stoi(value, &end);
        if (end != value.size()) throw std::runtime_error("Invalid integer: " + value);
        if (key == "--blocks" && number >= 1 && number <= 256) options.blocks = number;
        else if (key == "--iterations" && number >= 1 && number <= 10000) options.iterations = number;
        else if (key == "--seed" && number >= 0 && number <= 1000000) options.seed = number;
        else if (key == "--work" && number >= 0 && number <= 4096) options.work = number;
        else throw std::runtime_error("Unknown option or out-of-range value: " + key + " " + value);
    }
    return options;
}

inline void check_thor() {
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp properties{};
    CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
    std::cout << "GPU: " << properties.name << ", compute capability " << properties.major
              << '.' << properties.minor << ", SM count " << properties.multiProcessorCount << '\n';
    if (properties.major != 11 || properties.minor != 0)
        throw std::runtime_error("This binary targets Thor sm_110a; use a Thor GPU.");
}

template <class Launch> float benchmark_us(Launch launch, int iterations) {
    cudaEvent_t begin, end;
    CUDA_CHECK(cudaEventCreate(&begin));
    CUDA_CHECK(cudaEventCreate(&end));
    for (int i = 0; i < 5; ++i) launch();
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(begin));
    for (int i = 0; i < iterations; ++i) launch();
    CUDA_CHECK(cudaEventRecord(end));
    CUDA_CHECK(cudaEventSynchronize(end));
    CUDA_CHECK(cudaGetLastError());
    float milliseconds = 0;
    CUDA_CHECK(cudaEventElapsedTime(&milliseconds, begin, end));
    CUDA_CHECK(cudaEventDestroy(begin));
    CUDA_CHECK(cudaEventDestroy(end));
    return milliseconds * 1000.0f / iterations;
}

inline float max_error(const std::vector<float>& actual, const std::vector<float>& reference) {
    float result = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
        if (!std::isfinite(actual[i])) return std::numeric_limits<float>::infinity();
        result = std::max(result, std::abs(actual[i] - reference[i]));
    }
    return result;
}

__device__ __forceinline__ uint32_t smem_address(const void* pointer) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(pointer));
}

// 必须由整个 warp 一起执行 alloc/dealloc/relinquish，不能只让 thread 0 执行。
__device__ __forceinline__ void tmem_alloc(uint32_t* shared_base, uint32_t columns) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :: "r"(smem_address(shared_base)), "r"(columns) : "memory");
}
__device__ __forceinline__ void tmem_free(uint32_t base, uint32_t columns) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                 :: "r"(base), "r"(columns) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
}

// 32x32b.x1：一个 warp 的 32 个线程各读/写一个 FP32，地址在 warp 内必须相同。
// 行地址由 warp 决定；lane 自动选中该 warp 所负责的 32 行之一。
__device__ __forceinline__ void tmem_store(uint32_t address, float value) {
    asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0], {%1};"
                 :: "r"(address), "f"(value) : "memory");
}
__device__ __forceinline__ float tmem_load(uint32_t address) {
    float value;
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];"
                 : "=f"(value) : "r"(address) : "memory");
    // .sync 表示 warp 集体发起；仍需 wait::ld，才能消费异步读取的寄存器。
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    return value;
}
__device__ __forceinline__ void tmem_before_sync() {
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}
__device__ __forceinline__ void tmem_after_sync() {
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}
