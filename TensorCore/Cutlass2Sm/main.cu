#include <cstdio>
#include <cstring>
#include <charconv>
#include <random>
#include <stdexcept>
#include <vector>
#include <cublas_v2.h>
#include "gemm.cuh"
#include <cutlass/util/device_memory.h>

namespace {
using namespace expert_fp16;

void check(cudaError_t s) {
  if (s != cudaSuccess) throw std::runtime_error(cudaGetErrorString(s));
}
void check(cublasStatus_t s) {
  if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(cublasGetStatusString(s));
}
void check(cutlass::Status s) {
  if (s != cutlass::Status::kSuccess) throw std::runtime_error(cutlassGetStatusString(s));
}

#include "measure.cuh"

void benchmark(cublasHandle_t handle, const char* name, int n, int k, int repeats, bool csv, int batches) {
  // 取 1/32 的整数倍，使任意顺序的 FP32 部分和都可精确表示。
  std::mt19937 rng(42);
  std::uniform_int_distribution<int> dist(-8, 8);
  std::vector<H> w(n * k), packed(n * k), x(kTokens * k);
  for (auto& value : x) value = H(dist(rng) / 32.f);
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < k; ++j) {
      w[i * k + j] = H(dist(rng) / 32.f);
      packed[j * n + i] = w[i * k + j];
    }
  }

  const int count = kTokens * n;
  cutlass::DeviceAllocation<H> dw(w.size()), dp(packed.size()), dx(x.size()),
      dy(count), ref(count);
  dw.copy_from_host(w.data());
  dp.copy_from_host(packed.data());
  dx.copy_from_host(x.data());

  // 用原始行主序 W[N,K] 做独立校验，连同预打包的下标一起检查。
  const float alpha = 1.f, beta = 0.f;
  check(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, kTokens, k,
                     &alpha, dw.get(), CUDA_R_16F, k, dx.get(), CUDA_R_16F, k,
                     &beta, ref.get(), CUDA_R_16F, n, CUBLAS_COMPUTE_32F,
                     CUBLAS_GEMM_DEFAULT));

  auto args = make_args(dp.get(), dx.get(), dy.get(), n, k);
  Op op;
  check(op.can_implement(args));
  cutlass::DeviceAllocation<uint8_t> workspace(Op::get_workspace_size(args));
  check(op.initialize(args, workspace.get()));
  check(op.run());
  std::vector<H> got(count), expected(count);
  dy.copy_to_host(got.data());
  ref.copy_to_host(expected.data());
  for (int i = 0; i < count; ++i) {
    if (float(got[i]) != float(expected[i])) {
      std::fprintf(stderr, "%s Y[%d,%d]: got %g, expected %g\n",
                   name, i / n, i % n, float(got[i]), float(expected[i]));
      throw std::runtime_error("CUTLASS/cuBLAS mismatch");
    }
  }

  if (batches) {
    tune_projection(name, n, k, dp.get(), dx.get(), expected, op, workspace.get(), repeats, batches);
    return;
  }

  // 复用已初始化的算子和 workspace，仅计时 GEMM。
  cudaEvent_t start, stop;
  check(cudaEventCreate(&start));
  check(cudaEventCreate(&stop));
  for (int i = 0; i < 20; ++i) check(op.run());
  check(cudaEventRecord(start));
  for (int i = 0; i < repeats; ++i) check(op.run());
  check(cudaEventRecord(stop));
  check(cudaEventSynchronize(stop));
  float ms = 0;
  check(cudaEventElapsedTime(&ms, start, stop));
  check(cudaEventDestroy(start));
  check(cudaEventDestroy(stop));
  if (csv) {
    std::printf("%dx%dx1,%s,%d,%d,%d,%d,%.6f\n", kClusterM, kClusterN, name,
                kTokens, n, k, repeats, ms * 1000 / repeats);
    return;
  }
  std::printf("PASS %-7s M=%d N=%d K=%d  checked=%d  mean=%.3f us\n",
              name, kTokens, n, k, count, ms * 1000 / repeats);
}
}  // namespace

int main(int argc, char** argv) try {
  int repeats = 200, batches = 0;
  bool csv = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--csv") == 0) {
      csv = true;
    } else if (std::strcmp(argv[i], "--tune-batches") == 0 && i + 1 < argc) {
      const char* arg = argv[++i];
      const char* end = arg + std::strlen(arg);
      auto result = std::from_chars(arg, end, batches);
      if (result.ec != std::errc{} || result.ptr != end || batches < 1 || batches > 1000)
        throw std::invalid_argument("--tune-batches must be in [1,1000]");
      csv = true;
    } else if (std::strcmp(argv[i], "--iterations") == 0 && i + 1 < argc) {
      const char* arg = argv[++i];
      const char* end = arg + std::strlen(arg);
      auto result = std::from_chars(arg, end, repeats);
      if (result.ec != std::errc{} || result.ptr != end || repeats < 1 || repeats > 100000)
        throw std::invalid_argument("--iterations must be in [1,100000]");
    } else {
      throw std::invalid_argument("Usage: <program> [--csv] [--iterations N] [--tune-batches N]");
    }
  }
  cudaDeviceProp prop{};
  check(cudaGetDeviceProperties(&prop, 0));
  if (!csv) {
    std::printf("%s (SM %d.%d)  cluster=%dx%dx1  tile=%dx%dx%d  iterations=%d\n",
                prop.name, prop.major, prop.minor, expert_fp16::kClusterM,
                expert_fp16::kClusterN, EXPERT_TILE_M, EXPERT_TILE_N, EXPERT_TILE_K, repeats);
  }
  if (prop.major != 11 || prop.minor != 0)
    throw std::runtime_error("This example targets Thor sm_110a");
  cublasHandle_t handle;
  check(cublasCreate(&handle));
  benchmark(handle, "QKV", 2560, 1024, repeats, csv, batches);
  benchmark(handle, "Gate/Up", 8192, 1024, repeats, csv, batches);
  benchmark(handle, "Down", 1024, 4096, repeats, csv, batches);
  check(cublasDestroy(handle));
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "ERROR: %s\n", e.what());
  return 1;
}
