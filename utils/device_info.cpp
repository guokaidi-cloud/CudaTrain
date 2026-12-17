#include "device_info.hpp"
#include "cuda_utils.hpp"
#include <cstdio>

namespace {

// 驱动不报告 CUDA Core 数量。按计算能力查 NVIDIA cuda-samples 的 SM→Core 表。
int cudaCoresPerSm(int major, int minor) {
  struct Entry {
    int sm;
    int cores;
  };
  const Entry table[] = {
      {0x30, 192}, {0x32, 192}, {0x35, 192}, {0x37, 192}, {0x50, 128},
      {0x52, 128}, {0x53, 128}, {0x60, 64},  {0x61, 128}, {0x62, 128},
      {0x70, 64},  {0x72, 64},  {0x75, 64},  {0x80, 64},  {0x86, 128},
      {0x87, 128}, {0x89, 128}, {0x90, 128}, {0xa0, 128}, {0xa1, 128},
      {0xa3, 128}, {0xa7, 128}, {0xb0, 128}, {0xc0, 128}, {0xc1, 128},
      {-1, -1},
  };
  const int sm = (major << 4) + minor;
  for (int i = 0; table[i].sm != -1; ++i) {
    if (table[i].sm == sm) {
      return table[i].cores;
    }
  }
  return 0;
}

const char *archName(int major, int minor) {
  struct Entry {
    int sm;
    const char *name;
  };
  const Entry table[] = {
      {0x30, "Kepler"},    {0x32, "Kepler"},    {0x35, "Kepler"},
      {0x37, "Kepler"},    {0x50, "Maxwell"},   {0x52, "Maxwell"},
      {0x53, "Maxwell"},   {0x60, "Pascal"},    {0x61, "Pascal"},
      {0x62, "Pascal"},    {0x70, "Volta"},     {0x72, "Xavier"},
      {0x75, "Turing"},    {0x80, "Ampere"},    {0x86, "Ampere"},
      {0x87, "Ampere"},    {0x89, "Ada"},       {0x90, "Hopper"},
      {0xa0, "Blackwell"}, {0xa1, "Blackwell"}, {0xa3, "Blackwell"},
      {0xa7, "Blackwell"}, {0xb0, "Blackwell"}, {0xc0, "Blackwell"},
      {0xc1, "Blackwell"}, {-1, nullptr},
  };
  const int sm = (major << 4) + minor;
  for (int i = 0; table[i].sm != -1; ++i) {
    if (table[i].sm == sm) {
      return table[i].name;
    }
  }
  return "未知";
}

int deviceAttr(cudaDeviceAttr attr, int deviceId) {
  int value = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&value, attr, deviceId));
  return value;
}

}  // namespace

void printDeviceInfo(int deviceId) {
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, deviceId));

  // CUDA 13 起 cudaDeviceProp 不再包含 clockRate / memoryClockRate，单位仍是 kHz。
#if CUDART_VERSION >= 13000
  const int gpuClockKHz = deviceAttr(cudaDevAttrClockRate, deviceId);
  const int memoryClockKHz = deviceAttr(cudaDevAttrMemoryClockRate, deviceId);
#else
  const int gpuClockKHz = prop.clockRate;
  const int memoryClockKHz = prop.memoryClockRate;
#endif
  const int coresPerSm = cudaCoresPerSm(prop.major, prop.minor);
  const int runtimeVersion = [] {
    int version = 0;
    CUDA_CHECK(cudaRuntimeGetVersion(&version));
    return version;
  }();
  const int driverVersion = [] {
    int version = 0;
    CUDA_CHECK(cudaDriverGetVersion(&version));
    return version;
  }();

  printf("=== GPU 设备信息 ===\n");
  printf("设备名称: %s\n", prop.name);
  printf("  - 架构: %s\n", archName(prop.major, prop.minor));
  printf("  - 计算能力: %d.%d\n", prop.major, prop.minor);
  printf("  - CUDA Runtime / Driver: %d.%d / %d.%d\n", runtimeVersion / 1000,
         (runtimeVersion % 1000) / 10, driverVersion / 1000,
         (driverVersion % 1000) / 10);
  printf("  - SM 数量: %d\n", prop.multiProcessorCount);
  if (coresPerSm > 0) {
    const int cudaCores = coresPerSm * prop.multiProcessorCount;
    printf("  - CUDA Core/SM: %d\n", coresPerSm);
    printf("  - CUDA Core 总数: %d\n", cudaCores);
    if (gpuClockKHz > 0) {
      // 每个 CUDA Core 每周期可完成一次 FMA（2 次浮点运算）。
      const double fp32Tflops =
          static_cast<double>(cudaCores) * 2.0 * gpuClockKHz / 1e9;
      printf("  - FP32 峰值 (FMA, 按上报时钟): %.2f TFLOPS\n", fp32Tflops);
    }
  } else {
    printf("  - CUDA Core: 未知架构 %d.%d，驱动不直接报告\n", prop.major,
           prop.minor);
  }
  printf("  - GPU 时钟 (CUDA 上报): %.2f GHz\n", gpuClockKHz / 1e6);
  const int fp32ToFp64 =
      deviceAttr(cudaDevAttrSingleToDoublePrecisionPerfRatio, deviceId);
  if (fp32ToFp64 > 0) {
    printf("  - FP32/FP64 吞吐比: %d:1\n", fp32ToFp64);
  }
  printf("  - 最大线程数/Block: %d\n", prop.maxThreadsPerBlock);
  printf("  - 最大线程数/SM: %d\n", prop.maxThreadsPerMultiProcessor);
  printf("  - 最大驻留 Block/SM: %d\n", prop.maxBlocksPerMultiProcessor);
  printf("  - Warp 大小: %d\n", prop.warpSize);
  printf("  - 寄存器/Block: %d\n", prop.regsPerBlock);
  printf("  - 寄存器/SM: %d\n", prop.regsPerMultiprocessor);
  printf("  - 最大共享内存/Block: %.2f KB\n", prop.sharedMemPerBlock / 1024.0);
  printf("  - 最大共享内存/Block (opt-in): %.2f KB\n",
         prop.sharedMemPerBlockOptin / 1024.0);
  printf("  - 共享内存/SM: %.2f KB\n",
         prop.sharedMemPerMultiprocessor / 1024.0);
  printf("  - 常量内存: %.2f KB\n", prop.totalConstMem / 1024.0);
  printf("  - 总全局内存: %.2f GB\n",
         prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
  printf("  - 内存时钟频率: %.2f GHz\n", memoryClockKHz / 1e6);
  printf("  - 内存总线宽度: %d bits\n", prop.memoryBusWidth);
  if (memoryClockKHz > 0 && prop.memoryBusWidth > 0) {
    // CUDA 上报的是内存时钟；按 DDR（×2）和位宽估算，单位 GB/s。
    const double bandwidthGBps = 2.0 * memoryClockKHz *
                                 (prop.memoryBusWidth / 8.0) / 1.0e6;
    printf("  - 估算显存带宽 (DDR x 位宽): %.2f GB/s\n", bandwidthGBps);
  }
  printf("  - L2 缓存大小: %.2f MB\n", prop.l2CacheSize / (1024.0 * 1024.0));
  printf("  - 异步拷贝引擎: %d\n", prop.asyncEngineCount);
  printf("  - 集成 GPU: %s\n", prop.integrated ? "是" : "否");
  printf("  - ECC: %s\n", prop.ECCEnabled ? "开启" : "关闭");
  printf("====================\n\n");
}

cudaDeviceProp getDeviceProperties(int deviceId) {
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, deviceId));
  return prop;
}
