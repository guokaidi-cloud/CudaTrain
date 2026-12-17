// Ask the CUDA runtime for the device the examples will actually use.
// This also works without nvidia-smi and respects CUDA_VISIBLE_DEVICES.
#include <cuda_runtime_api.h>
#include <cstdio>

int main() {
  cudaDeviceProp gpu{};
  if (cudaGetDeviceProperties(&gpu, 0) != cudaSuccess) return 1;
  std::printf("%d%d", gpu.major, gpu.minor);
  return 0;
}
