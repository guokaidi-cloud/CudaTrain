#include "common.cuh"

constexpr int Rows = 128;
constexpr int Columns = 32;  // TMEM 最小分配 32 列；每个 CTA 占用 128*32*4 = 16 KiB。

__global__ void tmem_roundtrip(const float* input, float* output) {
    __shared__ uint32_t base;
    const int row = threadIdx.x;
    const int warp = row / 32;
    if (warp == 0) tmem_alloc(&base, Columns);
    __syncthreads();

    // TMEM 地址 [31:16] 是行，[15:0] 是列；不能当普通 float* 解引用。
    const uint32_t warp_base = base + ((warp * 32) << 16);
    const size_t offset = (static_cast<size_t>(blockIdx.x) * Rows + row) * Columns;
    for (int column = 0; column < Columns; ++column)
        tmem_store(warp_base + column, input[offset + column]);
    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
    tmem_before_sync();
    __syncthreads();
    tmem_after_sync();

    // 读到寄存器后执行普通 CUDA 运算，再写最终结果到全局内存。
    for (int column = 0; column < Columns; ++column)
        output[offset + column] = 2.0f * tmem_load(warp_base + column) + 1.0f;

    tmem_before_sync();
    __syncthreads();  // 四个 warp 都读完，才能释放整个 CTA 的 TMEM。
    if (warp == 0) tmem_free(base, Columns);
}

int main(int argc, char** argv) try {
    const Options options = parse_options(argc, argv);
    check_thor();
    const size_t count = static_cast<size_t>(options.blocks) * Rows * Columns;
    std::vector<float> input(count), reference(count), output(count);
    for (size_t i = 0; i < count; ++i) {
        input[i] = static_cast<float>(static_cast<int>((i * 37 + options.seed) % 1024) - 512) / 16;
        reference[i] = 2 * input[i] + 1;
    }
    DeviceBuffer<float> device_input(count), device_output(count);
    CUDA_CHECK(cudaMemcpy(device_input.data, input.data(), count * sizeof(float), cudaMemcpyHostToDevice));
    auto launch = [&] {
        tmem_roundtrip<<<options.blocks, Rows>>>(device_input.data, device_output.data);
        CUDA_CHECK(cudaGetLastError());
    };
    launch();
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(output.data(), device_output.data, count * sizeof(float), cudaMemcpyDeviceToHost));
    const float error = max_error(output, reference);
    if (error != 0) throw std::runtime_error("TMEM mismatch, max_abs_error=" + std::to_string(error));
    const float elapsed = benchmark_us(launch, options.iterations);
    std::cout << "TMEM: " << options.blocks << " CTAs, each 128x32 FP32 (16 KiB), seed=" << options.seed
              << "\nPASS: output = 2*input+1, checked " << count << " values, max_abs_error=" << error
              << "\nKernel average: " << elapsed << " us (includes TMEM alloc/load/store/free)\n";
    std::cout << "First 8 results:";
    for (int i = 0; i < 8; ++i) std::cout << ' ' << output[i];
    std::cout << '\n';
    return 0;
} catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
}
