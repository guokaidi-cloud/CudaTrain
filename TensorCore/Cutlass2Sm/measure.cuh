#pragma once

// 调优时对同一组输入分别测试重复使用一份权重和 18 份不同地址的权重。
// 这里的 18 个 GEMM 相互独立，不包含 Attention、激活函数等模型逻辑。
void tune_projection(const char* name, int n, int k, const H* packed, const H* x,
                     const std::vector<H>& expected, Op& op, void* workspace, int repeats,
                     int batches) {
  constexpr int layers = 18;
  const size_t stride = size_t(n) * k;
  const size_t count = expected.size();
  cutlass::DeviceAllocation<H> weights(layers * stride), results(layers * count);
  for (int i = 0; i < layers; ++i) {
    check(cudaMemcpy(weights.get() + i * stride, packed, stride * sizeof(H),
                     cudaMemcpyDeviceToDevice));
  }

  cudaStream_t stream;
  cudaEvent_t start, stop;
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  check(cudaEventCreate(&start));
  check(cudaEventCreate(&stop));
  check(cudaDeviceSynchronize());

  auto measure = [&](const char* mode, int per_launch, auto launch) {
    for (int i = 0; i < 20; ++i) launch();
    const int loops = (repeats + per_launch - 1) / per_launch;
    for (int b = 0; b < batches; ++b) {
      check(cudaEventRecord(start, stream));
      for (int i = 0; i < loops; ++i) launch();
      check(cudaEventRecord(stop, stream));
      check(cudaEventSynchronize(stop));
      float ms = 0;
      check(cudaEventElapsedTime(&ms, start, stop));
      std::printf("%dx%dx%d,%dx%dx1,%s,%s,%d,%d,%.6f\n",
                  EXPERT_TILE_M, EXPERT_TILE_N, EXPERT_TILE_K, kClusterM, kClusterN,
                  name, mode, b + 1, per_launch * loops, ms * 1000 / (per_launch * loops));
    }
  };
  // 与原 sweep 的测试口径保持一致。
  measure("single", 1, [&] { check(op.run(stream)); });

  // 预先初始化各层和指针参数，捕获过程中只发射 kernel。
  Op ops[layers];
  for (int i = 0; i < layers; ++i) {
    auto args = make_args(weights.get() + i * stride, x, results.get() + i * count, n, k);
    check(ops[i].initialize(args, workspace, stream));
  }
  check(cudaStreamSynchronize(stream));
  cudaGraph_t graph;
  cudaGraphExec_t exec;
  check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  for (auto& layer : ops) check(layer.run(stream));
  check(cudaStreamEndCapture(stream, &graph));
  check(cudaGraphInstantiate(&exec, graph, 0));
  check(cudaGraphLaunch(exec, stream));
  check(cudaStreamSynchronize(stream));
  std::vector<H> got(count);
  for (int i = 0; i < layers; ++i) {
    check(cudaMemcpy(got.data(), results.get() + i * count, count * sizeof(H),
                     cudaMemcpyDeviceToHost));
    for (size_t j = 0; j < count; ++j) {
      if (float(got[j]) != float(expected[j]))
        throw std::runtime_error("CUDA Graph/cuBLAS mismatch");
    }
  }
  measure("graph18", layers, [&] { check(cudaGraphLaunch(exec, stream)); });
  check(cudaGraphExecDestroy(exec));
  check(cudaGraphDestroy(graph));
  check(cudaStreamDestroy(stream));
  check(cudaEventDestroy(start));
  check(cudaEventDestroy(stop));
}
