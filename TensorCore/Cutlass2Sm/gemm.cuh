#pragma once

#include <stdexcept>
#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/util/packed_stride.hpp>

namespace expert_fp16 {
using H = cutlass::half_t;
using C = cutlass::layout::ColumnMajor;
using SM = cutlass::arch::Sm100;
using TC = cutlass::arch::OpClassTensorOp;

constexpr int kTokens = 50;
constexpr int kAlignment = 8;  // 8 个 FP16，即 16 字节

// CUTLASS 第 1 维是输出通道，第 2 维是 token，第 3 维是 K 步长。
#ifndef EXPERT_TILE_M
#define EXPERT_TILE_M 256
#define EXPERT_TILE_N 64
#define EXPERT_TILE_K 64
#endif
using Tile = cute::Shape<cute::Int<EXPERT_TILE_M>, cute::Int<EXPERT_TILE_N>,
                         cute::Int<EXPERT_TILE_K>>;
// 2-SM 固定每对 CTA 协作。扩大 cluster 只增加同组的 CTA 对数。
#ifndef EXPERT_CLUSTER_M
#define EXPERT_CLUSTER_M 2
#endif
#ifndef EXPERT_CLUSTER_N
#define EXPERT_CLUSTER_N 1
#endif
constexpr int kClusterM = EXPERT_CLUSTER_M;
constexpr int kClusterN = EXPERT_CLUSTER_N;
static_assert(kClusterM >= 2 && kClusterN >= 1 && kClusterM * kClusterN <= 8);
static_assert((kClusterM & (kClusterM - 1)) == 0 && (kClusterN & (kClusterN - 1)) == 0,
              "This tile uses power-of-two TMA multicast groups");
using Cluster = cute::Shape<cute::Int<kClusterM>, cute::Int<kClusterN>, cute::_1>;

// 无源矩阵 C（void）。用 FP32 做收尾计算，写回 FP16。
using Epi = typename cutlass::epilogue::collective::CollectiveBuilder<
    SM, TC, Tile, Cluster, cutlass::epilogue::collective::EpilogueTileAuto,
    float, float, void, C, kAlignment, H, C, kAlignment,
    cutlass::epilogue::TmaWarpSpecialized2Sm>::CollectiveOp;

// 先为 epilogue 预留共享内存，再让 CUTLASS 决定主循环流水线级数。
using Main = typename cutlass::gemm::collective::CollectiveBuilder<
    SM, TC, H, C, kAlignment, H, C, kAlignment, float, Tile, Cluster,
    cutlass::gemm::collective::StageCountAutoCarveout<sizeof(Epi::SharedStorage)>,
    cutlass::gemm::KernelTmaWarpSpecialized2SmSm100>::CollectiveOp;

using Op = cutlass::gemm::device::GemmUniversalAdapter<
    cutlass::gemm::kernel::GemmUniversal<cute::Shape<int, int, int, int>, Main, Epi>>;

// 行主序接口：W_packed[K,N]、X[50,K]、Y[50,N]。
// 将同一块内存按列主序解释，计算 Y^T = W * X^T，无需在线转置。
inline Op::Arguments make_args(const H* w_packed, const H* x, H* y, int n, int k) {
  if (!((n == 2560 && k == 1024) || (n == 8192 && k == 1024) ||
        (n == 1024 && k == 4096))) {
    throw std::invalid_argument("Unsupported FP16 Expert projection shape");
  }
  auto a = cutlass::make_cute_packed_stride(Op::GemmKernel::StrideA{}, {n, k, 1});
  auto b = cutlass::make_cute_packed_stride(Op::GemmKernel::StrideB{}, {kTokens, k, 1});
  auto d = cutlass::make_cute_packed_stride(Op::GemmKernel::StrideD{}, {n, kTokens, 1});
  return {cutlass::gemm::GemmUniversalMode::kGemm,
          {n, kTokens, k, 1},
          {w_packed, a, x, b},
          {{1.f, 0.f}, nullptr, d, y, d}};
}
}  // namespace expert_fp16
