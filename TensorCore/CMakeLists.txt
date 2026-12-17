add_executable(tensorcore_demo demo.cu)

target_link_libraries(tensorcore_demo PRIVATE CUDA::cudart)

target_compile_options(tensorcore_demo PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)

# WMMA 需要 Volta+（sm_70）。父工程若为 52 等旧架构，设备端不会展开 nvcuda::wmma。
# 配置：cmake -B build -DTENSORCORE_CUDA_ARCH=86
if(NOT DEFINED TENSORCORE_CUDA_ARCH)
    set(TENSORCORE_CUDA_ARCH "75" CACHE STRING "TensorCore demo GPU arch number only, e.g. 70,75,80,86,89 (>=70)")
endif()

set_target_properties(tensorcore_demo PROPERTIES
    CUDA_ARCHITECTURES "${TENSORCORE_CUDA_ARCH}"
)

# 仅显式指定 CUTLASS_ROOT 时启用 Thor 示例，不改变其他目标的编译架构。
set(CUTLASS_ROOT "" CACHE PATH "CUTLASS source directory for the optional Thor 2-SM GEMM")
if(CUTLASS_ROOT)
    if(NOT EXISTS "${CUTLASS_ROOT}/include/cutlass/cutlass.h" OR
       NOT EXISTS "${CUTLASS_ROOT}/tools/util/include/cutlass/util/packed_stride.hpp")
        message(FATAL_ERROR "CUTLASS_ROOT must contain include/ and tools/util/include/")
    endif()
    add_executable(cutlass_2sm_gemm Cutlass2Sm/main.cu)
    target_include_directories(cutlass_2sm_gemm PRIVATE
        "${CUTLASS_ROOT}/include" "${CUTLASS_ROOT}/tools/util/include")
    target_link_libraries(cutlass_2sm_gemm PRIVATE CUDA::cudart CUDA::cublas)
    set_target_properties(cutlass_2sm_gemm PROPERTIES CUDA_ARCHITECTURES OFF)
    target_compile_options(cutlass_2sm_gemm PRIVATE
        --expt-relaxed-constexpr -gencode=arch=compute_110a,code=sm_110a)
endif()
