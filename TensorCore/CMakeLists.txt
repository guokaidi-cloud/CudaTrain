# WMMA 跟随普通 CUDA 目标；直接使用 CMake 时仍可单独覆盖。
if(TENSORCORE_CUDA_ARCH)
    set(wmma_arch "${TENSORCORE_CUDA_ARCH}")
else()
    set(wmma_arch "${CMAKE_CUDA_ARCHITECTURES}")
endif()
if(wmma_arch MATCHES "^[0-9]+$" AND wmma_arch LESS 70)
    message(STATUS "跳过 tensorcore_demo（WMMA 需要 sm_70 或更高架构）")
else()
    add_executable(tensorcore_demo demo.cu)
    target_link_libraries(tensorcore_demo PRIVATE CUDA::cudart)
    target_compile_options(tensorcore_demo PRIVATE --expt-relaxed-constexpr)
    set_target_properties(tensorcore_demo PROPERTIES CUDA_ARCHITECTURES "${wmma_arch}")
endif()

# 这三个示例只针对 Thor，内联 PTX 不能同时生成通用 sm_110 代码。
if(NOT CMAKE_CUDA_ARCHITECTURES MATCHES "(^|;)110(-real)?(;|$)" OR
   NOT CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA" OR CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 13)
    message(STATUS "跳过 Thor 专用示例（需要 sm_110 和 nvcc 13+）")
    return()
endif()

function(add_thor_demo target source)
    add_executable(${target} "${source}")
    target_link_libraries(${target} PRIVATE CUDA::cudart)
    set_target_properties(${target} PROPERTIES CUDA_ARCHITECTURES OFF)
    if(CUDATRAIN_EXPORT_ASM)
        # 在同一次编译中保留 PTX，且只为 sm_110a 生成机器码。
        target_compile_options(${target} PRIVATE "-gencode=arch=compute_110a,code=[compute_110a,sm_110a]")
    else()
        target_compile_options(${target} PRIVATE -gencode=arch=compute_110a,code=sm_110a)
    endif()
endfunction()

message(STATUS "Thor sm_110a: tmem_roundtrip, tcgen05_async_mma")
add_thor_demo(tmem_roundtrip Tcgen05/tmem_roundtrip.cu)
add_thor_demo(tcgen05_async_mma Tcgen05/tcgen05_async_mma.cu)

# 自动探测的路径不写入缓存，以便下次配置时重新检测。
set(CUTLASS_ROOT "" CACHE PATH "CUTLASS source directory for the optional Thor 2-SM GEMM")
if(CUTLASS_ROOT)
    set(candidates "${CUTLASS_ROOT}")
else()
    set(candidates
        "${PROJECT_SOURCE_DIR}/third_party/cutlass"
        "${PROJECT_SOURCE_DIR}/../cutlass"
        "${PROJECT_SOURCE_DIR}/../FlashRT/third_party/cutlass"
        "/usr/local/cutlass" "/opt/cutlass")
endif()
foreach(root IN LISTS candidates)
    if(EXISTS "${root}/include/cutlass/cutlass.h" AND
       EXISTS "${root}/include/cutlass/gemm/collective/builders/sm100_umma_builder.inl" AND
       EXISTS "${root}/tools/util/include/cutlass/util/packed_stride.hpp")
        get_filename_component(cutlass_dir "${root}" REALPATH)
        break()
    endif()
endforeach()
if(NOT cutlass_dir)
    if(CUTLASS_ROOT)
        message(FATAL_ERROR "CUTLASS_ROOT 缺少 SM100 或 tools/util 头文件: ${CUTLASS_ROOT}")
    endif()
    message(STATUS "未找到兼容的 CUTLASS，跳过 cutlass_2sm_gemm。可设置 CUTLASS_ROOT。")
    return()
endif()

message(STATUS "Thor sm_110a: cutlass_2sm_gemm (CUTLASS: ${cutlass_dir})")
# 每种形状独立实例化，避免动态 cluster 在运行时回退到其他形状。
add_custom_target(cutlass_clusters)
function(add_cluster_variant m n)
    set(target "cutlass_2sm_gemm_${m}x${n}x1")
    if(m EQUAL 2 AND n EQUAL 1)
        set(target cutlass_2sm_gemm)
    endif()
    add_thor_demo(${target} Cutlass2Sm/main.cu)
    if(NOT target STREQUAL "cutlass_2sm_gemm")
        set_target_properties(${target} PROPERTIES EXCLUDE_FROM_ALL TRUE)
    endif()
    target_compile_definitions(${target} PRIVATE EXPERT_CLUSTER_M=${m} EXPERT_CLUSTER_N=${n})
    target_include_directories(${target} PRIVATE
        "${cutlass_dir}/include" "${cutlass_dir}/tools/util/include")
    target_link_libraries(${target} PRIVATE CUDA::cublas)
    target_compile_options(${target} PRIVATE --expt-relaxed-constexpr)
    add_dependencies(cutlass_clusters ${target})
endfunction()

foreach(m IN ITEMS 2 4 8)
    foreach(n IN ITEMS 1 2 4)
        math(EXPR ctas "${m} * ${n}")
        if(ctas LESS_EQUAL 8)
            add_cluster_variant(${m} ${n})
        endif()
    endforeach()
endforeach()
