cmake_minimum_required(VERSION 3.18)

# 在 project() 之前设置 CUDA 编译器路径（如果未找到）
if(NOT DEFINED CMAKE_CUDA_COMPILER)
    # 尝试常见的 CUDA 安装路径
    find_program(CUDA_NVCC_EXECUTABLE
        NAMES nvcc
        PATHS
            /usr/local/cuda/bin
            ENV CUDA_PATH
            ENV CUDA_HOME
        PATH_SUFFIXES bin
        NO_DEFAULT_PATH
    )
    if(CUDA_NVCC_EXECUTABLE)
        get_filename_component(CUDA_BIN_DIR ${CUDA_NVCC_EXECUTABLE} DIRECTORY)
        set(CMAKE_CUDA_COMPILER ${CUDA_NVCC_EXECUTABLE} CACHE FILEPATH "CUDA compiler")
        message(STATUS "Found CUDA compiler: ${CMAKE_CUDA_COMPILER}")
    endif()
endif()

# 项目名称和语言
project(CudaTrain LANGUAGES CXX CUDA)

# 生成 compile_commands.json 供 clangd 使用
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# 设置C++标准
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 设置CUDA标准
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# 查找CUDA Toolkit
find_package(CUDAToolkit REQUIRED)

# compile.sh 每次配置都重新查询，避免复用其他 GPU 的旧缓存。
option(CUDATRAIN_AUTO_ARCH "Detect the first visible CUDA GPU" OFF)
if(CUDATRAIN_AUTO_ARCH AND NOT CMAKE_CROSSCOMPILING)
    try_run(gpu_result gpu_compiled "${CMAKE_BINARY_DIR}/gpu_probe"
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/detect_cuda_arch.cpp"
        LINK_LIBRARIES CUDA::cudart RUN_OUTPUT_VARIABLE gpu_arch)
    if(gpu_compiled AND gpu_result STREQUAL "0" AND gpu_arch MATCHES "^[0-9]+$")
        execute_process(COMMAND "${CMAKE_CUDA_COMPILER}" --list-gpu-code
            OUTPUT_VARIABLE gpu_codes RESULT_VARIABLE list_result)
        if(list_result EQUAL 0 AND NOT gpu_codes MATCHES "sm_${gpu_arch}([^0-9]|$)")
            message(WARNING "nvcc 不支持 sm_${gpu_arch}，沿用编译器默认架构。可用 CUDAARCHS 指定目标。")
        else()
            message(STATUS "CUDA device 0: sm_${gpu_arch}")
            set(CMAKE_CUDA_ARCHITECTURES "${gpu_arch}" CACHE STRING "Detected CUDA architecture" FORCE)
        endif()
    else()
        message(WARNING "未检测到可用 CUDA GPU，沿用编译器默认架构。可用 CUDAARCHS 指定目标。")
    endif()
endif()

# 设置编译选项
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -lineinfo")

# Debug模式下的编译选项
set(CMAKE_CUDA_FLAGS_DEBUG "${CMAKE_CUDA_FLAGS_DEBUG} -G -g")

# Release模式下的编译选项
set(CMAKE_CUDA_FLAGS_RELEASE "${CMAKE_CUDA_FLAGS_RELEASE} -O3")

# 输出目录设置
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)

# 打印CUDA信息
message(STATUS "CUDA Version: ${CUDAToolkit_VERSION}")
message(STATUS "CUDA Architectures: ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "CUDA Include Dirs: ${CUDAToolkit_INCLUDE_DIRS}")

# 添加顶层目录到 include 路径，以便找到 utils 头文件
include_directories(${CMAKE_SOURCE_DIR})

option(CUDATRAIN_EXPORT_ASM "Export SASS and PTX from the built CUDA programs" OFF)

# 添加子目录
add_subdirectory(utils)
add_subdirectory(Matmul)
add_subdirectory(Histogram)
add_subdirectory(Reduce)
add_subdirectory(Softmax)
add_subdirectory(ElementWise)
add_subdirectory(CUB)
add_subdirectory(TensorCore)
# add_subdirectory(Resize)

if(CUDATRAIN_EXPORT_ASM)
    include(cmake/ExportAsm.cmake)
endif()
