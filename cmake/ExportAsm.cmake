# 只处理本次配置中的目标，不扫描 bin/ 里其他架构或历史构建的程序。
find_program(CUOBJDUMP_EXECUTABLE cuobjdump HINTS "${CUDAToolkit_BIN_DIR}" REQUIRED)
add_custom_target(cuda_asm ALL)
if(TARGET cutlass_clusters)
    get_target_property(tune_targets cutlass_tune MANUALLY_ADDED_DEPENDENCIES)
    get_target_property(cluster_targets cutlass_clusters MANUALLY_ADDED_DEPENDENCIES)
endif()

get_property(dirs DIRECTORY PROPERTY SUBDIRECTORIES)
foreach(dir IN LISTS dirs)
    get_property(targets DIRECTORY "${dir}" PROPERTY BUILDSYSTEM_TARGETS)
    foreach(name IN LISTS targets)
        get_target_property(kind "${name}" TYPE)
        if(NOT kind STREQUAL "EXECUTABLE")
            continue()
        endif()

        set(stem "${name}")
        if(name STREQUAL "cutlass_2sm_gemm")
            set(stem "cutlass_2sm_gemm_2x1x1")
        endif()
        # 自定义目标在增量构建时也能重新生成被删除的汇编，无需重新链接。
        add_custom_target(${name}_asm
            COMMAND bash "${CMAKE_CURRENT_LIST_DIR}/export_asm.sh"
                "${CUOBJDUMP_EXECUTABLE}" "$<TARGET_FILE:${name}>" "${CMAKE_BINARY_DIR}/asm" "${stem}"
            DEPENDS ${name}
            VERBATIM)
        get_target_property(optional "${name}" EXCLUDE_FROM_ALL)
        if(NOT optional)
            add_dependencies(cuda_asm ${name}_asm)
        endif()
        if(name IN_LIST tune_targets)
            add_dependencies(cutlass_tune ${name}_asm)
        endif()
        if(name IN_LIST cluster_targets)
            add_dependencies(cutlass_clusters ${name}_asm)
        endif()
    endforeach()
endforeach()
