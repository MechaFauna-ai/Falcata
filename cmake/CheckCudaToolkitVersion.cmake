# Refuse CUDA 13.0 and warn on 13.1-13.2 (not tested for this crash).
#
# Verified on RTX 5090 (sm_120, driver 580.178.04): ptxas 13.0.88 (CUDA 13.0.1)
# drops ULEA.HI.X when computing scratch_n = row + num_total_bin in
# CUDAConstructHistogramDenseCountBatchedKernel<unsigned char, false, 2>,
# leaving the upper 32 bits zero and crashing REDG.E.ADD.STRONG.GPU with
# illegal memory access. ptxas 13.3.73 emits both ULEA and ULEA.HI.X and passes
# all tested cases. NVIDIA's 13.1-13.3 release notes do not identify which
# release fixed this codegen fault.
function(falcata_parse_nvcc_version nvcc_output out_var)
    set(_ver "")
    if(nvcc_output MATCHES "V([0-9]+\\.[0-9]+\\.[0-9]+)")
        set(_ver "${CMAKE_MATCH_1}")
    elseif(nvcc_output MATCHES "release ([0-9]+\\.[0-9]+)")
        set(_ver "${CMAKE_MATCH_1}")
    endif()
    set(${out_var} "${_ver}" PARENT_SCOPE)
endfunction()

function(falcata_check_cuda_toolkit_version label version)
    if(version VERSION_GREATER_EQUAL "13.0" AND version VERSION_LESS "13.1")
        message(
            FATAL_ERROR
            "Use CUDA 13.3 or newer (or CUDA 12.x for Pascal/Volta). "
            "${label} ${version} has a compiler fault that crashes training on sm_120."
        )
    elseif(version VERSION_GREATER_EQUAL "13.1" AND version VERSION_LESS "13.3")
        message(
            WARNING
            "${label} ${version} is not tested for this crash; CUDA 13.0 has a compiler fault "
            "that crashes training on sm_120, so CUDA 13.3 or newer is recommended."
        )
    endif()
endfunction()

function(falcata_validate_cuda_versions toolkit_version compiler_id compiler_version live_nvcc_version)
    set(_checked "")
    if(compiler_id STREQUAL "NVIDIA" AND NOT "${live_nvcc_version}" STREQUAL "")
        falcata_check_cuda_toolkit_version("CUDA compiler" "${live_nvcc_version}")
        list(APPEND _checked "${live_nvcc_version}")
        if(
            NOT "${compiler_version}" STREQUAL ""
            AND NOT "${live_nvcc_version}" VERSION_EQUAL "${compiler_version}"
        )
            message(
                FATAL_ERROR
                "Reconfigure with 'cmake --fresh'. The CUDA compiler at the selected path is now "
                "${live_nvcc_version}, which disagrees with cached version ${compiler_version}."
            )
        endif()
    endif()
    if(NOT "${toolkit_version}" STREQUAL "" AND NOT toolkit_version IN_LIST _checked)
        falcata_check_cuda_toolkit_version("CUDA Toolkit" "${toolkit_version}")
        list(APPEND _checked "${toolkit_version}")
    endif()
    if(
        compiler_id STREQUAL "NVIDIA"
        AND NOT "${compiler_version}" STREQUAL ""
        AND NOT compiler_version IN_LIST _checked
    )
        falcata_check_cuda_toolkit_version("CUDA compiler" "${compiler_version}")
    endif()
endfunction()
