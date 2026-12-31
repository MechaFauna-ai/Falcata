# Refuse CUDA 13.0 and warn on untested 13.1-13.2.
#
# Verified on RTX 5090 (sm_120, driver 580.178.04): ptxas 13.0.88 (CUDA 13.0.1)
# drops ULEA.HI.X when computing scratch_n = row + num_total_bin in
# CUDAConstructHistogramDenseCountBatchedKernel<unsigned char, false, 2>,
# leaving the upper 32 bits zero and crashing REDG.E.ADD.STRONG.GPU with
# illegal memory access. ptxas 13.3.73 emits both ULEA and ULEA.HI.X and passes
# all tested cases. NVIDIA's 13.1-13.3 release notes do not identify which
# release fixed this codegen fault.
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
            "${label} ${version} is not tested with Falcata; CUDA 13.0 has a compiler fault "
            "that crashes training on sm_120, so CUDA 13.3 or newer is recommended."
        )
    endif()
endfunction()
