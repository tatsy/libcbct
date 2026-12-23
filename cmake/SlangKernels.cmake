set(LIBCBCT_SLANG_KERNEL_OUTPUT_DIR "${PROJECT_BINARY_DIR}/kernels/$<CONFIG>")
set(LIBCBCT_VULKAN_VOLUME_BLOCKS 16)
set(outputs)
foreach(entry weightAndPadKernel applyFilterKernel backProjectionBlocksKernel siddonKernel
              fftPrepareRealKernel fftPrepareComplexKernel fftRealSpectrumKernel fftStageKernel resolveFilteredKernel)
  if (entry MATCHES "^(fft|resolve)")
    set(source "${PROJECT_SOURCE_DIR}/src/Reconstruction/Slang/FftKernels.slang")
  elseif (entry STREQUAL "siddonKernel")
    set(source "${PROJECT_SOURCE_DIR}/src/Reconstruction/Slang/SiddonKernels.slang")
  else()
    set(source "${PROJECT_SOURCE_DIR}/src/Reconstruction/Slang/FeldkampKernels.slang")
  endif()
  set(output "${LIBCBCT_SLANG_KERNEL_OUTPUT_DIR}/${entry}.spv")
  set(reflection "${LIBCBCT_SLANG_KERNEL_OUTPUT_DIR}/${entry}.spirv.json")
  add_custom_command(
    OUTPUT "${output}" "${reflection}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${LIBCBCT_SLANG_KERNEL_OUTPUT_DIR}"
    COMMAND "${SLANGC_EXECUTABLE}" "${source}" -entry ${entry} -target spirv -profile spirv_1_3
            -D LIBCBCT_VOLUME_BLOCKS=${LIBCBCT_VULKAN_VOLUME_BLOCKS} -floating-point-mode precise
            -o "${output}" -reflection-json "${reflection}"
    DEPENDS "${SLANGC_EXECUTABLE}" "${source}"
    COMMENT "Compiling ${entry} to SPIR-V"
    VERBATIM)
  list(APPEND outputs "${output}" "${reflection}")
endforeach()
add_custom_target(cbct_slang_vulkan_kernels DEPENDS ${outputs})
