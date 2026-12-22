include(GoogleTest)

# This target must run without the production library, a loader, or generated kernels.
add_executable(cbct_reference_tests test_fdk_reference.cpp)
target_include_directories(cbct_reference_tests PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_definitions(cbct_reference_tests PRIVATE LIBCBCT_STATIC)
target_link_libraries(cbct_reference_tests PRIVATE GTest::gtest_main)
gtest_discover_tests(cbct_reference_tests DISCOVERY_MODE PRE_TEST)

# Exercise header-only diagnostics with assertions enabled even in Release.
add_executable(cbct_logging_tests test_logging.cpp)
target_include_directories(cbct_logging_tests PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_features(cbct_logging_tests PRIVATE cxx_std_20)
target_link_libraries(cbct_logging_tests PRIVATE GTest::gtest_main)
gtest_discover_tests(cbct_logging_tests DISCOVERY_MODE PRE_TEST)

add_executable(cbct_disabled_assert_test test_assert_disabled.cpp)
target_include_directories(cbct_disabled_assert_test PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_features(cbct_disabled_assert_test PRIVATE cxx_std_20)
target_compile_definitions(cbct_disabled_assert_test PRIVATE LIBCBCT_DISABLE_ASSERT)
add_test(NAME Logging.DisabledAssertions COMMAND cbct_disabled_assert_test)

add_executable(cbct_tests
  test_filter.cpp
  test_geometry.cpp
  test_namespace.cpp
  test_volume.cpp
  test_normalization.cpp
  test_progress.cpp
  test_projection_sequence.cpp
  test_fdk.cpp
  test_fdk_contracts.cpp
  test_cpu_operators.cpp
  test_vec.cpp
  test_checked_size.cpp
  test_parse_number.cpp
  test_settings_numbers.cpp
  test_errors.cpp)

target_include_directories(cbct_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${OpenCV_INCLUDE_DIRS})
target_link_libraries(cbct_tests PRIVATE ${LIBCBCT} GTest::gtest_main opencv_core opencv_imgcodecs)

# Opt-in measurement tool; timing is intentionally not a pass/fail unit test.
add_executable(cbct_fdk_cpu_benchmark EXCLUDE_FROM_ALL benchmark_fdk_cpu.cpp)
target_link_libraries(cbct_fdk_cpu_benchmark PRIVATE ${LIBCBCT})

# Compile API contracts on demand so an ill-formed API does not block runtime tests.
# These are positive tests: both compilation and execution must succeed.
foreach(contract IN ITEMS vec_constexpr_constructors vec_constexpr_arithmetic
    vec_scalar_left vec_mixed_compound vec_geometry volume_foreach)
  set(contract_target cbct_contract_${contract})
  add_executable(${contract_target} EXCLUDE_FROM_ALL contracts/${contract}.cpp)
  target_link_libraries(${contract_target} PRIVATE ${LIBCBCT} GTest::gtest_main)
  add_test(NAME Contracts.${contract}
    COMMAND ${CMAKE_COMMAND}
      "-DBUILD_DIR=${CMAKE_BINARY_DIR}"
      "-DBUILD_CONFIG=$<CONFIG>"
      "-DTEST_TARGET=${contract_target}"
      "-DTEST_EXECUTABLE=$<TARGET_FILE:${contract_target}>"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/check_contract.cmake")
  # Builds share one build tree, including when ctest runs with -j.
  set_tests_properties(Contracts.${contract} PROPERTIES
    RESOURCE_LOCK cbct_contract_build TIMEOUT 180)
endforeach()

# A consumer's lower requested standard must be raised by cbct's public requirements.
add_executable(cbct_public_headers_test test_public_headers.cpp)
set_target_properties(cbct_public_headers_test PROPERTIES
  CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
target_link_libraries(cbct_public_headers_test PRIVATE ${LIBCBCT})
add_test(NAME PublicHeaders.Cxx20Consumer COMMAND cbct_public_headers_test)

if (LIBCBCT_WITH_CUDA)
  target_sources(cbct_tests PRIVATE test_cuda_ptx.cpp test_fdk_cuda.cpp)
  target_link_libraries(cbct_tests PRIVATE CUDA::cuda_driver)
  add_dependencies(cbct_tests ${LIBCBCT_EXE})
  target_compile_definitions(cbct_tests PRIVATE
    LIBCBCT_SLANG_KERNEL_DIR="${LIBCBCT_SLANG_KERNEL_OUTPUT_DIR}")
  add_test(NAME BackendCli.Cuda
    COMMAND ${CMAKE_COMMAND} -DCBCT_EXE=$<TARGET_FILE:${LIBCBCT_EXE}>
            -P "${CMAKE_CURRENT_SOURCE_DIR}/check_cuda_backend.cmake")
endif()

# PRE_TEST: list tests when ctest runs, not at build time (the DLLs may not be on PATH while building)
gtest_discover_tests(cbct_tests DISCOVERY_MODE PRE_TEST)

if (LIBCBCT_WITH_VULKAN)
  add_executable(cbct_fdk_gpu_benchmark EXCLUDE_FROM_ALL benchmark_fdk_gpu.cpp)
  target_link_libraries(cbct_fdk_gpu_benchmark PRIVATE ${LIBCBCT})
  target_compile_definitions(cbct_fdk_gpu_benchmark PRIVATE
    LIBCBCT_SLANG_KERNEL_DIR="${LIBCBCT_SLANG_KERNEL_OUTPUT_DIR}")

  add_dependencies(cbct_tests ${LIBCBCT_EXE})
  # ICD overrides require the Vulkan loader; direct MoltenVK links do not use it.
  if (NOT Vulkan_LIBRARY MATCHES "MoltenVK")
    add_test(NAME BackendCli.AutoWithoutVulkanDriver
      COMMAND ${CMAKE_COMMAND} -DCBCT_EXE=$<TARGET_FILE:${LIBCBCT_EXE}>
              -P "${CMAKE_CURRENT_SOURCE_DIR}/check_backend_auto.cmake")
  endif()
  add_executable(cbct_vulkan_tests test_vulkan.cpp test_vulkan_compute.cpp)
  target_link_libraries(cbct_vulkan_tests PRIVATE ${LIBCBCT} cbct_vma GTest::gtest_main)
  gtest_discover_tests(cbct_vulkan_tests DISCOVERY_MODE PRE_TEST)
  target_sources(cbct_tests PRIVATE test_fdk_vulkan.cpp test_vulkan_operators.cpp)
  target_compile_definitions(cbct_tests PRIVATE
    LIBCBCT_SLANG_KERNEL_DIR="${LIBCBCT_SLANG_KERNEL_OUTPUT_DIR}")
endif()

if (LIBCBCT_WITH_SLANG)
  add_executable(cbct_slang_kernel_tests test_slang_kernels.cpp test_slang_layout.cpp)
  add_dependencies(cbct_slang_kernel_tests cbct_slang_cpu_kernels cbct_slang_kernels)
  target_include_directories(cbct_slang_kernel_tests PRIVATE "${LIBCBCT_SLANG_KERNEL_OUTPUT_DIR}"
    "${PROJECT_SOURCE_DIR}/submodules/jsonhpp/include")
  target_compile_definitions(cbct_slang_kernel_tests PRIVATE
    LIBCBCT_SLANG_KERNEL_DIR="${LIBCBCT_SLANG_KERNEL_OUTPUT_DIR}")
  target_link_libraries(cbct_slang_kernel_tests PRIVATE ${LIBCBCT} GTest::gtest_main)
  gtest_discover_tests(cbct_slang_kernel_tests DISCOVERY_MODE PRE_TEST)
endif()
