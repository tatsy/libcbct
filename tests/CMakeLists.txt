include(GoogleTest)

# This target must run without the production library, a loader, or generated kernels.
add_executable(cbct_reference_tests test_fdk_reference.cpp)
target_include_directories(cbct_reference_tests PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_definitions(cbct_reference_tests PRIVATE LIBCBCT_STATIC)
target_link_libraries(cbct_reference_tests PRIVATE GTest::gtest_main)
gtest_discover_tests(cbct_reference_tests DISCOVERY_MODE PRE_TEST)

if (LIBCBCT_REFERENCE_ONLY)
  return()
endif()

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
  test_fdk_vulkan.cpp
  test_fdk_contracts.cpp
  test_vulkan_operators.cpp
  test_vec.cpp
  contracts/vec_constexpr_constructors.cpp
  contracts/vec_constexpr_arithmetic.cpp
  contracts/vec_scalar_left.cpp
  contracts/vec_mixed_compound.cpp
  contracts/vec_geometry.cpp
  contracts/volume_foreach.cpp
  test_checked_size.cpp
  test_parse_number.cpp
  test_settings_numbers.cpp
  test_errors.cpp)

target_include_directories(cbct_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${OpenCV_INCLUDE_DIRS})
target_link_libraries(cbct_tests PRIVATE ${LIBCBCT} GTest::gtest_main opencv_core opencv_imgcodecs)

# A consumer's lower requested standard must be raised by cbct's public requirements.
add_executable(cbct_public_headers_test test_public_headers.cpp)
set_target_properties(cbct_public_headers_test PROPERTIES
  CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
target_link_libraries(cbct_public_headers_test PRIVATE ${LIBCBCT})
add_test(NAME PublicHeaders.Cxx20Consumer COMMAND cbct_public_headers_test)
set_tests_properties(PublicHeaders.Cxx20Consumer PROPERTIES SKIP_RETURN_CODE 77)

target_compile_definitions(cbct_tests PRIVATE LIBCBCT_SLANG_KERNEL_DIR="${LIBCBCT_SLANG_KERNEL_OUTPUT_DIR}")
gtest_discover_tests(cbct_tests DISCOVERY_MODE PRE_TEST)

add_executable(cbct_fdk_gpu_benchmark EXCLUDE_FROM_ALL benchmark_fdk_gpu.cpp)
target_link_libraries(cbct_fdk_gpu_benchmark PRIVATE ${LIBCBCT})
target_compile_definitions(cbct_fdk_gpu_benchmark PRIVATE
  LIBCBCT_SLANG_KERNEL_DIR="${LIBCBCT_SLANG_KERNEL_OUTPUT_DIR}")

add_executable(cbct_vulkan_tests test_vulkan.cpp test_vulkan_compute.cpp)
target_link_libraries(cbct_vulkan_tests PRIVATE ${LIBCBCT} cbct_vma GTest::gtest_main)
gtest_discover_tests(cbct_vulkan_tests DISCOVERY_MODE PRE_TEST)

add_test(NAME BackendCli.Diagnostics
  COMMAND ${CMAKE_COMMAND} "-DCBCT_EXE=$<TARGET_FILE:${LIBCBCT_EXE}>" "-DVULKAN_LIB=${Vulkan_LIBRARY}"
          -P "${CMAKE_CURRENT_SOURCE_DIR}/check_cli.cmake")
