function(expect_failure diagnostic)
  execute_process(COMMAND "${CBCT_EXE}" ${ARGN} --no-preview --config missing.json
    RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error)
  if (NOT result STREQUAL "1" OR NOT error MATCHES "${diagnostic}")
    message(FATAL_ERROR "Unexpected CLI result for ${ARGN}: ${result}\n${output}\n${error}")
  endif()
endfunction()

foreach(backend cpu cuda auto slang-ptx unknown)
  expect_failure("Only Vulkan is supported" --backend "${backend}")
endforeach()
expect_failure("Unknown filter" --filter unknown)
expect_failure("device index" --vulkan-device=-2)

# Check both selection modes even when the loader cannot hide installed drivers.
set(unavailable "No Vulkan 1[.]1 compute device at index 2147483647|A Vulkan 1[.]1 compute driver is required")
expect_failure("${unavailable}" --vulkan-device=2147483647)
expect_failure("${unavailable}" --backend vulkan --vulkan-device=2147483647)

# Elevated Windows runners can ignore driver overrides. A direct MoltenVK
# link bypasses the loader entirely.
if (NOT WIN32 AND NOT VULKAN_LIB MATCHES "MoltenVK")
  set(ENV{VK_DRIVER_FILES} "${CMAKE_CURRENT_BINARY_DIR}/__no_driver__.json")
  set(ENV{VK_ICD_FILENAMES} "$ENV{VK_DRIVER_FILES}")
  expect_failure("Vulkan 1.1 compute")
  expect_failure("Vulkan 1.1 compute" --backend vulkan)
endif()
