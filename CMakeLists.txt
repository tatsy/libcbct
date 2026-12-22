cmake_minimum_required(VERSION 3.24 FATAL_ERROR)
project(LibCBCT LANGUAGES CXX)

include(FetchContent)
set(FETCHCONTENT_QUIET ON)

# ===============================================
# Options
# ===============================================
option(LIBCBCT_REFERENCE_ONLY "Build only the independent CPU reference tests" OFF)
option(LIBCBCT_WITH_OPENMP "Build with OpenMP support" OFF)
option(LIBCBCT_BUILD_TESTS "Build tests" OFF)
option(LIBCBCT_BUILD_STATIC_LIBS "Build static libraries rather than shared libraries" OFF)
option(LIBCBCT_BUILD_OPENCV_FROM_SOURCE "Build OpenCV from source" OFF)

if (LIBCBCT_REFERENCE_ONLY)
  set(LIBCBCT_BUILD_TESTS ON)
endif()

# ===============================================
# Global build targets
# ===============================================
set(LIBCBCT "cbct")
set(LIBCBCT_EXE "cbct_exe")

# ===============================================
# Compiler settings
# ===============================================
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if (MSVC)
  add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:/utf-8>")
endif()

# ===============================================
# Output directories
# ===============================================
foreach(CONFIG_TYPE Debug Release RelWithDebInfo MinSizeRel)
  string(TOUPPER ${CONFIG_TYPE} CONFIG)
  set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY_${CONFIG} ${CMAKE_BINARY_DIR}/lib)
  set(CMAKE_LIBRARY_OUTPUT_DIRECTORY_${CONFIG} ${CMAKE_BINARY_DIR}/bin)
  set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_${CONFIG} ${CMAKE_BINARY_DIR}/bin)
endforeach()
set(CMAKE_DEBUG_POSTFIX "-debug")

# ===============================================
# Tests
# ===============================================
if (LIBCBCT_BUILD_TESTS)
  FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest
    GIT_TAG v1.17.0
    GIT_SHALLOW TRUE
  )

  # Use the shared C runtime (/MD) on MSVC to match libcbct
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)

  enable_testing()
endif()


if (LIBCBCT_REFERENCE_ONLY)
  add_subdirectory(tests)
  return()
endif()

if (LIBCBCT_WITH_CUDA OR (DEFINED LIBCBCT_WITH_VULKAN AND NOT LIBCBCT_WITH_VULKAN))
  message(FATAL_ERROR "libcbct now requires Vulkan. Remove legacy backend flags or use LIBCBCT_REFERENCE_ONLY=ON for CPU reference tests.")
endif()

if (LIBCBCT_WITH_OPENMP)
  find_package(OpenMP REQUIRED)
endif()

include(cmake/VulkanDependencies.cmake)
if (APPLE)
  get_filename_component(LIBCBCT_VULKAN_LIB_DIR "${Vulkan_LIBRARY}" DIRECTORY)
  list(APPEND CMAKE_BUILD_RPATH "${LIBCBCT_VULKAN_LIB_DIR}")
endif()

# Only the command-line compiler is used at build time.
find_program(SLANGC_EXECUTABLE NAMES slangc
  HINTS "${slang_ROOT}" "$ENV{SLANG_ROOT}" "$ENV{VULKAN_SDK}" PATH_SUFFIXES bin REQUIRED)
include(cmake/SlangKernels.cmake)

# Header-only dependencies for the library and CLI.
FetchContent_Declare(
  nlohmann_json
  URL https://codeload.github.com/nlohmann/json/tar.gz/c8b66cf36e9e00516fd8cebaf15787ec031f5ae0
  URL_HASH SHA256=ed20fe04a57f8486270f28e5a22d57b2718cefaa1c6e40f27c8864e9fe14a429
)
FetchContent_Declare(
  cxxopts
  URL https://codeload.github.com/jarro2783/cxxopts/tar.gz/929bf2de375dba6f3a24a3a8fe681389b2b58a5b
  URL_HASH SHA256=6667e61f6fccfba570d9eb523ea3e2a78297681ee2cec8ddc3a81e54101a70c5
)
FetchContent_MakeAvailable(nlohmann_json cxxopts)

# ===============================================
# OpenCV
# ===============================================
if (NOT LIBCBCT_BUILD_OPENCV_FROM_SOURCE)
  find_package(OpenCV QUIET CONFIG)
endif()

if (OpenCV_FOUND)
  message(STATUS "OpenCV found! Version: ${OpenCV_VERSION}")
else()
  # Build OpenCV from source
  message(STATUS "Building OpenCV from source...")
  FetchContent_Declare(
    opencv
    GIT_REPOSITORY https://github.com/opencv/opencv
    GIT_TAG 4.12.0
    GIT_SHALLOW TRUE
    GIT_PROGRESS TRUE
  )

  set(BUILD_LIST "core;imgproc;imgcodecs;highgui" CACHE INTERNAL "")
  set(BUILD_TESTS OFF CACHE INTERNAL "")
  set(BUILD_EXAMPLES OFF CACHE INTERNAL "")
  set(BUILD_PERF_TESTS OFF CACHE INTERNAL "")
  set(BUILD_JAVA OFF CACHE INTERNAL "")
  set(BUILD_opencv_python2 OFF CACHE INTERNAL "")
  set(BUILD_opencv_python3 OFF CACHE INTERNAL "")
  set(BUILD_opencv_apps OFF CACHE INTERNAL "")
  set(OPEMCV_FORCE_3RDPARTY_BUILD ON CACHE INTERNAL "")
  set(WITH_OPENEXR OFF CACHE INTERNAL "")
  set(WITH_IPP OFF CACHE INTERNAL "")
  set(WITH_VTK OFF CACHE INTERNAL "")
  set(WITH_OPENCL OFF CACHE INTERNAL "")
  set(WITH_FFMPEG OFF CACHE INTERNAL "")
  set(WITH_GSTREAMER OFF CACHE INTERNAL "")
  set(WITH_MSMF OFF CACHE INTERNAL "")          # Windows
  set(WITH_DSHOW OFF CACHE INTERNAL "")         # Windows
  set(WITH_V4L OFF CACHE INTERNAL "")           # Linux
  set(WITH_AVFOUNDATION OFF CACHE INTERNAL "")  # macOS

  FetchContent_MakeAvailable(opencv)
  if (APPLE AND NOT IOS AND NOT XROS AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    # OpenCV 4.12 unconditionally includes Apple image bridges in imgcodecs.
    # They require Clang's Objective-C++/SDK support; libcbct uses C++ file I/O.
    get_target_property(libcbct_imgcodecs_sources opencv_imgcodecs SOURCES)
    list(REMOVE_ITEM libcbct_imgcodecs_sources
      "${opencv_SOURCE_DIR}/modules/imgcodecs/src/apple_conversions.mm"
      "${opencv_SOURCE_DIR}/modules/imgcodecs/src/macosx_conversions.mm")
    set_property(TARGET opencv_imgcodecs PROPERTY SOURCES "${libcbct_imgcodecs_sources}")
    message(STATUS "OpenCV: omitting Apple image bridges for macOS GCC")
  endif()
  set(OpenCV_INCLUDE_DIRS
    ${opencv_SOURCE_DIR}/include
    ${CMAKE_CURRENT_BINARY_DIR}
    ${opencv_SOURCE_DIR}/modules/core/include
    ${opencv_SOURCE_DIR}/modules/highgui/include
    ${opencv_SOURCE_DIR}/modules/imgproc/include
    ${opencv_SOURCE_DIR}/modules/imgcodecs/include
  )
endif()

add_subdirectory(src)
if (LIBCBCT_BUILD_TESTS)
  add_subdirectory(tests)
endif()
