cmake_minimum_required(VERSION 3.20)

project(ygg-genkeys-gpu-cpp
    VERSION 0.3.0
    DESCRIPTION "Yggdrasil high-address key miner: CPU + CUDA + OpenCL backends"
    LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include(GNUInstallDirs)

option(BUILD_TESTS "Build the unit tests (googletest)" ON)
option(BUILD_BENCH "Build micro benchmarks" ON)
option(ENABLE_CUDA "Enable the CUDA backend (needs the nvcc toolkit)" ON)
option(ENABLE_OPENCL "Enable the OpenCL backend (needs ocl-icd-opencl-dev / an OpenCL ICD + headers)" OFF)
option(ENABLE_COVERAGE "Build with coverage instrumentation (Debug-like)" OFF)
option(ENABLE_SANITIZERS "Build with AddressSanitizer + UBSan (tests: scripts/test_sanitizers.sh)" OFF)

# ---------------------------------------------------------------------------
# CUDA backend detection (optional)
# ---------------------------------------------------------------------------
set(YGG_HAVE_CUDA OFF)
if(ENABLE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        # CUDA::cudart (linked below) is provided by the CUDAToolkit package,
        # not by enable_language(CUDA) itself.
        find_package(CUDAToolkit REQUIRED)
        set(YGG_HAVE_CUDA ON)
        set(CMAKE_CUDA_STANDARD 17)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        message(STATUS "CUDA backend enabled (${CMAKE_CUDA_COMPILER})")
    else()
        message(STATUS "CUDA toolkit not found -- building CPU-only")
    endif()
else()
    message(STATUS "CUDA backend disabled by option")
endif()

# ---------------------------------------------------------------------------
# OpenCL backend detection (optional): the kernels are OpenCL C source
# compiled by the DRIVER at runtime, so the build needs only the ICD loader
# + headers and embeds the source text via a small codegen step
# (scripts/embed_cl.py).
# ---------------------------------------------------------------------------
set(YGG_HAVE_OPENCL OFF)
if(ENABLE_OPENCL)
    find_package(OpenCL QUIET)
    if(OpenCL_FOUND)
        # the codegen step needs python3 (the project already depends on it
        # for scripts/gen_test_vectors.py at development time)
        find_package(Python3 COMPONENTS Interpreter REQUIRED)
        set(YGG_HAVE_OPENCL ON)
        add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/opencl_kernels_str.h
            COMMAND ${Python3_EXECUTABLE}
                    ${CMAKE_CURRENT_SOURCE_DIR}/scripts/embed_cl.py
                    ${CMAKE_CURRENT_SOURCE_DIR}/src/engine/opencl/opencl_kernels.cl
                    ${CMAKE_CURRENT_BINARY_DIR}/opencl_kernels_str.h
            DEPENDS src/engine/opencl/opencl_kernels.cl scripts/embed_cl.py
            COMMENT "Embedding opencl_kernels.cl into opencl_kernels_str.h")
        message(STATUS "OpenCL backend enabled (${OPENCL_LIBRARIES})")
    else()
        message(STATUS "OpenCL not found (install ocl-icd-opencl-dev) -- building without the OpenCL backend")
    endif()
else()
    message(STATUS "OpenCL backend disabled by option")
endif()

# ---------------------------------------------------------------------------
# Core library: portable crypto (headers) + CPU engine + app glue
# ---------------------------------------------------------------------------
configure_file(src/app/version.h.in ${CMAKE_CURRENT_BINARY_DIR}/version.h)

add_library(ygg_genkeys_core STATIC
    src/engine/cpu_engine.cpp
    src/app/options.cpp
    src/app/runner.cpp)
target_include_directories(ygg_genkeys_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_BINARY_DIR})
target_compile_features(ygg_genkeys_core PUBLIC cxx_std_23)
if(YGG_HAVE_CUDA)
    target_sources(ygg_genkeys_core PRIVATE src/engine/cuda/kernels.cu)
    target_compile_definitions(ygg_genkeys_core PUBLIC YGG_HAVE_CUDA=1)
    # kernels.cu and the shared crypto headers use std::array members
    # (operator[], data(), ...) from __host__ __device__ code, and the
    # hit-ring mailbox is indexed directly inside the __global__ kernel.
    # Those are host-only constexpr member functions; nvcc needs
    # --expt-relaxed-constexpr to use them on the device side. Without the
    # flag every such call from a __host__ __device__ function is a
    # #20013-D/#20015-D warning and a direct call from a __global__ entry
    # point is a hard error. CUDA compilations only, never passed to g++.
    target_compile_options(ygg_genkeys_core PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
    # cuda_engine.cpp (compiled inside the exe/test/bench targets that link
    # ygg_genkeys_core) includes <cuda_runtime.h>, and the toolkit headers are not
    # on the default include path for /usr/local/cuda-style installs. Make
    # them visible to ygg_genkeys_core and everything that links it; SYSTEM keeps
    # -Wall and clang-tidy away from the third-party toolkit headers.
    target_include_directories(ygg_genkeys_core SYSTEM PUBLIC
        ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
endif()
if(YGG_HAVE_OPENCL)
    target_compile_definitions(ygg_genkeys_core PUBLIC YGG_HAVE_OPENCL=1)
    target_include_directories(ygg_genkeys_core SYSTEM PUBLIC
        ${OpenCL_INCLUDE_DIRS})
endif()
if(ENABLE_COVERAGE)
    target_compile_options(ygg_genkeys_core PUBLIC --coverage -O1 -g)
    target_link_options(ygg_genkeys_core PUBLIC --coverage)
endif()

# ---------------------------------------------------------------------------
# CLI application
# ---------------------------------------------------------------------------
add_executable(${PROJECT_NAME}
    src/app/main.cpp)
target_link_libraries(${PROJECT_NAME} PRIVATE ygg_genkeys_core)
target_compile_options(${PROJECT_NAME} PRIVATE -Wall -Wextra)

if(YGG_HAVE_CUDA)
    # cuda_engine.cpp + runtime API + cudart
    target_sources(${PROJECT_NAME} PRIVATE src/engine/cuda/cuda_engine.cpp)
    target_link_libraries(${PROJECT_NAME} PRIVATE CUDA::cudart)
endif()
if(YGG_HAVE_OPENCL)
    target_sources(${PROJECT_NAME} PRIVATE
        src/engine/opencl/opencl_engine.cpp
        ${CMAKE_CURRENT_BINARY_DIR}/opencl_kernels_str.h)
    target_link_libraries(${PROJECT_NAME} PRIVATE ${OpenCL_LIBRARIES})
endif()

install(TARGETS ${PROJECT_NAME} RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

# ---------------------------------------------------------------------------
# Tests (googletest -- an external dependency, nothing is vendored)
# ---------------------------------------------------------------------------
if(BUILD_TESTS)
    # The system package is used when present (GTestConfig.cmake / FindGTest:
    # libgtest-dev on Debian/Ubuntu, gtest-devel on Fedora, googletest from
    # Homebrew); otherwise FetchContent downloads the same pinned GoogleTest
    # v1.18.0 that the Meson wrapdb fallback uses (subprojects/gtest.wrap).
    find_package(GTest QUIET)
    if(NOT GTest_FOUND)
        message(STATUS "GTest not found -- fetching pinned GoogleTest v1.18.0 via FetchContent")
        include(FetchContent)
        # googletest subproject options: skip gmock, do not install
        set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
        set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
        FetchContent_Declare(googletest
            URL https://github.com/google/googletest/archive/refs/tags/v1.18.0.tar.gz
            URL_HASH SHA256=6e3191c1455468b3fc35a417fb565c1c5071aee1b7e7f85e30cf48a98d37d8b5)
        FetchContent_MakeAvailable(googletest)
        if(TARGET GTest::gtest)
            set(YGG_GTEST_TARGET GTest::gtest)  # upstream provides the namespaced alias
        else()
            set(YGG_GTEST_TARGET gtest)         # plain googletest target name
        endif()
    else()
        set(YGG_GTEST_TARGET GTest::gtest)
    endif()
    enable_testing()
    add_executable(ygg_genkeys_tests
        tests/test_main.cpp
        tests/test_sha512.cpp
        tests/test_fe25519.cpp
        tests/test_ge25519.cpp
        tests/test_ed25519.cpp
        tests/test_address.cpp
        tests/test_bytes.cpp
        tests/test_candidate.cpp
        tests/test_seed_sequence.cpp
        tests/test_queue.cpp
        tests/test_options.cpp
        tests/test_cuda.cpp
        tests/test_cpu_engine.cpp
        tests/test_opencl.cpp
        tests/test_format.cpp
        tests/test_runner.cpp)
    target_link_libraries(ygg_genkeys_tests PRIVATE ygg_genkeys_core ${YGG_GTEST_TARGET})
    target_include_directories(ygg_genkeys_tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    target_compile_options(ygg_genkeys_tests PRIVATE -Wall -Wextra)
    if(YGG_HAVE_CUDA)
        target_sources(ygg_genkeys_tests PRIVATE src/engine/cuda/cuda_engine.cpp)
        target_link_libraries(ygg_genkeys_tests PRIVATE CUDA::cudart)
    endif()
    if(YGG_HAVE_OPENCL)
        # test_opencl.cpp hosts the .cl host-simulation tests in EVERY
        # build; the real-device test compiles only with the backend on.
        target_sources(ygg_genkeys_tests PRIVATE
            src/engine/opencl/opencl_engine.cpp
            ${CMAKE_CURRENT_BINARY_DIR}/opencl_kernels_str.h)
        target_link_libraries(ygg_genkeys_tests PRIVATE ${OpenCL_LIBRARIES})
    endif()
    add_test(NAME ygg_genkeys_tests COMMAND ygg_genkeys_tests)
endif()

if(BUILD_BENCH AND NOT ENABLE_COVERAGE)
    add_executable(ygg_genkeys_bench tests/bench.cpp)
    target_link_libraries(ygg_genkeys_bench PRIVATE ygg_genkeys_core)
    target_compile_options(ygg_genkeys_bench PRIVATE -Wall -Wextra)
    if(YGG_HAVE_CUDA)
        target_sources(ygg_genkeys_bench PRIVATE src/engine/cuda/cuda_engine.cpp)
        target_link_libraries(ygg_genkeys_bench PRIVATE CUDA::cudart)
    endif()
    if(YGG_HAVE_OPENCL)
        target_sources(ygg_genkeys_bench PRIVATE
            src/engine/opencl/opencl_engine.cpp
            ${CMAKE_CURRENT_BINARY_DIR}/opencl_kernels_str.h)
        target_link_libraries(ygg_genkeys_bench PRIVATE ${OpenCL_LIBRARIES})
    endif()
endif()

# ---------------------------------------------------------------------------
# Sanitizers (full suite under ASan+UBSan: scripts/test_sanitizers.sh)
# ---------------------------------------------------------------------------
if(ENABLE_SANITIZERS)
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -O1 -g)
    add_link_options(-fsanitize=address,undefined)
endif()

# ---------------------------------------------------------------------------
# Documentation (doxygen): cmake --build build --target docs
# ---------------------------------------------------------------------------
find_package(Doxygen)
if(DOXYGEN_FOUND)
    set(DOXYGEN_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/doxygen)
    set(DOXYGEN_PROJECT_BRIEF "GPU-accelerated miner for Yggdrasil high addresses (CPU + CUDA backends)")
    set(DOXYGEN_EXTRACT_ALL YES)
    set(DOXYGEN_RECURSIVE YES)
    set(DOXYGEN_FILE_PATTERNS "*.hpp *.cpp *.cu")
    set(DOXYGEN_EXTENSION_MAPPING "cu=c++")
    set(DOXYGEN_GENERATE_LATEX NO)
    set(DOXYGEN_GENERATE_TREEVIEW YES)
    set(DOXYGEN_QUIET YES)
    doxygen_add_docs(docs
        ${CMAKE_CURRENT_SOURCE_DIR}/docs
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/tests
        COMMENT "Generating API documentation with Doxygen")
else()
    message(STATUS "doxygen not found -- the 'docs' target is unavailable")
endif()

# ---------------------------------------------------------------------------
# clang-tidy: cmake --build build --target clang-tidy
# (uses the compile_commands.json of this build directory)
# ---------------------------------------------------------------------------
find_program(CLANG_TIDY NAMES clang-tidy clang-tidy-18 clang-tidy-17 clang-tidy-16)
if(CLANG_TIDY)
    add_custom_target(clang-tidy
        COMMAND ${CMAKE_COMMAND} -E echo "clang-tidy over the project TUs (${CLANG_TIDY})"
        COMMAND /bin/sh scripts/run_clang_tidy.sh ${CMAKE_BINARY_DIR}
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        COMMENT "Running clang-tidy")
else()
    message(STATUS "clang-tidy not found -- the 'clang-tidy' target is unavailable")
endif()
