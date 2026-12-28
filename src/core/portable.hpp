/// \file
/// \brief Host/device portability shims for the crypto core.
///
/// The whole src/core directory is deliberately written in a C++17-compatible
/// subset so that the SAME headers compile:
///  * as host C++23 code (g++/clang++, the rest of the project), and
///  * as CUDA device code (nvcc, which compiles .cu with -std=c++17).
///
/// Do not use C++23-only library features, exceptions, RTTI, or allocations in
/// anything under src/core. `<array>` is the one standard header the core
/// uses: `std::array` is trivially copyable, layout-identical to a C array,
/// and compiles identically as host and as CUDA device code.
#pragma once

#if defined(__CUDACC__)
#define YGG_HD __host__ __device__

// YGG_DV is for NAMESPACE-SCOPE CONSTANT VARIABLES shared by host and device
// code (tables read at runtime indices). nvcc's device pass only materialises
// such a variable if it is __device__-qualified, but its host pass warns
// (#20091-D) when host code reads a __device__ variable. __CUDA_ARCH__ is
// defined ONLY during the device pass, so gating the qualifier on it gives
// each pass the form it wants: __device__ constexpr to the device pass,
// plain constexpr to the host pass (same initializer, same values).
#if defined(__CUDA_ARCH__)
#define YGG_DV __device__
#else
#define YGG_DV
#endif

#else
#define YGG_HD
#define YGG_DV
#endif
