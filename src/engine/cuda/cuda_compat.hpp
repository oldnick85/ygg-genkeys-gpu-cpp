/// \file
/// \brief Make kernels.cu compilable in TWO modes:
///
///  * real: nvcc compiles it with __global__ kernels and <<<>>> launches;
///  * host simulation: a plain C++ compiler (g++/clang) compiles the SAME
///    file with -DYGG_CUDA_HOST_SIM so the kernel logic can be unit-tested
///    on machines without an NVIDIA GPU.
///
/// The host-simulation shims run the kernel body for a single simulated
/// thread (blockIdx.x = threadIdx.x = 0), which is exactly what the unit
/// tests want: lane 0 of the search.
#pragma once

#if defined(YGG_CUDA_HOST_SIM) && !defined(__CUDACC__)

#include <cstdint>

// --- types ------------------------------------------------------------
struct dim3
{
    uint32_t x, y, z;
};

using cudaStream_t = void*;
// Fixed small base: the shim carries a single status code, and the default
// int-sized enum would draw performance-enum-size (the real cudaError
// lives in cuda_runtime.h on the nvcc path below).
enum cudaError : uint8_t
{
    cudaSuccess = 0
};
using cudaError_t = cudaError;

// --- built-in variables (simulated thread (0,0,0)) --------------------
inline dim3 blockIdx {0, 0, 0};
inline dim3 threadIdx {0, 0, 0};
inline dim3 blockDim {1, 1, 1};
inline dim3 gridDim {1, 1, 1};

// --- intrinsics --------------------------------------------------------
inline uint32_t atomicAdd(uint32_t* address, uint32_t value)
{
    const uint32_t old = *address;
    *address += value;
    return old;
}
inline int atomicAdd(int* address, int value)
{
    const int old = *address;
    *address += value;
    return old;
}
inline uint64_t atomicAdd(uint64_t* address, uint64_t value)
{
    const uint64_t old = *address;
    *address += value;
    return old;
}

/// Portable 64-bit atomic add: on Linux `uint64_t` is `unsigned long`, while
/// the CUDA device overloads of atomicAdd() only exist for
/// `unsigned long long` (same width), so the direct call does not resolve.
inline void ygg_atomic_add64(uint64_t* address, uint64_t value)
{
    *address += value;
}

// The double-underscore spellings are deliberate: they mirror the exact
// CUDA keywords kernels.cu must use, so the host simulation defines them
// away rather than renaming them at every call site. That spelling is what
// bugprone-reserved-identifier objects to; these macros exist only in
// this host-sim branch and never reach nvcc.
#define __threadfence() ((void)0)  // NOLINT(bugprone-reserved-identifier)
#define __restrict__  // NOLINT(bugprone-reserved-identifier)

// The search kernel stages a comb window row in shared memory. Under the
// host simulation these CUDA storage-class / barrier keywords degrade to
// plain function-local storage and a no-op barrier: the simulated block is
// a single thread (blockIdx == threadIdx == 0, blockDim == 1), so the
// cooperative staging loop just runs 256 iterations on that one thread.
#define __shared__  // NOLINT(bugprone-reserved-identifier)
#define __syncthreads() ((void)0)  // NOLINT(bugprone-reserved-identifier)

inline cudaError_t cudaGetLastError()
{
    return cudaSuccess;
}

/// Kernel qualifier in simulation mode: an ordinary (inlineable) function,
/// internal to the including TU. The [[maybe_unused]]: not every TU that
/// compiles the kernel source calls every kernel (the sim tests reach
/// selftest_kernel only through selftest_one; the device launch path
/// exists in nvcc builds), and a static function no TU calls draws
/// -Wunused-function from the compilers and clang-tidy alike.
#define YGG_KERNEL [[maybe_unused]] static

#else  // real CUDA compilation

#include <cuda_runtime.h>
// <cuda_runtime.h> does NOT provide the C++ fixed-width typedefs (uint64_t
// etc. are not pulled in transitively), and this branch uses uint64_t below,
// so pull them in here. The missing include is what broke the real-nvcc
// build: with uint64_t unresolved the EDG front end fails to parse the
// declaration, and its error recovery then poisons every later
// `#include <cstdint>` (kernels.cu, cuda_state.hpp, core headers), producing
// the confusing "the global scope has no \"uint8_t\"" cascade.
#include <cstdint>

#define YGG_KERNEL __global__

__device__ __forceinline__ void ygg_atomic_add64(uint64_t* address,
                                                  uint64_t value)
{
    // Linux uint64_t is `unsigned long`; the device atomicAdd overloads only
    // exist for `unsigned long long` (same width), so the direct call does
    // not resolve. 64-bit atomics require sm_60 or newer.
    atomicAdd(reinterpret_cast<unsigned long long*>(address),
              static_cast<unsigned long long>(value));
}

#endif
