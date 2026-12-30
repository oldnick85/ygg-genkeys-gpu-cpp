/// \file
/// \brief Make opencl_kernels.cl compilable as host C++ (the OpenCL host
/// simulation, the twin of cuda_compat.hpp).
///
/// opencl_kernels.cl is written in an OpenCL C 1.2 / C99 subset so that the
/// OpenCL driver can compile it at RUN time. For machines without any
/// OpenCL runtime the SAME file is pulled into the unit tests as plain C++:
///
///   1. the including TU includes this prelude FIRST (see
///      tests/opencl_kernels_include.hpp -- exactly the cuda_compat.hpp /
///      kernels.cu arrangement);
///   2. the OpenCL keywords degrade to C++-compatible forms:
///      `__kernel`/`__global`/`__local`/`__private` vanish, `__constant`
///      becomes plain const, `uint`/`ulong`/`uchar` become the fixed-width
///      typedefs;
///   3. the built-ins the kernels use (get_global_id, barrier, the
///      atomics, mem_fence) become host shims. The simulation runs the
///      kernel body for a single simulated work-item (global id 0, local
///      size 1 -- the whole work-group is one thread), which is what the
///      golden-vector tests want: lane 0 of the search.
#pragma once

#include <cstddef>
#include <cstdint>

// The OpenCL storage-class keywords are textual macros: they must be
// defined BEFORE opencl_kernels.cl is included and are invisible to the
// OpenCL driver (this header is never shipped to it -- the engine feeds the
// driver the raw .cl text). The double-underscore spelling is what
// bugprone-reserved-identifier objects to; like the CUDA twin
// (cuda_compat.hpp), the host simulation keeps it on purpose -- these
// macros exist only on the host-sim path and never reach an OpenCL driver.
#define __kernel  // NOLINT(bugprone-reserved-identifier)
#define __global  // NOLINT(bugprone-reserved-identifier)
#define __local  // NOLINT(bugprone-reserved-identifier)
#define __private  // NOLINT(bugprone-reserved-identifier)
#define __constant const  // NOLINT(bugprone-reserved-identifier)

namespace ygg_genkeys::ocl_sim
{

using uchar = std::uint8_t;
using uint = std::uint32_t;
using ulong = std::uint64_t;

inline constexpr unsigned CLK_LOCAL_MEM_FENCE = 0x1u;
inline constexpr unsigned CLK_GLOBAL_MEM_FENCE = 0x2u;

// --- built-in variables (simulated work-item of a one-item group) --------
// sim_global_id lets a test move the single simulated work-item to grid
// position i (the selftest kernel is one-item-per-vector; the CUDA twin does
// the same with its host-simulation launcher loop). Defaults to 0 -- the
// golden search tests want lane 0.
inline std::size_t sim_global_id = 0;

inline std::size_t get_global_id(int)
{
    return sim_global_id;
}
inline std::size_t get_local_id(int)
{
    return 0;
}
inline std::size_t get_local_size(int)
{
    return 1;
}
inline std::size_t get_global_size(int)
{
    return 1;
}

// --- barriers / fences: the simulated group is a single thread -----------
inline void barrier(unsigned)
{
}
inline void mem_fence(unsigned)
{
}

// --- old-style atomics, SPEC-SHAPED (OpenCL 1.2): plain read-modify-write
// in the sim. Only the overloads that really exist in OpenCL C 1.2 are
// declared: the 32-bit atomic_* core set and the 64-bit atom_* forms of
// cl_khr_int64_base_atomics. A nonconforming spelling (e.g. atomic_add on
// a ulong -- 64-bit atomic_* only exists since OpenCL C 2.0) therefore
// FAILS this compilation, i.e. the test-suite build itself is the
// conformance net for the .cl text (the bug class that only a real
// driver's clBuildProgram caught before, silently, on the first GPU run).
inline uint atomic_inc(volatile uint* p)
{
    const uint old = *p;
    *p = old + 1u;
    return old;
}
inline int atomic_add(volatile int* p, int value)
{
    const int old = *p;
    *p = old + value;
    return old;
}
inline uint atomic_add(volatile uint* p, uint value)
{
    const uint old = *p;
    *p = old + value;
    return old;
}
inline ulong atom_add(volatile ulong* p, ulong value)
{
    const ulong old = *p;
    *p = old + value;
    return old;
}

}  // namespace ygg_genkeys::ocl_sim
