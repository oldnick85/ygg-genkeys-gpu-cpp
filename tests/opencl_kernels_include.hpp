// opencl_kernels_include.hpp -- pulls opencl_kernels.cl into the test TU
// in host simulation mode with the right prelude and namespace.
#pragma once

// The sim prelude must be visible before opencl_kernels.cl is included.
#include "../src/engine/opencl/opencl_host_sim.hpp"

// The .cl is plain C99: wrapping the include in a namespace keeps the
// kernel-side names (fe_add, ge_madd, ...) separate from the C++ core
// (ygg_genkeys::crypto::fe_add, ...) while remaining the SAME source text
// the OpenCL driver compiles at runtime.
namespace ygg_genkeys::ocl
{
using namespace ygg_genkeys::ocl_sim;

#include "../src/engine/opencl/opencl_kernels.cl"

}  // namespace ygg_genkeys::ocl
