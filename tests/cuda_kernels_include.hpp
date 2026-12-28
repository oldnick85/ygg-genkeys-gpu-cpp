// cuda_kernels_include.hpp -- pulls kernels.cu into the test TU in host
// simulation mode with the right include paths.
#pragma once

// The sim macros must be visible before kernels.cu is included.
#include "../src/engine/cuda/cuda_compat.hpp"

#include "../src/engine/cuda/kernels.cu"
