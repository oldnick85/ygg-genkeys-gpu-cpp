/// \file
/// \brief Runtime configuration (old tool's flags + GPU options).
#pragma once

#include <cstdint>
#include <string>

namespace ygg_genkeys
{

enum class EngineKind : std::uint8_t
{
    Auto,  // prefer CUDA, then OpenCL, fall back to CPU
    Cpu,
    Gpu,    // the CUDA backend
    Opencl,
};

struct Settings
{
    // legacy flags of yggdrasil-cpp-genkeys
    uint32_t threads_count = 0;      ///< -t/--threads (0 = hardware)
    uint32_t max_duration = 0;       ///< -T/--timeout seconds (0 = unlimited)
    uint32_t target_leading_zeros = 0;  ///< -z/--target-zeros (0 = no target)
    bool verbose = false;            ///< -v/--verbose
    bool ipv6_nice = false;          ///< -n/--ipv6-nice

    // new GPU-era options
    EngineKind engine = EngineKind::Auto;  ///< --cpu / --gpu / --opencl / auto
    uint32_t min_zero_bits = 8;      ///< -m/--min-z: initial engine hit threshold
    uint32_t gpu_blocks = 0;          ///< -B/--blocks: GPU grid size, CUDA/OpenCL (0 = auto)
    bool print_subnet = false;       ///< --subnet: also print the /64 subnet

    /// Filled by ParseOptions on -h/--help or a parse error.
    std::string help_text;
};

}  // namespace ygg_genkeys
