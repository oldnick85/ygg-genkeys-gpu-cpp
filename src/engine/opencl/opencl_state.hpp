/// \file
/// \brief The device-side search state shared between the OpenCL kernel
/// (opencl_kernels.cl: ocl_device_state) and the host engine. Plain
/// `std::array` data only: identical layout in both compilations -- the
/// unit tests static_assert the field offsets against the .cl structs.
///
/// Memory-model notes (the persistent-kernel mailbox contract, mirroring
/// cuda_state.hpp):
///  * `threshold` and `stop` are written by the HOST while the kernel is
///    running, so the kernel must re-read them from global memory every
///    time -- hence `volatile`;
///  * `attempts`/`hit_count` are device-side atomics (the .cl enables
///    cl_khr_int64_base_atomics for the 64-bit counter);
///  * Ring records use a Lamport-style generation sequence: the writer sets
///    `seq = 2g+1` (odd, record being written), fills the data, issues
///    mem_fence(CLK_GLOBAL_MEM_FENCE), then sets `seq = 2g+2` (even, record
///    complete). The host only accepts a record when `seq == 2g+2` exactly,
///    so a snapshot taken while the record was mid-write is detected and
///    retried later.
///
/// Host <-> device visibility caveat (accepted, same trade-off as the CUDA
/// twin): OpenCL does not formally define concurrent host reads while a
/// persistent kernel writes. The engine polls through a separate command
/// queue, and the generation-sequence protocol above makes every torn or
/// stale read detectable -- this is the standard persistent-kernel pattern.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace ygg_genkeys::opencl
{

inline constexpr uint32_t kRingSize = 1024;  // power of two

struct HitRecord
{
    volatile uint32_t seq;          ///< generation marker: odd = writing, 2g+2 = complete
    std::array<uint8_t, 32> seed{};
    std::array<uint8_t, 32> pub{};
    uint32_t zero_bits{};
};

struct DeviceState
{
    volatile uint32_t threshold;    ///< host-updatable hit threshold
    volatile uint32_t stop;         ///< host sets 1 to finish the kernel
    uint64_t attempts{};   ///< approximate total (batched updates)
    uint32_t hit_count{};  ///< total hits ever (slots reserved via atomic_inc)
    std::array<HitRecord, kRingSize> ring{};
};

static_assert(sizeof(DeviceState) < 8UL * 1024 * 1024, "state must be small");
// std::array is guaranteed to overlay its elements without padding, so the
// host<->device memcpy of the whole struct keeps the old C-array layout.
static_assert(sizeof(HitRecord) == 4 + 32 + 32 + 4, "unexpected padding");
static_assert(offsetof(DeviceState, attempts) == 8, "unexpected layout");
static_assert(offsetof(DeviceState, hit_count) == 16, "unexpected layout");
static_assert(offsetof(DeviceState, ring) == 20, "unexpected layout");

}  // namespace ygg_genkeys::opencl
