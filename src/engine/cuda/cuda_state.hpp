/// \file
/// \brief The device-side search state shared between the CUDA kernel and
/// the host engine. Plain `std::array` data only: identical layout in both
/// compilations.
///
/// Memory-model notes (this is the persistent-kernel mailbox contract):
///  * `threshold` and `stop` are written by the HOST via cudaMemcpy while the
///    kernel is running, so the kernel must re-read them from global memory
///    every time -- hence `volatile` (without it nvcc may hoist the load out
///    of the loop and the kernel would never notice a stop).
///  * `attempts`/`hit_count` are device-side atomics (uint32/uint64).
///  * Ring records use a Lamport-style generation sequence: the writer sets
///    `seq = 2g+1` (odd, record being written), fills the data, issues
///    __threadfence(), then sets `seq = 2g+2` (even, record complete). The
///    host only accepts a record when `seq == 2g+2` exactly, so a snapshot
///    taken while the record was mid-write is detected and retried later.
#pragma once

#include <array>
#include <cstdint>

namespace ygg_genkeys::cuda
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
    uint32_t hit_count{};  ///< total hits ever (slots reserved via atomicAdd)
    std::array<HitRecord, kRingSize> ring{};
};

static_assert(sizeof(DeviceState) < 8UL * 1024 * 1024, "state must be small");
// std::array is guaranteed to overlay its elements without padding, so the
// device/host memcpy of the whole struct keeps the old C-array layout.
static_assert(sizeof(HitRecord) == 4 + 32 + 32 + 4, "unexpected padding");

}  // namespace ygg_genkeys::cuda
