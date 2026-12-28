/// \file
/// \brief Deterministic seed derivation shared by the CPU and GPU engines.
///
/// seed = base(24 random bytes from a host CSPRNG)
///        || lane (u32 LE: worker thread / CUDA thread id)
///        || attempt (u32 LE: per-lane counter)
///
/// The random base is drawn once per run; within the run the seeds are a
/// counter-mode sequence, exactly like the ++seed scheme of the old CPU tool.
/// The identical layout on both engines makes the search reproducible and
/// lets the tests cross-check one engine against the other.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>

#include "bytes.hpp"

namespace ygg_genkeys
{

struct SeedSequence
{
    std::array<uint8_t, 24> base{};

    /// Deterministic seed for (lane, attempt).
    [[nodiscard]] Seed Make(uint32_t lane, uint32_t attempt) const
    {
        const std::array<uint8_t, 8> tail{
            (uint8_t)(lane & 0xff), (uint8_t)(lane >> 8),
            (uint8_t)(lane >> 16), (uint8_t)(lane >> 24),
            (uint8_t)(attempt & 0xff), (uint8_t)(attempt >> 8),
            (uint8_t)(attempt >> 16), (uint8_t)(attempt >> 24)};
        Seed s{};
        std::ranges::copy(base, s.bytes.begin());
        std::ranges::copy(tail, s.bytes.begin() + 24);
        return s;
    }
};

}  // namespace ygg_genkeys
