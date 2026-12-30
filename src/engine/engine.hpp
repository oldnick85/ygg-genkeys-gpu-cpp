/// \file
/// \brief The search engine abstraction shared by the CPU, CUDA and OpenCL
/// backends.
///
/// Contract:
///  * The engine consumes a shared, host-updated `threshold` (the current
///    "report hits with zero_bits >= threshold" bar) and pushes Candidates
///    that pass the hit policy onto the output queue.
///  * Hit policy: zero_bits >= threshold, or (ipv6_nice mode) an address
///    with >= 2 consecutive zero groups.
///  * Seeds come from the SeedSequence (base || lane || attempt), so runs
///    are reproducible and engines are cross-checkable.
#pragma once

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

#include "ygg_genkeys/candidate.hpp"
#include "ygg_genkeys/seed_sequence.hpp"

#include "../core/ed25519.hpp"
#include "../util/queue.hpp"

namespace ygg_genkeys
{

struct EngineParams
{
    SeedSequence seeds{};
    uint32_t threads = 1;  ///< CPU worker count
    std::atomic<uint32_t>* threshold = nullptr;  ///< shared hit threshold
    bool ipv6_nice = false;
    uint32_t gpu_blocks = 0;  ///< CUDA grid override (0 = auto)
};

class IEngine
{
  public:
    virtual ~IEngine() = default;

    /// Spawn workers; returns immediately.
    virtual void Start(const EngineParams& params,
                       ThreadSafeQueue<Candidate>& out) = 0;
    /// Signal stop and join all workers.
    virtual void Stop() = 0;
    /// Total attempts so far.
    [[nodiscard]] virtual uint64_t Attempts() const = 0;
    /// Human-readable backend name ("cpu" / "cuda" / "opencl").
    [[nodiscard]] virtual std::string Name() const = 0;
};

/// Hit decision shared by the engines (host side).
inline bool IsHit(uint32_t zero_bits, const std::atomic<uint32_t>& threshold,
                  bool ipv6_nice, uint32_t zero_blocks)
{
    if (zero_bits >= threshold.load(std::memory_order_relaxed)) {
        return true;
    }
    return ipv6_nice and zero_blocks >= 2;
}

}  // namespace ygg_genkeys
