/// \file
/// \brief Deterministic engine run against generated vectors plus
/// stop/attempts semantics.
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <thread>

#include "../src/engine/cpu_engine.hpp"
#include "../src/util/queue.hpp"
#include "vectors_gen.hpp"

using namespace ygg_genkeys;

namespace
{
uint32_t lane_of(const Seed& s)
{
    return s.bytes[24] | (s.bytes[25] << 8) | (s.bytes[26] << 16) |
           (uint32_t(s.bytes[27]) << 24);
}
uint32_t attempt_of(const Seed& s)
{
    return s.bytes[28] | (s.bytes[29] << 8) | (s.bytes[30] << 16) |
           (uint32_t(s.bytes[31]) << 24);
}
}  // namespace

TEST(CpuEngine, DeterministicSearchFirstHitsPerLaneMatchTheVectors)
{
    SeedSequence seq{};
    std::ranges::copy(ygg_genkeys::test_vectors::kEngineBase24, seq.base.begin());
    std::atomic<uint32_t> threshold{ygg_genkeys::test_vectors::kEngineThreshold};

    CpuEngine engine(HostTables());
    ThreadSafeQueue<Candidate> queue;
    EngineParams params;
    params.seeds = seq;
    params.threads = 2;  // lanes 0 and 1
    params.threshold = &threshold;
    params.ipv6_nice = false;
    engine.Start(params, queue);

    // expected: first hit per lane equals kEngineHits
    std::array<bool, 2> got_lane{false, false};
    std::array<Seed, 2> first_seed{};
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while ((not got_lane[0] or not got_lane[1]) and
           std::chrono::steady_clock::now() < deadline) {
        auto hit = queue.try_pop_front();
        if (not hit) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            continue;
        }
        const uint32_t lane = lane_of(hit->seed);
        EXPECT_TRUE(lane < 2);
        if (not got_lane[lane]) {
            got_lane[lane] = true;
            first_seed[lane] = hit->seed;
            EXPECT_TRUE(hit->zero_bits == ygg_genkeys::test_vectors::kEngineHits[lane].zero_bits);
            EXPECT_TRUE(hit->public_key.ToHex() ==
                  std::string(ygg_genkeys::test_vectors::kEngineHits[lane].pub));
            EXPECT_TRUE(hit->seed.ToHex() ==
                  std::string(ygg_genkeys::test_vectors::kEngineHits[lane].seed));
            EXPECT_TRUE(attempt_of(hit->seed) ==
                  ygg_genkeys::test_vectors::kEngineHits[lane].attempt);
        }
    }
    engine.Stop();
    EXPECT_TRUE(got_lane[0]);
    EXPECT_TRUE(got_lane[1]);
    // attempts must cover the highest first-hit index
    EXPECT_TRUE(engine.Attempts() >=
          ygg_genkeys::test_vectors::kEngineHits[1].attempt +
              ygg_genkeys::test_vectors::kEngineHits[0].attempt + 2);
}

TEST(CpuEngine, HitFilteringRespectsTheSharedThreshold)
{
    SeedSequence seq{};
    std::ranges::copy(ygg_genkeys::test_vectors::kEngineBase24, seq.base.begin());
    std::atomic<uint32_t> threshold{30};
    CpuEngine engine(HostTables());
    ThreadSafeQueue<Candidate> queue;
    EngineParams params;
    params.seeds = seq;
    params.threads = 1;
    params.threshold = &threshold;
    engine.Start(params, queue);
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    engine.Stop();
    // no z>=30 hits in 200ms of single-thread search (probability ~2^-30/s)
    // and nothing may be pushed below the threshold
    while (auto hit = queue.try_pop_front()) {
        EXPECT_TRUE(hit->zero_bits >= 30);
    }
}

TEST(CpuEngine, StopJoinsPromptly)
{
    std::atomic<uint32_t> threshold{8};
    CpuEngine engine(HostTables());
    ThreadSafeQueue<Candidate> queue;
    EngineParams params;
    params.seeds = SeedSequence{};
    params.threads = 4;
    params.threshold = &threshold;
    engine.Start(params, queue);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    const auto t0 = std::chrono::steady_clock::now();
    engine.Stop();
    const auto dt = std::chrono::steady_clock::now() - t0;
    EXPECT_TRUE(dt < std::chrono::seconds(2));
    EXPECT_TRUE(engine.Attempts() > 0);
}

TEST(CpuEngine, AttemptsCounterGrowsAndHitsCarryValidAddresses)
{
    std::atomic<uint32_t> threshold{6};
    CpuEngine engine(HostTables());
    ThreadSafeQueue<Candidate> queue;
    EngineParams params;
    params.seeds = SeedSequence{};
    params.threads = 2;
    params.threshold = &threshold;
    params.ipv6_nice = false;
    engine.Start(params, queue);
    // adaptive wait: slow/debug builds need longer to produce hits
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::seconds(60);
    int checked = 0;
    while (engine.Attempts() < 2000 and
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        while (auto hit = queue.try_pop_front()) {
            const auto addr = AddrForKey(hit->public_key);
            EXPECT_TRUE(addr.bytes[1] == hit->zero_bits);
            ++checked;
        }
    }
    engine.Stop();
    while (auto hit = queue.try_pop_front()) {
        const auto addr = AddrForKey(hit->public_key);
        EXPECT_TRUE(addr.bytes[1] == hit->zero_bits);
        ++checked;
    }
    EXPECT_TRUE(engine.Attempts() >= 2000);
    EXPECT_TRUE(checked > 0);
}
