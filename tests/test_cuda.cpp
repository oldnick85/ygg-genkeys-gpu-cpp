/// \file
/// \brief CUDA backend tests.
///
/// 1. "Kernel simulation" -- kernels.cu compiled in host-simulation mode
///    (-DYGG_CUDA_HOST_SIM) runs the exact kernel body single-threaded and is
///    checked against the deterministic golden search vectors. This validates
///    the seed layout, the hit policy, the ring buffer bookkeeping and the
///    attempts accounting on machines without an NVIDIA GPU.
///
/// 2. Real-GPU tests -- run when a CUDA device is visible (and the project
///    was built with -DENABLE_CUDA=ON); skipped otherwise.
#include <gtest/gtest.h>

#include <array>
#include <cstring>
#include <string>

#include "vectors_gen.hpp"

#if !defined(YGG_HAVE_CUDA)
// Host-simulation tests: kernels.cu is compiled INTO this test unit.
#define YGG_CUDA_HOST_SIM 1
#include "cuda_kernels_include.hpp"

using namespace ygg_genkeys;
using namespace ygg_genkeys::crypto;

namespace
{
std::string tohexs(const uint8_t* p, size_t n)
{
    static constexpr std::string_view d{"0123456789abcdef"};
    std::string s;
    for (size_t i = 0; i < n; ++i) {
        s += d[p[i] >> 4];
        s += d[p[i] & 15];
    }
    return s;
}
}  // namespace

TEST(Cuda, SimulatedKernelDeterministicLane0Search)
{
    ygg_genkeys::cuda::DeviceState state{};  // zero-initialised
    state.threshold = ygg_genkeys::test_vectors::kEngineThreshold;  // 12
    std::array<uint8_t, 24> base24{};
    std::memcpy(base24.data(), ygg_genkeys::test_vectors::kEngineBase24.data(), 24);

    crypto::CombTables tab;
    build_comb_tables(tab);
    ygg_launch_search(nullptr, 1, 1, &tab, base24.data(), &state);

    // first hit must equal the golden first hit of lane 0
    ASSERT_TRUE(state.hit_count >= 1);
    const auto& h = state.ring[0];
    EXPECT_TRUE(h.zero_bits == ygg_genkeys::test_vectors::kEngineHits[0].zero_bits);
    EXPECT_TRUE(tohexs(h.seed.data(), 32) == std::string(ygg_genkeys::test_vectors::kEngineHits[0].seed));
    EXPECT_TRUE(tohexs(h.pub.data(), 32) == std::string(ygg_genkeys::test_vectors::kEngineHits[0].pub));
    // generation mailbox: hit 0 is fully published (seq = 2*0+2)
    EXPECT_TRUE(h.seq == 2);
    // the seed must really be base || lane(0) || attempt
    EXPECT_TRUE(std::memcmp(h.seed.data(), ygg_genkeys::test_vectors::kEngineBase24.data(), 24) == 0);
    EXPECT_TRUE(h.seed[24] == 0);
    EXPECT_TRUE(h.seed[25] == 0);
    EXPECT_TRUE(h.seed[26] == 0);
    EXPECT_TRUE(h.seed[27] == 0);
    // attempts flush batched: the first batch immediately (so the counter
    // is alive from the first round on slow devices too), then every 256,
    // plus the bounded sim's tail flush -- the total is always the exact
    // number of attempts made (8192);
    // the batch size matters on real GPUs: 4096 batches made the host-side
    // rate invisible at ~1e2 keys/s/thread ("0 keys/s" on the first
    // RTX 3060 run)
    EXPECT_TRUE(state.attempts == 8192);
    // every ring entry satisfies the threshold
    const uint32_t n = state.hit_count < ygg_genkeys::cuda::kRingSize
                           ? state.hit_count
                           : ygg_genkeys::cuda::kRingSize;
    for (uint32_t i = 0; i < n; ++i) {
        EXPECT_TRUE(state.ring[i].zero_bits >= state.threshold);
        EXPECT_TRUE(state.ring[i].seq == 2 * i + 2);  // every record fully published
    }
}

TEST(Cuda, SimulatedSelfTestKernel)
{
    crypto::CombTables tab;
    build_comb_tables(tab);
    // one golden vector (RFC 8032 TEST 1)
    const std::string seed_hex(ygg_genkeys::test_vectors::kRfc8032[0][0]);
    const std::string pub_hex(ygg_genkeys::test_vectors::kRfc8032[0][1]);
    std::array<uint8_t, 32> seeds{}, pubs{};
    // std::size_t counter: 2 * i must reach substr() in its size_type to
    // keep bugprone-implicit-widening-of-multiplication-result quiet.
    for (std::size_t i = 0; i < 32; ++i) {
        seeds[i] = (uint8_t)strtoul(seed_hex.substr(2 * i, 2).c_str(), nullptr, 16);
        pubs[i] = (uint8_t)strtoul(pub_hex.substr(2 * i, 2).c_str(), nullptr, 16);
    }
    int mm = 0;
    EXPECT_TRUE(ygg_launch_selftest(nullptr, 1, 1, &tab, seeds.data(), pubs.data(), 1, &mm) ==
          cudaSuccess);
    EXPECT_TRUE(mm == 0);
    // a corrupted expected pub must be detected
    pubs[3] ^= 0xff;
    mm = 0;
    EXPECT_TRUE(ygg_launch_selftest(nullptr, 1, 1, &tab, seeds.data(), pubs.data(), 1, &mm) ==
          cudaSuccess);
    EXPECT_TRUE(mm == 1);

    // multi-vector harness: mirrors CudaEngine's device self-test, which
    // packs n = 3 golden vectors into two PARALLEL tightly-packed 32*n-byte
    // buffers (seeds and pubs each) and launches one thread per vector.
    // Regression guard: the original interleaved {seed,pub} struct +
    // flat 32*n memcpy shipped [seed0|pub0|seed1] to BOTH buffers and the
    // first real-GPU run failed 3/3.
    std::array<std::array<uint8_t, 32>, 3> seeds3{};
    std::array<std::array<uint8_t, 32>, 3> pubs3{};
    for (int v = 0; v < 3; ++v) {
        const std::string sh(ygg_genkeys::test_vectors::kRfc8032[v][0]);
        const std::string ph(ygg_genkeys::test_vectors::kRfc8032[v][1]);
        for (std::size_t i = 0; i < 32; ++i) {
            seeds3[v][i] =
                (uint8_t)strtoul(sh.substr(2 * i, 2).c_str(), nullptr, 16);
            pubs3[v][i] =
                (uint8_t)strtoul(ph.substr(2 * i, 2).c_str(), nullptr, 16);
        }
    }
    static_assert(sizeof(seeds3) == 3 * sizeof(seeds3[0]),
                  "self-test buffers must be packed");
    static_assert(sizeof(pubs3) == 3 * sizeof(pubs3[0]),
                  "self-test buffers must be packed");
    mm = 0;
    EXPECT_TRUE(ygg_launch_selftest(nullptr, 3, 1, &tab, seeds3.data(), pubs3.data(), 3, &mm) ==
          cudaSuccess);
    EXPECT_TRUE(mm == 0);
    // a corrupted seed of vector 2 must be caught (and only that one)
    seeds3[2][7] ^= 0xff;
    mm = 0;
    EXPECT_TRUE(ygg_launch_selftest(nullptr, 3, 1, &tab, seeds3.data(), pubs3.data(), 3, &mm) ==
          cudaSuccess);
    EXPECT_TRUE(mm == 1);
}

TEST(Cuda, SimulatedKernelThresholdFiltering)
{
    ygg_genkeys::cuda::DeviceState state{};
    state.threshold = 20;  // above anything found in 200k attempts
    std::array<uint8_t, 24> base24{};
    std::memcpy(base24.data(), ygg_genkeys::test_vectors::kEngineBase24.data(), 24);
    crypto::CombTables tab;
    build_comb_tables(tab);
    ygg_launch_search(nullptr, 1, 1, &tab, base24.data(), &state);
    EXPECT_TRUE(state.hit_count == 0);
}

#endif  // !YGG_HAVE_CUDA (host-simulation tests)

#if defined(YGG_HAVE_CUDA)
#include <atomic>
#include <chrono>
#include <string>
#include <thread>

#include "../src/engine/cuda/cuda_engine.hpp"
#include "../src/util/queue.hpp"

TEST(Cuda, RealDeviceSearch)
{
    if (not ygg_genkeys::CudaAvailable()) {
        GTEST_SKIP() << "no CUDA device visible -- skipping real-GPU checks";
    }
    std::string name;
    int sms = 0;
    ASSERT_TRUE(ygg_genkeys::CudaProbe(name, &sms));
    SUCCEED() << "device: " << name << " (" << sms << " SMs)";
    ygg_genkeys::CudaEngine engine;
    ASSERT_TRUE(engine.Ok());
    ygg_genkeys::ThreadSafeQueue<ygg_genkeys::Candidate> queue;
    std::atomic<uint32_t> threshold{10};
    ygg_genkeys::EngineParams params;
    params.seeds = ygg_genkeys::SeedSequence{};
    params.threshold = &threshold;
    params.ipv6_nice = false;
    params.gpu_blocks = 64;
    engine.Start(params, queue);
    std::this_thread::sleep_for(std::chrono::seconds(2));
    engine.Stop();
    EXPECT_TRUE(engine.Attempts() > 100000);
    int verified = 0;
    while (auto hit = queue.try_pop_front()) {
        EXPECT_TRUE(hit->zero_bits >= 10);
        const auto addr = ygg_genkeys::AddrForKey(hit->public_key);
        EXPECT_TRUE(addr.bytes[1] == hit->zero_bits);
        ++verified;
    }
    SUCCEED() << "gpu hits verified: " << verified;
    EXPECT_TRUE(verified > 0);
}
#endif  // YGG_HAVE_CUDA
