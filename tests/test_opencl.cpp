/// \file
/// \brief OpenCL backend tests.
///
/// 1. "Kernel simulation" -- opencl_kernels.cl compiled as host C++ (the
///    opencl_host_sim.hpp prelude) runs the exact kernel body single-threaded
///    and is checked against the deterministic golden search vectors -- the
///    same first hits the CUDA simulation and the CPU engine produce. This
///    validates the whole .cl translation (seeding, comb, batch inversion,
///    hit policy, ring bookkeeping, attempts accounting) on machines without
///    any OpenCL runtime.
///
/// 2. "Crypto cross-fuzzing" -- every .cl primitive (field arithmetic,
///    inversion ladders, batch inversion, SHA-512, keygen, encoding) is
///    fuzzed bit for bit against the oracle-verified C++ core, and the .cl
///    limb/round constants are cross-checked against the core's tables.
///
/// 3. Real-device tests -- run when an OpenCL device is visible (and the
///    project was built with -Denable_opencl=true); skipped otherwise.
#include <gtest/gtest.h>

#include <array>
#include <cstring>
#include <string>

#include "opencl_kernels_include.hpp"

#include "../src/core/ed25519.hpp"
#include "../src/core/sha512.hpp"
#include "../src/core/ygg_address.hpp"
#include "../src/engine/opencl/opencl_state.hpp"
#include "vectors_gen.hpp"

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

// SplitMix64 -- the deterministic generator of the sibling test files.
uint64_t sm = 0x9E3779B97F4A7C15ull;
uint64_t next_u64()
{
    uint64_t z = (sm += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

void random_below_2p255(std::array<uint8_t, 32>& b)
{
    for (int i = 0; i < 32; ++i) {
        b[i] = (uint8_t)(next_u64() >> 32);
    }
    b[31] &= 0x7fu;
}

// ocl <-> core field converters (both are 10-limb 26/25-bit arrays).
Fe25519 to_core(const ocl::fe25519& f)
{
    Fe25519 r{};
    for (int i = 0; i < 10; ++i) {
        r.t[i] = f.t[i];
    }
    return r;
}

// The flat kernel view of the host comb tables (same memory, same layout).
const ocl::ge_precomp* kernel_tables(const CombTables& tab)
{
    return reinterpret_cast<const ocl::ge_precomp*>(&tab.w);
}

bool limbs_equal(const ocl::fe25519& a, const Fe25519& b)
{
    for (int i = 0; i < 10; ++i) {
        if (a.t[i] != b.t[i]) {
            return false;
        }
    }
    return true;
}

}  // namespace

// Layout pin: the .cl structs and the host DeviceState mirror must overlay
// field for field (the engine memcpys whole records between them).
static_assert(sizeof(ocl::ge_precomp) == sizeof(crypto::GePrecomp),
              "comb entry layout mismatch");
static_assert(sizeof(ocl::ocl_hitrecord) == sizeof(opencl::HitRecord),
              "hit record layout mismatch");
static_assert(sizeof(ocl::ocl_device_state) == sizeof(opencl::DeviceState),
              "device state layout mismatch");
static_assert(offsetof(ocl::ocl_device_state, attempts) ==
                  offsetof(opencl::DeviceState, attempts),
              "attempts offset mismatch");
static_assert(offsetof(ocl::ocl_device_state, ring) ==
                  offsetof(opencl::DeviceState, ring),
              "ring offset mismatch");

TEST(Opencl, KernelConstantsMatchTheCore)
{
    for (int i = 0; i < 10; ++i) {
        EXPECT_TRUE(ocl::ycl_p[i] == crypto::kP[i]);
        EXPECT_TRUE(ocl::ycl_two_p[i] == crypto::kTwoP[i]);
    }
    for (int i = 0; i < 8; ++i) {
        EXPECT_TRUE(ocl::ycl_iv[i] == crypto::kIv[i]);
    }
    for (int i = 0; i < 80; ++i) {
        EXPECT_TRUE(ocl::ycl_kk[i] == crypto::kK[i]);
    }
}

TEST(Opencl, SimulatedKernelDeterministicLane0Search)
{
    ocl::ocl_device_state state{};  // zero-initialised
    state.threshold = ygg_genkeys::test_vectors::kEngineThreshold;  // 12
    std::array<uint8_t, 24> base24{};
    std::memcpy(base24.data(), ygg_genkeys::test_vectors::kEngineBase24.data(),
                24);

    crypto::CombTables tab;
    build_comb_tables(tab);
    ocl::search_kernel(kernel_tables(tab), base24.data(), &state);

    // first hit must equal the golden first hit of lane 0 -- the same
    // vector the CUDA simulation and the CPU engine produce
    ASSERT_TRUE(state.hit_count >= 1);
    const auto& h = state.ring[0];
    EXPECT_TRUE(h.zero_bits ==
                ygg_genkeys::test_vectors::kEngineHits[0].zero_bits);
    EXPECT_TRUE(tohexs(h.seed, 32) ==
                std::string(ygg_genkeys::test_vectors::kEngineHits[0].seed));
    EXPECT_TRUE(tohexs(h.pub, 32) ==
                std::string(ygg_genkeys::test_vectors::kEngineHits[0].pub));
    // generation mailbox: hit 0 is fully published (seq = 2*0+2)
    EXPECT_TRUE(h.seq == 2);
    // the seed must really be base || lane(0) || attempt
    EXPECT_TRUE(std::memcmp(h.seed,
                            ygg_genkeys::test_vectors::kEngineBase24.data(),
                            24) == 0);
    EXPECT_TRUE(h.seed[24] == 0);
    EXPECT_TRUE(h.seed[25] == 0);
    EXPECT_TRUE(h.seed[26] == 0);
    EXPECT_TRUE(h.seed[27] == 0);
    // attempts flush batched: the first batch immediately (so the counter
    // is alive from the first round on slow devices too), then every 256,
    // plus the bounded sim's tail flush -- the total is always the exact
    // number of attempts made (8192)
    EXPECT_TRUE(state.attempts == 8192);
    // every ring entry satisfies the threshold and is fully published
    const uint32_t n = state.hit_count < opencl::kRingSize
                           ? state.hit_count
                           : opencl::kRingSize;
    for (uint32_t i = 0; i < n; ++i) {
        EXPECT_TRUE(state.ring[i].zero_bits >= state.threshold);
        EXPECT_TRUE(state.ring[i].seq == 2 * i + 2);
    }
}

TEST(Opencl, SimulatedSelfTestKernel)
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
        seeds[i] =
            (uint8_t)strtoul(seed_hex.substr(2 * i, 2).c_str(), nullptr, 16);
        pubs[i] = (uint8_t)strtoul(pub_hex.substr(2 * i, 2).c_str(), nullptr, 16);
    }
    int mm = 0;
    ocl::selftest_kernel(kernel_tables(tab), seeds.data(), pubs.data(), 1, &mm);
    EXPECT_TRUE(mm == 0);
    // a corrupted expected pub must be detected
    pubs[3] ^= 0xff;
    mm = 0;
    ocl::selftest_kernel(kernel_tables(tab), seeds.data(), pubs.data(), 1, &mm);
    EXPECT_TRUE(mm == 1);

    // multi-vector harness: mirrors OpenclEngine's device self-test, which
    // packs n = 3 golden vectors into two PARALLEL tightly-packed 32*n-byte
    // buffers (seeds and pubs each) and launches one work-item per vector.
    // (Regression guard inherited from the CUDA backend: an interleaved
    // {seed,pub} struct uploaded as one flat buffer corrupted BOTH device
    // buffers and failed the first real-GPU run 3/3.)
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
    // The simulated grid runs one work-item per call: sweep sim_global_id
    // over the vectors (the CUDA twin does the same with its host-sim
    // launcher loop).
    auto run_selftest = [&](const uint8_t* s, const uint8_t* p, int nv) {
        for (int i = 0; i < nv; ++i) {
            ocl_sim::sim_global_id = (std::size_t)i;
            ocl::selftest_kernel(kernel_tables(tab), s, p, nv, &mm);
        }
        ocl_sim::sim_global_id = 0;
    };
    mm = 0;
    run_selftest((const uint8_t*)seeds3.data(), (const uint8_t*)pubs3.data(),
                 3);
    EXPECT_TRUE(mm == 0);
    // a corrupted seed of vector 2 must be caught (and only that one)
    seeds3[2][7] ^= 0xff;
    mm = 0;
    run_selftest((const uint8_t*)seeds3.data(), (const uint8_t*)pubs3.data(),
                 3);
    EXPECT_TRUE(mm == 1);
}

TEST(Opencl, SimulatedKernelThresholdFiltering)
{
    ocl::ocl_device_state state{};
    state.threshold = 20;  // above anything found in the bounded sim run
    std::array<uint8_t, 24> base24{};
    std::memcpy(base24.data(), ygg_genkeys::test_vectors::kEngineBase24.data(),
                24);
    crypto::CombTables tab;
    build_comb_tables(tab);
    ocl::search_kernel(kernel_tables(tab), base24.data(), &state);
    EXPECT_TRUE(state.hit_count == 0);
}

TEST(Opencl, KernelCryptoMatchesCore)
{
    // (a) field arithmetic: add/sub/mul/sq limb-for-limb against the core
    for (int iter = 0; iter < 60; ++iter) {
        std::array<uint8_t, 32> ba{}, bb{};
        random_below_2p255(ba);
        random_below_2p255(bb);
        const ocl::fe25519 a = ocl::fe_from_bytes(ba.data());
        const ocl::fe25519 b = ocl::fe_from_bytes(bb.data());
        const Fe25519 A = fe_from_bytes(ba);
        const Fe25519 B = fe_from_bytes(bb);
        EXPECT_TRUE(limbs_equal(a, A));
        EXPECT_TRUE(limbs_equal(b, B));
        EXPECT_TRUE(limbs_equal(ocl::fe_add(a, b), fe_add(A, B)));
        EXPECT_TRUE(limbs_equal(ocl::fe_sub(a, b), fe_sub(A, B)));
        EXPECT_TRUE(limbs_equal(ocl::fe_mul(a, b), fe_mul(A, B)));
        EXPECT_TRUE(limbs_equal(ocl::fe_sq(a), fe_sq(A)));
        // byte round-trip: canonical to_bytes of the canonical inputs
        std::array<uint8_t, 32> ob{}, cb{};
        ocl::fe_to_bytes(a, ob.data());
        fe_to_bytes(A, cb);
        EXPECT_TRUE(ob == cb);
    }
    // (b) inversion ladder (checked via the core's oracle-verified invert)
    for (int iter = 0; iter < 15; ++iter) {
        std::array<uint8_t, 32> bz{};
        random_below_2p255(bz);
        bz[0] |= 0x01u;  // nonzero
        const ocl::fe25519 z = ocl::fe_from_bytes(bz.data());
        const Fe25519 Z = fe_from_bytes(bz);
        EXPECT_TRUE(limbs_equal(ocl::fe_invert(z), fe_invert(Z)));
        // z * z^-1 == 1 as a FIELD element (fe_eq canonicalises both sides;
        // the raw limbs of a product are not canonical)
        EXPECT_TRUE(fe_eq(to_core(ocl::fe_mul(z, ocl::fe_invert(z))),
                          fe_one()));
    }
    // (c) Montgomery batch inversion over a full keygen batch
    for (int iter = 0; iter < 5; ++iter) {
        std::array<ocl::fe25519, 16> zs{}, pre{};
        std::array<Fe25519, 16> ZS{}, PRE{};
        for (int j = 0; j < 16; ++j) {
            std::array<uint8_t, 32> bz{};
            random_below_2p255(bz);
            bz[0] |= 0x01u;  // batch precondition: nonzero inputs
            zs[j] = ocl::fe_from_bytes(bz.data());
            ZS[j] = fe_from_bytes(bz);
        }
        ocl::fe_invert_batch(zs.data(), pre.data(), 16);
        fe_invert_batch(ZS.data(), PRE.data(), 16);
        for (int j = 0; j < 16; ++j) {
            EXPECT_TRUE(limbs_equal(zs[j], ZS[j]));
        }
    }
    // (d) SHA-512 of 32-byte messages against the streaming core
    for (int iter = 0; iter < 20; ++iter) {
        std::array<uint8_t, 32> msg{};
        for (int i = 0; i < 32; ++i) {
            msg[i] = (uint8_t)(next_u64() >> 32);
        }
        std::array<uint8_t, 64> oh{}, ch{};
        ocl::sha512_32(msg.data(), oh.data());
        crypto::sha512(msg.data(), 32, ch);
        EXPECT_TRUE(oh == ch);
    }
    // (e) end-to-end keygen: the .cl comb path vs the core comb path
    crypto::CombTables tab;
    build_comb_tables(tab);
    for (int iter = 0; iter < 12; ++iter) {
        std::array<uint8_t, 32> seed{};
        for (int i = 0; i < 32; ++i) {
            seed[i] = (uint8_t)(next_u64() >> 32);
        }
        std::array<uint8_t, 32> opub{}, cpub{};
        ocl::ed25519_pub(opub.data(), seed.data(), kernel_tables(tab));
        crypto::ed25519_pub(cpub, seed, tab);
        EXPECT_TRUE(opub == cpub);
    }
    // (f) leading zero bits: random pubs vs the core counter
    for (int iter = 0; iter < 10; ++iter) {
        std::array<uint8_t, 32> pub{};
        for (int i = 0; i < 32; ++i) {
            pub[i] = (uint8_t)(next_u64() >> 32);
        }
        EXPECT_TRUE(ocl::leading_zero_bits(pub.data()) ==
                    crypto::leading_zero_bits(pub));
    }
}

#if defined(YGG_HAVE_OPENCL)
#include <atomic>
#include <chrono>
#include <thread>

#include "../src/engine/opencl/opencl_engine.hpp"
#include "../src/util/queue.hpp"

TEST(Opencl, RealDeviceSearch)
{
    if (not ygg_genkeys::OpenclAvailable()) {
        GTEST_SKIP() << "no OpenCL device visible -- skipping real-device checks";
    }
    std::string name;
    uint32_t cus = 0;
    ASSERT_TRUE(ygg_genkeys::OpenclProbe(name, &cus));
    SUCCEED() << "device: " << name << " (" << cus << " compute units)";
    ygg_genkeys::OpenclEngine engine;
    // The reason travels with the failure: the engine stores every init
    // error (no platform, context failure, the driver's clBuildProgram
    // log, a failed device self-test) and echoes it to stderr; streaming
    // it here puts it into the gtest failure record as well. The EXPECT
    // below pins the invariant itself -- an init failure with an EMPTY
    // Error() is a bug (a constructor path that aborts without set_error;
    // one shipped once and silently failed the first real-GPU run), and
    // the assertion message alone would not distinguish "no reason
    // recorded" from "reason empty-string".
    EXPECT_TRUE(engine.Ok() or not engine.Error().empty())
        << "OpenCL engine init failed WITHOUT recording a reason "
           "(silent init path -- engine bug)";
    ASSERT_TRUE(engine.Ok()) << "OpenCL engine init failed: " << engine.Error();
    ygg_genkeys::ThreadSafeQueue<ygg_genkeys::Candidate> queue;
    std::atomic<uint32_t> threshold{10};
    ygg_genkeys::EngineParams params;
    params.seeds = ygg_genkeys::SeedSequence{};
    params.threshold = &threshold;
    params.ipv6_nice = false;
    params.gpu_blocks = 0;
    engine.Start(params, queue);
    std::this_thread::sleep_for(std::chrono::seconds(2));
    engine.Stop();
    EXPECT_TRUE(engine.Attempts() > 1000);
    int verified = 0;
    while (auto hit = queue.try_pop_front()) {
        EXPECT_TRUE(hit->zero_bits >= 10);
        const auto addr = ygg_genkeys::AddrForKey(hit->public_key);
        EXPECT_TRUE(addr.bytes[1] == hit->zero_bits);
        ++verified;
    }
    SUCCEED() << "opencl hits verified: " << verified;
    EXPECT_TRUE(verified > 0);
}
#endif  // YGG_HAVE_OPENCL
