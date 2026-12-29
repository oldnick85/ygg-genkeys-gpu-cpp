/// \file
/// \brief ed25519 seed -> public key against all golden vectors.
#include <gtest/gtest.h>

#include <array>
#include <cstring>
#include <string>

#include "core/ed25519.hpp"
#include "vectors_gen.hpp"

using namespace ygg_genkeys::crypto;

namespace
{
std::string pub_hex(const std::array<uint8_t, 32>& seed, const CombTables& tab)
{
    std::array<uint8_t, 32> pub{};
    ed25519_pub(pub, seed, tab);
    static constexpr std::string_view d{"0123456789abcdef"};
    std::string s;
    for (int i = 0; i < 32; ++i) {
        s += d[pub[i] >> 4];
        s += d[pub[i] & 15];
    }
    return s;
}
std::string str(const std::string_view sv) { return std::string(sv); }
}  // namespace

TEST(Ed25519, KeygenFullVectorSet)
{
    CombTables tab;
    build_comb_tables(tab);
    int checked = 0;
    for (const auto& v : ygg_genkeys::test_vectors::kKeyAddr) {
        const std::string seedhex = str(v.seed);
        std::array<uint8_t, 32> seed{};
        for (std::size_t i = 0; i < 32; ++i) {
            seed[i] = (uint8_t)strtoul(seedhex.substr(2 * i, 2).c_str(),
                                        nullptr, 16);
        }
        EXPECT_TRUE(pub_hex(seed, tab) == str(v.pub));
        ++checked;
    }
    EXPECT_TRUE(checked >= 25);
}

TEST(Ed25519, KeygenRFC8032Vectors)
{
    CombTables tab;
    build_comb_tables(tab);
    for (const auto& v : ygg_genkeys::test_vectors::kRfc8032) {
        const std::string seedhex = str(v[0]);
        std::array<uint8_t, 32> seed{};
        for (std::size_t i = 0; i < 32; ++i) {
            seed[i] = (uint8_t)strtoul(seedhex.substr(2 * i, 2).c_str(),
                                        nullptr, 16);
        }
        EXPECT_TRUE(pub_hex(seed, tab) == str(v[1]));
    }
}

TEST(Ed25519, ClampScalar)
{
    std::array<uint8_t, 36> s{};
    for (int i = 0; i < 32; ++i) s[i] = 0xff;
    clamp_scalar(s);
    EXPECT_TRUE((s[0] & 7) == 0);
    EXPECT_TRUE((s[31] & 0x80) == 0);
    EXPECT_TRUE((s[31] & 0x40) == 0x40);
}

TEST(Ed25519, KeygenDeterminismAndKeySpaceSanity)
{
    CombTables tab;
    build_comb_tables(tab);
    std::array<uint8_t, 32> seed{};
    for (int i = 0; i < 32; ++i) seed[i] = (uint8_t)(i * 7);
    std::array<uint8_t, 32> p1{}, p2{};
    ed25519_pub(p1, seed, tab);
    ed25519_pub(p2, seed, tab);
    // deterministic
    EXPECT_TRUE(memcmp(p1.data(), p2.data(), 32) == 0);
    // neighbouring seeds give unrelated keys (no structural leakage)
    seed[0] ^= 1;
    ed25519_pub(p2, seed, tab);
    EXPECT_TRUE(memcmp(p1.data(), p2.data(), 32) != 0);
}

TEST(Ed25519, KeygenBatchMatchesSingle)
{
    CombTables tab;
    build_comb_tables(tab);
    // The batched keygen (one Montgomery batch inversion for the whole
    // batch) must be bit-identical to the single-key path, including the
    // partial tail n < kKeygenBatch that bounded runs finish with.
    constexpr int kBatch = kKeygenBatch;
    std::array<std::array<uint8_t, 32>, kBatch> seeds{};
    for (int j = 0; j < kBatch; ++j) {
        seeds[j].fill((uint8_t)(j * 17 + 1));
        seeds[j][31] = (uint8_t)j;
    }
    std::array<std::array<uint8_t, 32>, kBatch> pubs{};
    constexpr std::array<int, 3> kSizes{kBatch, kBatch - 1, 1};
    for (const int n : kSizes) {
        ed25519_pub_batch(pubs.data(), seeds.data(), n, tab);
        for (int j = 0; j < n; ++j) {
            std::array<uint8_t, 32> single{};
            ed25519_pub(single, seeds[j], tab);
            EXPECT_TRUE(memcmp(pubs[j].data(), single.data(), 32) == 0);
        }
    }
}
