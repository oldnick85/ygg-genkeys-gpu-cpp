/// \file
/// \brief Field arithmetic against a simple oracle + properties.
#include <gtest/gtest.h>

#include <array>
#include <cstring>

#include "core/fe25519.hpp"
#include "fe_oracle.hpp"

using namespace ygg_genkeys::crypto;
using ygg_genkeys::test::Oracle256;

namespace
{
[[maybe_unused]] Oracle256 o_from_fe(const Fe25519& f)
{
    std::array<uint8_t, 32> b{};
    fe_to_bytes(f, b);
    return ygg_genkeys::test::o_from_bytes(b);
}
Fe25519 fe_from_u64(uint64_t v)
{
    std::array<uint8_t, 32> b{};
    for (int i = 0; i < 8; ++i) b[i] = (uint8_t)(v >> (8 * i));
    return fe_from_bytes(b);
}
bool same(const Fe25519& got, const Oracle256& want)
{
    std::array<uint8_t, 32> gb{}, wb{};
    fe_to_bytes(got, gb);
    ygg_genkeys::test::o_to_bytes(want, wb);
    return memcmp(gb.data(), wb.data(), 32) == 0;
}
// SplitMix64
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
    for (int i = 0; i < 32; ++i) b[i] = (uint8_t)(next_u64() >> 32);
    b[31] &= 0x7f;
}
}  // namespace

TEST(Fe25519, FeSmallValueArithmetic)
{
    std::array<uint8_t, 32> five{}, three{};
    five[0] = 5;
    three[0] = 3;
    const Oracle256 o5 = ygg_genkeys::test::o_from_bytes(five);
    const Oracle256 o3 = ygg_genkeys::test::o_from_bytes(three);
    EXPECT_TRUE(same(fe_add(fe_from_u64(5), fe_from_u64(3)),
               ygg_genkeys::test::o_mod_p(ygg_genkeys::test::o_add(o5, o3))));
    EXPECT_TRUE(same(fe_sub(fe_from_u64(5), fe_from_u64(3)),
               ygg_genkeys::test::o_mod_p(ygg_genkeys::test::o_add(
                   o5, ygg_genkeys::test::o_sub(ygg_genkeys::test::o_p(), o3)))));
    EXPECT_TRUE(same(fe_mul(fe_from_u64(5), fe_from_u64(3)),
               ygg_genkeys::test::o_mulmod(o5, o3)));
}

TEST(Fe25519, FeAddSubMulSqVsOracleFuzz)
{
    for (int iter = 0; iter < 400; ++iter) {
        std::array<uint8_t, 32> ab{}, bb{};
        random_below_2p255(ab);
        random_below_2p255(bb);
        const Fe25519 a = fe_from_bytes(ab);
        const Fe25519 b = fe_from_bytes(bb);
        const Oracle256 A = ygg_genkeys::test::o_from_bytes(ab);
        const Oracle256 B = ygg_genkeys::test::o_from_bytes(bb);
        EXPECT_TRUE(same(fe_add(a, b), ygg_genkeys::test::o_mod_p(ygg_genkeys::test::o_add(A, B))));
        EXPECT_TRUE(same(fe_sub(a, b),
                   ygg_genkeys::test::o_mod_p(ygg_genkeys::test::o_add(
                       A, ygg_genkeys::test::o_sub(ygg_genkeys::test::o_p(), B)))));
        EXPECT_TRUE(same(fe_mul(a, b), ygg_genkeys::test::o_mulmod(A, B)));
        EXPECT_TRUE(same(fe_sq(a), ygg_genkeys::test::o_mulmod(A, A)));
        // a * a^-1 == 1
        std::array<uint8_t, 32> one{};
        fe_to_bytes(fe_mul(a, fe_invert(a)), one);
        EXPECT_TRUE(one[0] == 1);
        for (int i = 1; i < 32; ++i) EXPECT_TRUE(one[i] == 0);
        // a + (-a) == 0
        std::array<uint8_t, 32> z{};
        fe_to_bytes(fe_add(a, fe_neg(a)), z);
        for (int i = 0; i < 32; ++i) EXPECT_TRUE(z[i] == 0);
    }
}

TEST(Fe25519, FeAlgebraicPropertiesFuzz)
{
    for (int iter = 0; iter < 60; ++iter) {
        std::array<uint8_t, 32> ab{}, bb{}, cb{};
        random_below_2p255(ab);
        random_below_2p255(bb);
        random_below_2p255(cb);
        const Fe25519 a = fe_from_bytes(ab);
        const Fe25519 b = fe_from_bytes(bb);
        const Fe25519 c = fe_from_bytes(cb);
        // commutativity / associativity
        EXPECT_TRUE(fe_eq(fe_mul(a, b), fe_mul(b, a)));
        EXPECT_TRUE(fe_eq(fe_add(fe_add(a, b), c), fe_add(a, fe_add(b, c))));
        // distributivity: a*(b+c) == a*b + a*c
        EXPECT_TRUE(fe_eq(fe_mul(a, fe_add(b, c)),
                    fe_add(fe_mul(a, b), fe_mul(a, c))));
        // subtraction round trip: (a - b) + b == a
        EXPECT_TRUE(fe_eq(fe_add(fe_sub(a, b), b), a));
        // negation: -(-a) == a
        EXPECT_TRUE(fe_eq(fe_neg(fe_neg(a)), a));
    }
}

TEST(Fe25519, FeBoundaryValues)
{
    const Fe25519 one = fe_one();
    const Fe25519 zero = fe_zero();
    EXPECT_TRUE(fe_is_zero(zero));
    EXPECT_TRUE(not fe_is_zero(one));
    EXPECT_TRUE(fe_eq(fe_mul(zero, one), zero));
    // p - 1 + 1 == 0
    const Fe25519 pm1 = fe_sub(zero, fe_one());
    std::array<uint8_t, 32> pmb{};
    fe_to_bytes(pm1, pmb);
    EXPECT_TRUE(pmb[0] == 0xec);
    EXPECT_TRUE(pmb[1] == 0xff);
    EXPECT_TRUE(pmb[31] == 0x7f);
    std::array<uint8_t, 32> sum{};
    fe_to_bytes(fe_add(pm1, one), sum);
    for (int i = 0; i < 32; ++i) EXPECT_TRUE(sum[i] == 0);
    // 2*(p-1) == p-2
    const Fe25519 two = fe_add(one, one);
    EXPECT_TRUE(fe_eq(fe_mul(pm1, two), fe_sub(pm1, one)));
}

TEST(Fe25519, FePackUnpackRoundTripAndCanonicality)
{
    for (int iter = 0; iter < 200; ++iter) {
        std::array<uint8_t, 32> ab{};
        random_below_2p255(ab);
        const Fe25519 a = fe_from_bytes(ab);
        std::array<uint8_t, 32> out{}, out2{};
        fe_to_bytes(a, out);
        const Fe25519 b = fe_from_bytes(out);
        fe_to_bytes(b, out2);
        EXPECT_TRUE(memcmp(out.data(), out2.data(), 32) == 0);
        EXPECT_TRUE(fe_eq(a, b));
        EXPECT_TRUE(fe_parity(a) == (uint32_t)(out[0] & 1));
    }
}

TEST(Fe25519, FeFermatLittleTheorem)
{
    for (int iter = 0; iter < 3; ++iter) {
        std::array<uint8_t, 32> ab{};
        random_below_2p255(ab);
        const Fe25519 a = fe_from_bytes(ab);
        // a^(p-1) = (a^(p-2)) * a  == 1  (for a != 0)
        const Fe25519 inv = fe_invert(a);
        std::array<uint8_t, 32> one{};
        fe_to_bytes(fe_mul(inv, a), one);
        EXPECT_TRUE(one[0] == 1);
        for (int i = 1; i < 32; ++i) EXPECT_TRUE(one[i] == 0);
    }
}

TEST(Fe25519, FeInvertBatchMatchesSingle)
{
    // Montgomery batch inversion must agree with per-element fe_invert,
    // including the edge sizes n = 1 and 2 and the full batch of 16
    // (the size the engines use).
    constexpr std::array<int, 3> kSizes{1, 2, 16};
    for (const int n : kSizes) {
        std::array<Fe25519, 16> zs{}, pre{}, ref{};
        for (int i = 0; i < n; ++i) {
            std::array<uint8_t, 32> b{};
            random_below_2p255(b);
            b[0] |= 0x01u;  // keep the element nonzero
            zs[i] = fe_from_bytes(b);
            ref[i] = fe_invert(zs[i]);
        }
        fe_invert_batch(zs.data(), pre.data(), n);
        for (int i = 0; i < n; ++i) {
            EXPECT_TRUE(same(zs[i], o_from_fe(ref[i])));
        }
    }
}
