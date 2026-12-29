/// \file
/// \brief Group arithmetic: constants, identities, doubling, scalarmult
/// spot checks, on-curve validation.
#include <gtest/gtest.h>

#include <array>
#include <cstring>
#include <string>

#include "core/ge25519.hpp"
#include "vectors_gen.hpp"

using namespace ygg_genkeys::crypto;

namespace
{
std::string encode_hex(const Ge25519& p)
{
    std::array<uint8_t, 32> out{};
    ge_encode(out, p);
    static constexpr std::string_view d{"0123456789abcdef"};
    std::string s;
    for (int i = 0; i < 32; ++i) {
        s += d[out[i] >> 4];
        s += d[out[i] & 15];
    }
    return s;
}
bool feq(const Fe25519& a, const Fe25519& b) { return fe_eq(a, b); }
}  // namespace

TEST(Ge25519, BasePointConstantsAreCanonicalAndOnCurve)
{
    const Ge25519 B = ge_base();
    EXPECT_TRUE(ge_on_curve(B));
    // T = X*Y/Z consistency
    EXPECT_TRUE(feq(fe_mul(B.T, B.Z), fe_mul(B.X, B.Y)));
    // Bx/By match the generated constants (little-endian hex)
    std::array<uint8_t, 32> xb{}, yb{};
    fe_to_bytes(B.X, xb);
    fe_to_bytes(B.Y, yb);
    {
        const std::string bxh(ygg_genkeys::test_vectors::kBx);
        const std::string byh(ygg_genkeys::test_vectors::kBy);
        for (std::size_t i = 0; i < 32; ++i) {
            const int want_x =
                (int)strtoul(bxh.substr(2 * i, 2).c_str(), nullptr, 16);
            const int want_y =
                (int)strtoul(byh.substr(2 * i, 2).c_str(), nullptr, 16);
            EXPECT_TRUE(xb[i] == want_x);
            EXPECT_TRUE(yb[i] == want_y);
        }
    }
    // encoded form of B is the well-known 0x58,0x66...,0x66
    std::array<uint8_t, 32> enc{};
    ge_encode(enc, B);
    EXPECT_TRUE(enc[0] == 0x58);
    for (int i = 1; i < 31; ++i) { EXPECT_TRUE(enc[i] == 0x66); }
    EXPECT_TRUE((enc[31] & 0x7f) == 0x66);
}

TEST(Ge25519, IdentityArithmetic)
{
    const Ge25519 id = ge_identity();
    const Ge25519 B = ge_base();
    EXPECT_TRUE(ge_on_curve(id));
    const Ge25519 sum = ge_add(B, id);
    // projective coordinates may differ by a scalar: compare affine encodings
    EXPECT_TRUE(encode_hex(sum) == encode_hex(B));
    // B + (-B) == identity
    Ge25519 nB = B;
    nB.X = fe_neg(B.X);
    nB.T = fe_neg(B.T);
    const Ge25519 zero = ge_add(B, nB);
    std::array<uint8_t, 32> enc{};
    ge_encode(enc, zero);
    // identity encodes as y=1: 0x01 followed by zeros
    EXPECT_TRUE(enc[0] == 0x01);
    for (int i = 1; i < 32; ++i) EXPECT_TRUE(enc[i] == 0);
}

TEST(Ge25519, DoublingAndSmallMultiplesMatchTheGeneratedVectors)
{
    CombTables tab;
    build_comb_tables(tab);
    static constexpr std::array<unsigned, 16> ns{1,  2,  3,   4,    5,   7,  15,
                                                 16, 17, 63,  64,   255, 256, 1023,
                                                 1024, 4096};
    for (size_t idx = 0; idx < ns.size(); ++idx) {
        std::array<uint8_t, 36> s36{};
        s36[0] = (uint8_t)(ns[idx] & 0xff);
        s36[1] = (uint8_t)(ns[idx] >> 8);
        s36[2] = (uint8_t)(ns[idx] >> 16);
        const Ge25519 R = ge_scalarmult_base(s36, tab);
        EXPECT_TRUE(ge_on_curve(R));
        EXPECT_TRUE(encode_hex(R) ==
              std::string(ygg_genkeys::test_vectors::kSmallMultiples[idx]));
    }
    // explicit doubling: 2B = B + B
    const Ge25519 B = ge_base();
    const Ge25519 B2 = ge_add(B, B);
    EXPECT_TRUE(encode_hex(B2) == std::string(ygg_genkeys::test_vectors::kSmallMultiples[1]));
    // 3B = 2B + B
    const Ge25519 B3 = ge_add(B2, B);
    EXPECT_TRUE(encode_hex(B3) == std::string(ygg_genkeys::test_vectors::kSmallMultiples[2]));
}

TEST(Ge25519, CombTableRowsAreConsistent)
{
    CombTables tab;
    build_comb_tables(tab);
    // Convert an entry back to extended coordinates: identity + entry
    // (ge_madd against the identity accumulator reproduces the affine
    // point in projective form).
    const auto entry = [](const GePrecomp& q) {
        return ge_madd(ge_identity(), q);
    };
    for (int k = 0; k < 32; k += 7) {
        // row 0 is the identity: (y+x, y-x, 2dxy) == (1, 1, 0)
        EXPECT_TRUE(feq(tab.w[k][0].yplusx, fe_one()));
        EXPECT_TRUE(feq(tab.w[k][0].yminusx, fe_one()));
        EXPECT_TRUE(feq(tab.w[k][0].xy2d, fe_zero()));
        EXPECT_TRUE(ge_on_curve(entry(tab.w[k][0])));
        // row progression: w[k][2] == w[k][1] + w[k][1] in affine coords
        const Ge25519 e1 = entry(tab.w[k][1]);
        const Ge25519 e2 = entry(tab.w[k][2]);
        const Ge25519 dbl = ge_add(e1, e1);
        EXPECT_TRUE(feq(fe_mul(dbl.X, e2.Z), fe_mul(e2.X, dbl.Z)));
        EXPECT_TRUE(feq(fe_mul(dbl.Y, e2.Z), fe_mul(e2.Y, dbl.Z)));
        // window advance: w[k+1][1] == 256 * w[k][1]
        if (k + 1 < 32) {
            Ge25519 m = e1;
            for (int i = 0; i < 8; ++i) m = ge_add(m, m);
            const Ge25519 e1next = entry(tab.w[k + 1][1]);
            EXPECT_TRUE(feq(fe_mul(m.X, e1next.Z), fe_mul(e1next.X, m.Z)));
            EXPECT_TRUE(feq(fe_mul(m.Y, e1next.Z), fe_mul(e1next.Y, m.Z)));
        }
        // ge_madd == ge_add when chained onto a running accumulator: the
        // first three entries of window k
        Ge25519 acc = ge_identity();
        Ge25519 ref = ge_identity();
        for (int v = 1; v <= 3; ++v) {
            acc = ge_madd(acc, tab.w[k][v]);
            ref = ge_add(ref, entry(tab.w[k][v]));
            EXPECT_TRUE(feq(fe_mul(acc.X, ref.Z), fe_mul(ref.X, acc.Z)));
            EXPECT_TRUE(feq(fe_mul(acc.Y, ref.Z), fe_mul(ref.Y, acc.Z)));
        }
    }
}

TEST(Ge25519, ScalarmultHighBitAndWindowCoverage)
{
    CombTables tab;
    build_comb_tables(tab);
    // scalar 0xFFFFFFFF... exercises top windows
    std::array<uint8_t, 36> s36{};
    for (int i = 0; i < 36; ++i) s36[i] = 0xff;
    const Ge25519 R = ge_scalarmult_base(s36, tab);
    EXPECT_TRUE(ge_on_curve(R));
    // 2^254 (bit 254 set): encodes and stays on curve
    std::array<uint8_t, 36> s2{};
    s2[31] = 0x40;  // bit 254
    const Ge25519 R2 = ge_scalarmult_base(s2, tab);
    EXPECT_TRUE(ge_on_curve(R2));
}
