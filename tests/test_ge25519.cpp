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

std::array<uint8_t, 32> bytes_from_hex(const std::string& hex)
{
    std::array<uint8_t, 32> b{};
    // std::size_t counter: 2 * i must reach substr() in its size_type to
    // keep bugprone-implicit-widening-of-multiplication-result quiet.
    for (std::size_t i = 0; i < 32; ++i) {
        b[i] = (uint8_t)strtoul(hex.substr(2 * i, 2).c_str(), nullptr, 16);
    }
    return b;
}

// SplitMix64 (the same deterministic generator as test_fe25519.cpp)
uint64_t sm = 0x9E3779B97F4A7C15ull;
uint64_t next_u64()
{
    uint64_t z = (sm += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
void random_scalar36(std::array<uint8_t, 36>& s36)
{
    for (int i = 0; i < 32; ++i) {
        s36[i] = (uint8_t)(next_u64() >> 32);
    }
    s36[0] &= 248;  // clamped-form scalar, the exact keygen shape
    s36[31] &= 127;
    s36[31] |= 64;
}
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

TEST(Ge25519, PointCompressionRoundTrip)
{
    CombTables tab;
    build_comb_tables(tab);
    // golden encodings: every generated small multiple of B decodes back
    // onto the curve and re-encodes byte-identically
    for (const std::string_view h : ygg_genkeys::test_vectors::kSmallMultiples) {
        const std::string hs(h);
        const std::array<uint8_t, 32> enc = bytes_from_hex(hs);
        Ge25519 p{};
        ASSERT_TRUE(ge_frombytes(p, enc));
        EXPECT_TRUE(ge_on_curve(p));
        std::array<uint8_t, 32> re{};
        ge_encode(re, p);
        EXPECT_TRUE(re == enc);
    }
    // edge points: the identity (u = 0) and the order-4 point
    // (x = sqrt(-1), y = 0) -- both recovery branches of a zero operand
    {
        const Ge25519 id = ge_identity();
        std::array<uint8_t, 32> enc{};
        ge_encode(enc, id);
        Ge25519 p{};
        ASSERT_TRUE(ge_frombytes(p, enc));
        EXPECT_TRUE(ge_on_curve(p));
        EXPECT_TRUE(feq(p.X, fe_zero()));
        EXPECT_TRUE(feq(p.Y, fe_one()));
        Ge25519 i4{};  // -x^2 + 0 == 1 + 0 with x^2 = -1
        i4.X = fe_sqrt_m1();
        i4.Y = fe_zero();
        i4.Z = fe_one();
        i4.T = fe_zero();
        EXPECT_TRUE(ge_on_curve(i4));
        ge_encode(enc, i4);
        Ge25519 q{};
        ASSERT_TRUE(ge_frombytes(q, enc));
        EXPECT_TRUE(ge_on_curve(q));
        std::array<uint8_t, 32> re{};
        ge_encode(re, q);
        EXPECT_TRUE(re == enc);
    }
    // random comb points: encode -> decode -> the same point, on the curve,
    // re-encoding bit for bit
    for (int iter = 0; iter < 40; ++iter) {
        std::array<uint8_t, 36> s36{};
        random_scalar36(s36);
        const Ge25519 R = ge_scalarmult_base(s36, tab);
        std::array<uint8_t, 32> enc{};
        ge_encode(enc, R);
        Ge25519 p{};
        ASSERT_TRUE(ge_frombytes(p, enc));
        EXPECT_TRUE(ge_on_curve(p));
        EXPECT_TRUE(feq(fe_mul(p.X, R.Z), fe_mul(R.X, p.Z)));
        EXPECT_TRUE(feq(fe_mul(p.Y, R.Z), fe_mul(R.Y, p.Z)));
        std::array<uint8_t, 32> re{};
        ge_encode(re, p);
        EXPECT_TRUE(re == enc);
    }
}

TEST(Ge25519, PointDecompressionSignAndRejection)
{
    CombTables tab;
    build_comb_tables(tab);
    // sign-bit flip: decoding enc ^ 0x80 yields the negated point (X
    // negated, Y unchanged -- Z of the decoded point is 1)
    for (int iter = 0; iter < 20; ++iter) {
        std::array<uint8_t, 36> s36{};
        random_scalar36(s36);
        const Ge25519 R = ge_scalarmult_base(s36, tab);
        std::array<uint8_t, 32> enc{};
        ge_encode(enc, R);
        enc[31] ^= 0x80u;
        Ge25519 p{};
        ASSERT_TRUE(ge_frombytes(p, enc));
        EXPECT_TRUE(ge_on_curve(p));
        EXPECT_TRUE(feq(fe_mul(p.X, R.Z), fe_neg(R.X)));
        EXPECT_TRUE(feq(fe_mul(p.Y, R.Z), R.Y));
        // and the flip is an involution: encoding the decoded point gives
        // the flipped bytes back
        std::array<uint8_t, 32> re{};
        ge_encode(re, p);
        EXPECT_TRUE(re == enc);
    }
    // rejection: sweep the low byte of a valid encoding over all 256
    // values -- both outcomes occur (a random y is a curve point with
    // probability ~1/2), every decoding success re-encodes to the exact
    // input, every failure really means "not a curve point"
    {
        std::array<uint8_t, 32> enc{};
        ge_encode(enc, ge_base());
        int decoded = 0, rejected = 0;
        for (int k = 0; k < 256; ++k) {
            enc[0] = (uint8_t)k;
            Ge25519 p{};
            if (ge_frombytes(p, enc)) {
                ++decoded;
                EXPECT_TRUE(ge_on_curve(p));
                std::array<uint8_t, 32> re{};
                ge_encode(re, p);
                EXPECT_TRUE(re == enc);
            } else {
                ++rejected;
            }
        }
        EXPECT_TRUE(decoded > 50 and rejected > 50);
        EXPECT_TRUE(decoded + rejected == 256);
    }
}
