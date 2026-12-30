/// \file
/// \brief Arithmetic in GF(2^255 - 19) with 10 limbs of alternating 26/25
/// bits (radix 2^25.5), written to compile identically as host C++ and as
/// CUDA device code.
///
/// Representation invariants (each operation below preserves them):
///  * I1: every limb of a live element is <= mask(i) + SLACK (SLACK = 38;
///    after full carry passes the slack is <= 19).
///  * I2: limbs encode a non-negative representative of the residue class.
///
/// Canonical form (limbs <= mask(i), value < p) is produced only where needed
/// (to_bytes / comparisons) by fe_reduce_strict().
///
/// Limb layout: limb i occupies bits [shift(i), shift(i) + bits(i)):
///   shifts: 0, 26, 51, 77, 102, 128, 153, 179, 204, 230 (total 255 bits).
#pragma once

#include <array>
#include <cstdint>

#include "portable.hpp"

namespace ygg_genkeys::crypto
{

struct Fe25519
{
    std::array<uint32_t, 10> t{};
};

YGG_HD inline constexpr uint32_t fe_mask(int i)
{
    return (i % 2 == 0) ? 0x3ffffffu : 0x1ffffffu;
}

YGG_HD inline constexpr uint32_t fe_bits(int i)
{
    return (i % 2 == 0) ? 26u : 25u;
}

YGG_DV constexpr std::array<uint32_t, 10> kP{{
    0x3ffffedu, 0x1ffffffu, 0x3ffffffu, 0x1ffffffu, 0x3ffffffu,
    0x1ffffffu, 0x3ffffffu, 0x1ffffffu, 0x3ffffffu, 0x1ffffffu,
}};

// 2*p as raw limbs (value 2^256 - 38 == 2*p exactly: twice each limb of kP).
// Every limb dominates any live limb (mask(i) + 38), so fe_sub's intermediate
// values are always non-negative.
YGG_DV constexpr std::array<uint32_t, 10> kTwoP{{
    0x7ffffdau, 0x3fffffeu, 0x7fffffeu, 0x3fffffeu, 0x7fffffeu,
    0x3fffffeu, 0x7fffffeu, 0x3fffffeu, 0x7fffffeu, 0x3fffffeu,
}};

// d2 = 2*d mod p (d = -121665/121666), canonical limbs.
// Generated and verified by scripts/gen_test_vectors.py.
YGG_DV constexpr std::array<uint32_t, 10> kD2{{
    0x2b2f159u, 0x1a6e509u, 0x22add7au, 0x0d4141du, 0x0038052u,
    0x0f3d130u, 0x3407977u, 0x19ce331u, 0x1c56dffu, 0x0901b67u,
}};

// d = -121665/121666 mod p, canonical limbs -- the curve constant itself
// (the ge_madd precomputation above only ever needs d2; point decoding
// needs d). Generated and verified by scripts/gen_test_vectors.py (the kD
// hex constant in tests/vectors_gen.hpp; the Fe tests cross-check these
// limbs against it).
YGG_DV constexpr std::array<uint32_t, 10> kD{{
    0x35978a3u, 0x0d37284u, 0x3156ebdu, 0x06a0a0eu, 0x001c029u,
    0x179e898u, 0x3a03cbbu, 0x1ce7198u, 0x2e2b6ffu, 0x1480db3u,
}};

// sqrt(-1) = 2^((p-1)/4) mod p, canonical limbs: p = 2^255-19 is 5 (mod 8),
// so -1 is a square. Same provenance as kD (the kI hex constant there);
// used by the square-root machinery below.
YGG_DV constexpr std::array<uint32_t, 10> kSqrtM1{{
    0x20ea0b0u, 0x186c9d2u, 0x08f189du, 0x035697fu, 0x0bd0c60u,
    0x1fbd7a7u, 0x2804c9eu, 0x1e16569u, 0x004fc1du, 0x0ae0c92u,
}};

// ----------------------------------------------------------------- constants

YGG_HD inline Fe25519 fe_zero()
{
    return Fe25519{};
}

YGG_HD inline Fe25519 fe_one()
{
    Fe25519 r{};
    r.t[0] = 1;
    return r;
}

YGG_HD inline Fe25519 fe_d2()
{
    Fe25519 r{};
    for (int i = 0; i < 10; ++i) {
        r.t[i] = kD2[i];
    }
    return r;
}

YGG_HD inline Fe25519 fe_d()
{
    Fe25519 r{};
    for (int i = 0; i < 10; ++i) {
        r.t[i] = kD[i];
    }
    return r;
}

YGG_HD inline Fe25519 fe_sqrt_m1()
{
    Fe25519 r{};
    for (int i = 0; i < 10; ++i) {
        r.t[i] = kSqrtM1[i];
    }
    return r;
}

// ---------------------------------------------------------------- load/store

/// Unpack 32 little-endian bytes; the caller guarantees value < 2^255.
YGG_HD inline Fe25519 fe_from_bytes(const std::array<uint8_t, 32>& s)
{
    std::array<uint8_t, 40> pad{};
    for (int i = 0; i < 32; ++i) {
        pad[i] = s[i];
    }
    constexpr std::array<int, 10> byteoff{0, 3, 6, 9, 12, 16, 19, 22, 25, 28};
    constexpr std::array<int, 10> bitoff{0, 2, 3, 5, 6, 0, 1, 3, 4, 6};
    Fe25519 r{};
    for (int i = 0; i < 10; ++i) {
        uint64_t w = 0;
        const uint8_t* p = pad.data() + byteoff[i];
        for (int k = 7; k >= 0; --k) {
            w = (w << 8) | p[k];
        }
        r.t[i] = (uint32_t)((w >> bitoff[i]) & fe_mask(i));
    }
    return r;
}

// --------------------------------------------------------------- carry logic

/// One carry pass. Precondition: limbs < 2^27.5. Postcondition: limbs <=
/// mask + 76 (a second pass tightens the slack to <= 19).
YGG_HD inline void fe_carry_pass(Fe25519& r)
{
    const uint32_t q = r.t[9] >> 25;    // overflow of limb 9 (weight 2^255)
    r.t[9] &= 0x1ffffffu;
    uint32_t carry = 19u * q;
    for (int i = 0; i < 10; ++i) {
        const uint64_t v = (uint64_t)r.t[i] + carry;
        r.t[i] = (uint32_t)(v & fe_mask(i));
        carry = (uint32_t)(v >> fe_bits(i));
    }
    r.t[0] += 19u * carry;  // carry-out of limb 9, weight 2^255
}

/// Canonicalize in place: limbs <= mask(i) strictly, value in [0, p).
YGG_HD inline void fe_reduce_strict(Fe25519& x)
{
    for (int k = 0; k < 4; ++k) {
        fe_carry_pass(x);
    }
    // value < 2^255 now; subtract p once if value >= p.
    // Lexicographic top-down comparison is valid for loose limbs because a
    // strict difference at any limb dominates all lower limbs.
    int cmp = 0;
    for (int i = 9; i >= 0; --i) {
        if (x.t[i] > kP[i]) {
            cmp = 1;
            break;
        }
        if (x.t[i] < kP[i]) {
            cmp = -1;
            break;
        }
    }
    if (cmp < 0) {
        return;  // already < p (and limbs were masked strict by passes)
    }
    // subtract p with mixed-radix borrow
    uint32_t borrow = 0;
    for (int i = 0; i < 10; ++i) {
        const int64_t d = (int64_t)x.t[i] - (int64_t)kP[i] - borrow;
        if (d < 0) {
            x.t[i] = (uint32_t)(d + (1ll << fe_bits(i)));
            borrow = 1;
        } else {
            x.t[i] = (uint32_t)d;
            borrow = 0;
        }
    }
    // borrow must be 0 here because value(x) >= p before the subtraction.
}

/// Canonical little-endian bytes of the value (in [0, p)).
YGG_HD inline void fe_to_bytes(const Fe25519& a, std::array<uint8_t, 32>& out)
{
    Fe25519 x = a;
    fe_reduce_strict(x);
    uint64_t acc = 0;
    int nbits = 0;
    int outpos = 0;
    for (int i = 0; i < 10; ++i) {
        acc |= (uint64_t)x.t[i] << nbits;
        nbits += (int)fe_bits(i);
        while (nbits >= 8) {
            out[outpos++] = (uint8_t)(acc & 0xff);
            acc >>= 8;
            nbits -= 8;
        }
    }
    out[31] = (uint8_t)(acc & 0x7fu);  // remaining 7 bits (255 = 31*8 + 7)
}

// ------------------------------------------------------------------- add/sub

YGG_HD inline Fe25519 fe_add(const Fe25519& a, const Fe25519& b)
{
    Fe25519 r{};
    for (int i = 0; i < 10; ++i) {
        r.t[i] = a.t[i] + b.t[i];  // <= 2*(mask+38) < 2^27.6, fits u32
    }
    fe_carry_pass(r);
    fe_carry_pass(r);
    return r;
}

YGG_HD inline Fe25519 fe_sub(const Fe25519& a, const Fe25519& b)
{
    Fe25519 r{};
    for (int i = 0; i < 10; ++i) {
        // kTwoP[i] >= mask(i)+38 >= b.t[i], so this never underflows.
        r.t[i] = a.t[i] + kTwoP[i] - b.t[i];
    }
    fe_carry_pass(r);
    fe_carry_pass(r);
    return r;
}

YGG_HD inline Fe25519 fe_neg(const Fe25519& a)
{
    return fe_sub(fe_zero(), a);
}

// ----------------------------------------------------------------------- mul

YGG_HD inline Fe25519 fe_mul(const Fe25519& a, const Fe25519& b)
{
    std::array<uint64_t, 19> c{};
    // Mixed-radix subtlety: limb i has weight B_i = 2^floor(25.5*i). For the
    // product term a_i*b_j the weight is B_i*B_j, which equals B_(i+j) when
    // at least one index is even, but 2*B_(i+j) when BOTH are odd (the two
    // 0.5-bit roundings add up). Odd x odd products are therefore doubled.
    for (int i = 0; i < 10; ++i) {
        const uint64_t ai = a.t[i];
        const uint64_t odd_i = (i & 1) ? ai + ai : ai;
        for (int j = 0; j < 10; ++j) {
            c[i + j] += (j & 1) ? odd_i * (uint64_t)b.t[j] : ai * (uint64_t)b.t[j];
        }
    }
    // Fold the high half into the low half; weight 2^255 == 19 (mod p).
    // Bounds: c[k] <= 10*2*(2^26+19)^2 < 2^56.4; after fold < 2^60.6 --
    // safely below 2^64.
    for (int j = 0; j < 9; ++j) {
        c[j] += 19 * c[j + 10];
    }
    // Carry chain over the ten 64-bit accumulators.
    Fe25519 r{};
    uint64_t carry = 0;
    for (int i = 0; i < 10; ++i) {
        const uint64_t v = c[i] + carry;  // < 2^60.4 + 2^35.4
        r.t[i] = (uint32_t)(v & fe_mask(i));
        carry = v >> fe_bits(i);
    }
    // carry is the overflow past limb 9 (weight 2^255): fold with 19 into
    // limb 0 using 64-bit arithmetic (19*carry can exceed 2^32).
    const uint64_t t0 = (uint64_t)r.t[0] + 19u * carry;
    r.t[0] = (uint32_t)(t0 & fe_mask(0));
    const uint64_t t1add = t0 >> 26;  // < 2^13.3
    r.t[1] = (uint32_t)(r.t[1] + t1add);  // < mask + 2^13.3 < 2^27.5
    // settle everything with the standard passes
    fe_carry_pass(r);
    fe_carry_pass(r);
    return r;
}

YGG_HD inline Fe25519 fe_sq(const Fe25519& a)
{
    return fe_mul(a, a);
}

// ----------------------------------------------------------------- inversion

/// x^(2^k): k repeated squarings (building block of the chain below).
YGG_HD inline Fe25519 fe_pow_2k(Fe25519 x, int k)
{
    for (int i = 0; i < k; ++i) {
        x = fe_sq(x);
    }
    return x;
}

/// z^(p-2) via the standard addition chain for p-2 = 2^255-21: 254
/// squarings + 11 multiplications (a plain square-and-multiply ladder over
/// the bits of p-2 needs 254 + 253 -- the exponent is 253 ones out of
/// 255 bits). Each line below shows how the exponent is assembled:
///   z11 = z9*z2   z31 = z22*z9 = 2^5-1
///   (2^k-1)^(2^k) * (2^k-1) = 2^(2k)-1   -- the "raise and merge" step
///   2^40-1, 2^50-1, 2^100-1, 2^200-1, 2^250-1 by the same pattern, and
///   (2^250-1)^(2^5) * z11 = 2^5*(2^250-1) + 11 = 2^255-21 = p-2.
YGG_HD inline Fe25519 fe_invert(const Fe25519& z)
{
    const Fe25519 z2 = fe_sq(z);          // z^2
    const Fe25519 z4 = fe_sq(z2);         // z^4
    const Fe25519 z8 = fe_sq(z4);         // z^8
    const Fe25519 z9 = fe_mul(z8, z);     // z^9
    const Fe25519 z11 = fe_mul(z9, z2);   // z^11
    const Fe25519 z22 = fe_sq(z11);       // z^22
    const Fe25519 z31 = fe_mul(z22, z9);  // z^31 = z^(2^5-1)

    const Fe25519 z2_10 = fe_mul(fe_pow_2k(z31, 5), z31);      // z^(2^10-1)
    const Fe25519 z2_20 = fe_mul(fe_pow_2k(z2_10, 10), z2_10); // z^(2^20-1)
    const Fe25519 z2_40 = fe_mul(fe_pow_2k(z2_20, 20), z2_20); // z^(2^40-1)
    const Fe25519 z2_50 = fe_mul(fe_pow_2k(z2_40, 10), z2_10); // z^(2^50-1)
    const Fe25519 z2_100 = fe_mul(fe_pow_2k(z2_50, 50), z2_50);  // z^(2^100-1)
    const Fe25519 z2_200 = fe_mul(fe_pow_2k(z2_100, 100), z2_100); // z^(2^200-1)
    const Fe25519 z2_250 = fe_mul(fe_pow_2k(z2_200, 50), z2_50);   // z^(2^250-1)
    // 2^5*(2^250-1) + 11 = 2^255-21 = p-2
    return fe_mul(fe_pow_2k(z2_250, 5), z11);
}

/// Montgomery batch inversion: n inversions for the price of one fe_invert
/// plus 3*(n-1) multiplications (prefix products, one inversion, then an
/// unwind that recovers every element). `pre` is n elements of scratch;
/// zs[0..n) holds the inputs on entry and their inverses on return.
///
/// Precondition: every input nonzero -- a single zero poisons the whole
/// batch (the prefix product becomes 0 and every "inverse" is garbage).
/// The project's call sites only ever invert projective Z coordinates,
/// which are never zero, so the precondition holds by construction.
YGG_HD inline void fe_invert_batch(Fe25519* zs, Fe25519* pre, int n)
{
    if (n <= 0) {
        return;
    }
    pre[0] = zs[0];
    for (int i = 1; i < n; ++i) {
        pre[i] = fe_mul(pre[i - 1], zs[i]);
    }
    Fe25519 inv = fe_invert(pre[n - 1]);
    for (int i = n - 1; i > 0; --i) {
        const Fe25519 zi = fe_mul(pre[i - 1], inv);  // zs[i]^-1
        inv = fe_mul(inv, zs[i]);                   // (z_0*...*z_{i-1})^-1
        zs[i] = zi;
    }
    zs[0] = inv;
}

// ---------------------------------------------------------------- comparisons

YGG_HD inline bool fe_is_zero(const Fe25519& a)
{
    Fe25519 x = a;
    fe_reduce_strict(x);
    for (int i = 0; i < 10; ++i) {
        if (x.t[i] != 0) {
            return false;
        }
    }
    return true;
}

YGG_HD inline bool fe_eq(const Fe25519& a, const Fe25519& b)
{
    Fe25519 x = a;
    Fe25519 y = b;
    fe_reduce_strict(x);
    fe_reduce_strict(y);
    for (int i = 0; i < 10; ++i) {
        if (x.t[i] != y.t[i]) {
            return false;
        }
    }
    return true;
}

/// Parity of the canonical representative (0 = even).
YGG_HD inline uint32_t fe_parity(const Fe25519& a)
{
    Fe25519 x = a;
    fe_reduce_strict(x);
    return x.t[0] & 1u;
}

// ---------------------------------------------------------------- square roots

/// z^(2^252 - 3) = z^((p-5)/8): the exponent ladder of the sqrt machinery
/// below (ref10's pow22523). Self-contained, like fe_invert -- ref10 keeps
/// the two ladders separate too -- and assembled the same way:
/// 2^252-3 = 4*(2^250-1) + 1 on the raise-and-merge ladder, for 251
/// squarings + 11 multiplications.
YGG_HD inline Fe25519 fe_pow_22523(const Fe25519& z)
{
    const Fe25519 z2 = fe_sq(z);          // z^2
    const Fe25519 z4 = fe_sq(z2);         // z^4
    const Fe25519 z8 = fe_sq(z4);         // z^8
    const Fe25519 z9 = fe_mul(z8, z);     // z^9
    const Fe25519 z11 = fe_mul(z9, z2);   // z^11
    const Fe25519 z22 = fe_sq(z11);      // z^22
    const Fe25519 z31 = fe_mul(z22, z9);  // z^(2^5-1)

    const Fe25519 z2_10 = fe_mul(fe_pow_2k(z31, 5), z31);      // z^(2^10-1)
    const Fe25519 z2_20 = fe_mul(fe_pow_2k(z2_10, 10), z2_10); // z^(2^20-1)
    const Fe25519 z2_40 = fe_mul(fe_pow_2k(z2_20, 20), z2_20); // z^(2^40-1)
    const Fe25519 z2_50 = fe_mul(fe_pow_2k(z2_40, 10), z2_10); // z^(2^50-1)
    const Fe25519 z2_100 = fe_mul(fe_pow_2k(z2_50, 50), z2_50);  // z^(2^100-1)
    const Fe25519 z2_200 = fe_mul(fe_pow_2k(z2_100, 100), z2_100); // z^(2^200-1)
    const Fe25519 z2_250 = fe_mul(fe_pow_2k(z2_200, 50), z2_50);   // z^(2^250-1)
    // 4*(2^250-1) + 1 = 2^252-3
    return fe_mul(fe_pow_2k(z2_250, 2), z);
}

/// Square root of the ratio u/v (the ref10 ge_frombytes core):
///
///   x0 = u * v^3 * (u*v^7)^((p-5)/8)
///   x0^2 * v == u * (u/v)^((p-1)/4)
///
/// so x0^2*v == u exactly when u/v is a fourth power, == -u when u/v is a
/// square that is not a fourth power (the root is then x0*sqrt(-1)), and
/// neither when u/v is a non-square -- no root exists. On success `root`
/// holds one of the two roots (the chain picks deterministically) and the
/// return is true; false means u/v is not a square. Cost: one full-size
/// exponentiation (~254 squarings + ~17 multiplications) -- the same class
/// as a standalone fe_invert, which is why the hot paths amortise inversion
/// with fe_invert_batch instead and only point decoding walks in here.
YGG_HD inline bool fe_sqrt_ratio(Fe25519& root, const Fe25519& u,
                                 const Fe25519& v)
{
    const Fe25519 v2 = fe_sq(v);
    const Fe25519 v3 = fe_mul(v2, v);
    const Fe25519 v7 = fe_mul(fe_sq(v3), v);
    const Fe25519 w = fe_pow_22523(fe_mul(u, v7));
    const Fe25519 x0 = fe_mul(fe_mul(u, v3), w);
    const Fe25519 chk = fe_mul(fe_sq(x0), v);
    if (fe_eq(chk, u)) {
        root = x0;
        return true;
    }
    const Fe25519 negu = fe_neg(u);
    if (fe_eq(chk, negu)) {
        root = fe_mul(x0, fe_sqrt_m1());
        return true;
    }
    return false;
}

}  // namespace ygg_genkeys::crypto
