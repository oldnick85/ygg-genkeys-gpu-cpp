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

// p - 2 in little-endian bytes: the inversion exponent.
// YGG_DV: read at a runtime index inside fe_invert, so the device pass needs
// the __device__ annotation (see the comment on kIv in sha512.hpp).
YGG_DV constexpr std::array<uint8_t, 32> kInvExp{{
    0xeb, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x7f,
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

/// z^(p-2) via a plain square-and-multiply ladder over the bits of p-2.
/// (A specialised addition chain and batch inversion are roadmap items.)
YGG_HD inline Fe25519 fe_invert(const Fe25519& z)
{
    Fe25519 r = fe_one();
    for (int i = 254; i >= 0; --i) {
        r = fe_sq(r);
        if ((kInvExp[i >> 3] >> (i & 7)) & 1) {
            r = fe_mul(r, z);
        }
    }
    return r;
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

}  // namespace ygg_genkeys::crypto
