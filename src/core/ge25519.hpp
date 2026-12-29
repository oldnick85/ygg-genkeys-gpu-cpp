/// \file
/// \brief edwards25519 group arithmetic in extended twisted-Edwards
/// coordinates (X : Y : Z : T), a = -1, plus the fixed-base comb tables used
/// by the keygen hot path. Host + CUDA device.
///
/// The add() formula is the strongly-unified 8-multiplication formula
/// (Hisil et al. 2008): it is valid for P == Q (doubling), for the identity,
/// and for P == -Q.
#pragma once

#include <array>
#include <cstdint>

#include "fe25519.hpp"
#include "portable.hpp"

namespace ygg_genkeys::crypto
{

struct Ge25519
{
    Fe25519 X, Y, Z, T;  // affine = (X/Z, Y/Z), T = X*Y/Z
};

// Base point B (little-endian bytes; generated and verified by
// scripts/gen_test_vectors.py: By = 4/5, Bx recovered with even sign).
// YGG_DV: read at runtime indices inside device code (see kIv in sha512.hpp).
YGG_DV constexpr std::array<uint8_t, 32> kBx{{
    0x1a, 0xd5, 0x25, 0x8f, 0x60, 0x2d, 0x56, 0xc9, 0xb2, 0xa7, 0x25,
    0x95, 0x60, 0xc7, 0x2c, 0x69, 0x5c, 0xdc, 0xd6, 0xfd, 0x31, 0xe2,
    0xa4, 0xc0, 0xfe, 0x53, 0x6e, 0xcd, 0xd3, 0x36, 0x69, 0x21,
}};
YGG_DV constexpr std::array<uint8_t, 32> kBy{{
    0x58, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
    0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
    0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
}};

YGG_HD inline Ge25519 ge_identity()
{
    Ge25519 r{};
    r.X = fe_zero();
    r.Y = fe_one();
    r.Z = fe_one();
    r.T = fe_zero();
    return r;
}

YGG_HD inline Ge25519 ge_base()
{
    Ge25519 r{};
    r.X = fe_from_bytes(kBx);
    r.Y = fe_from_bytes(kBy);
    r.Z = fe_one();
    r.T = fe_mul(r.X, r.Y);
    return r;
}

/// r = p + q (strongly unified: also correct for p == q, identity, p == -q).
YGG_HD inline Ge25519 ge_add(const Ge25519& p, const Ge25519& q)
{
    const Fe25519 a = fe_mul(fe_sub(p.Y, p.X), fe_sub(q.Y, q.X));
    const Fe25519 b = fe_mul(fe_add(p.Y, p.X), fe_add(q.Y, q.X));
    const Fe25519 zz = fe_mul(p.Z, q.Z);
    const Fe25519 c = fe_mul(fe_mul(p.T, q.T), fe_d2());
    const Fe25519 d = fe_add(zz, zz);        // 2*Z1*Z2
    const Fe25519 e = fe_sub(b, a);
    const Fe25519 f = fe_sub(d, c);
    const Fe25519 g = fe_add(d, c);
    const Fe25519 h = fe_add(b, a);
    Ge25519 r{};
    r.X = fe_mul(e, f);
    r.Y = fe_mul(g, h);
    r.T = fe_mul(e, h);
    r.Z = fe_mul(f, g);
    return r;
}

YGG_HD inline Ge25519 ge_double(const Ge25519& p)
{
    return ge_add(p, p);
}

/// Encode a point given the precomputed inverse of its Z: the batched
/// keygen path amortises one fe_invert_batch call over many points.
YGG_HD inline void ge_encode_zinv(std::array<uint8_t, 32>& out,
                                   const Ge25519& p, const Fe25519& zinv)
{
    const Fe25519 x = fe_mul(p.X, zinv);
    const Fe25519 y = fe_mul(p.Y, zinv);
    std::array<uint8_t, 32> xb{};
    fe_to_bytes(x, xb);
    fe_to_bytes(y, out);
    out[31] |= (uint8_t)((xb[0] & 1u) << 7);
}

/// Encode a point: 32 bytes, little-endian canonical y, sign bit of x in
/// the top bit of the last byte.
YGG_HD inline void ge_encode(std::array<uint8_t, 32>& out, const Ge25519& p)
{
    ge_encode_zinv(out, p, fe_invert(p.Z));
}

/// On-curve test used by the unit tests (2*(y^2 - x^2 - 1) == d2*x^2*y^2).
YGG_HD inline bool ge_on_curve(const Ge25519& p)
{
    const Fe25519 z = fe_invert(p.Z);
    const Fe25519 x = fe_mul(p.X, z);
    const Fe25519 y = fe_mul(p.Y, z);
    const Fe25519 x2 = fe_sq(x);
    const Fe25519 y2 = fe_sq(y);
    const Fe25519 lhs2 = fe_add(fe_sub(fe_sub(y2, x2), fe_one()),
                                fe_sub(fe_sub(y2, x2), fe_one()));
    const Fe25519 rhs = fe_mul(fe_mul(fe_d2(), x2), y2);
    return fe_eq(lhs2, rhs);
}

// ------------------------------------------------------------- fixed-base comb

/// 64 windows x 16 rows: w[k][v] = v * 2^(4k) * B.
/// Scalar bytes must cover bits [0, 255]; callers pass a 36-byte buffer so
/// that the nibble load for k == 63 never reads past the end.
struct CombTables
{
    std::array<std::array<Ge25519, 16>, 64> w{};
};

YGG_HD inline void build_comb_tables(CombTables& tab)
{
    Ge25519 p = ge_base();
    const Ge25519 id = ge_identity();
    for (int k = 0; k < 64; ++k) {
        tab.w[k][0] = id;
        tab.w[k][1] = p;
        for (int v = 2; v < 16; ++v) {
            tab.w[k][v] = ge_add(tab.w[k][v - 1], p);
        }
        for (int i = 0; i < 4; ++i) {
            p = ge_double(p);  // p = 16*p  (advances one window)
        }
    }
}

/// Load a little-endian u32.
YGG_HD inline uint32_t load_le32(const uint8_t* p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

/// s36: 36 bytes (clamped scalar, zero-padded). Returns s*B.
YGG_HD inline Ge25519 ge_scalarmult_base(const std::array<uint8_t, 36>& s36,
                                         const CombTables& tab)
{
    Ge25519 r = ge_identity();
    for (int k = 0; k < 64; ++k) {
        const uint32_t v =
            (load_le32(s36.data() + (k >> 1)) >> (4 * (k & 1))) & 0xfu;
        if (v != 0) {
            r = ge_add(r, tab.w[k][v]);
        }
    }
    return r;
}

}  // namespace ygg_genkeys::crypto
