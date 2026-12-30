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

/// Decode a compressed point (RFC 8032, 5.1.3): y is the low 255 bits of
/// `s`, the sign of x is bit 255. x is recovered ref10-style through
/// fe_sqrt_ratio (u = y^2-1, v = d*y^2+1, x^2 = u/v); the chain yields one
/// deterministic root, and the sign bit selects which of the two points the
/// bytes encode. Non-canonical y (value >= p) wraps, ref10-style. Returns
/// false when the bytes do not encode a curve point (`out` then stays
/// untouched). One full-size exponentiation -- off the keygen hot path.
YGG_HD inline bool ge_frombytes(Ge25519& out, const std::array<uint8_t, 32>& s)
{
    std::array<uint8_t, 32> yb = s;
    const uint32_t sign = (uint32_t)(yb[31] >> 7);
    yb[31] = (uint8_t)(yb[31] & 0x7fu);
    const Fe25519 y = fe_from_bytes(yb);
    const Fe25519 y2 = fe_sq(y);
    const Fe25519 u = fe_sub(y2, fe_one());
    const Fe25519 v = fe_add(fe_mul(fe_d(), y2), fe_one());
    Fe25519 x{};
    if (not fe_sqrt_ratio(x, u, v)) {
        return false;
    }
    // Round-trip guarantee: the decoded x carries the parity the encoding
    // claims, so re-encoding reproduces the input bytes bit for bit.
    if (fe_parity(x) != sign) {
        x = fe_neg(x);
    }
    out.X = x;
    out.Y = y;
    out.Z = fe_one();
    out.T = fe_mul(x, y);
    return true;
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

/// One precomputed affine comb entry in ref10 `ge_precomp` form: the point
/// (x, y) stored as (y+x, y-x, 2*d*x*y). The mixed addition ge_madd below
/// costs 7 fe_mul, and the entry needs 3 field elements instead of the 4 of
/// an extended point -- one whole 256-entry window row is 30 KiB, which is
/// what the CUDA kernel stages in shared memory.
struct GePrecomp
{
    Fe25519 yplusx;   ///< y + x
    Fe25519 yminusx;  ///< y - x
    Fe25519 xy2d;     ///< 2*d*x*y
};

/// 32 windows x 256 rows: w[k][v] = v * 2^(8k) * B, stored as GePrecomp
/// (32*256 entries of 3 field elements = 983040 bytes, ~0.94 MiB).
///
/// Window k of a scalar covers bits [8k, 8k+8) -- byte k of the
/// little-endian scalar -- so the per-window digit lookup needs no bit
/// slicing at all.
struct CombTables
{
    std::array<std::array<GePrecomp, 256>, 32> w{};
};

static_assert(sizeof(GePrecomp) == 3 * sizeof(Fe25519), "no padding expected");

/// Fold a projective point into precomp form; `zi` is 1/Z of the point.
YGG_HD inline GePrecomp ge_to_precomp(const Ge25519& p, const Fe25519& zi)
{
    const Fe25519 x = fe_mul(p.X, zi);
    const Fe25519 y = fe_mul(p.Y, zi);
    GePrecomp r{};
    r.yplusx = fe_add(y, x);
    r.yminusx = fe_sub(y, x);
    r.xy2d = fe_mul(fe_mul(x, y), fe_d2());
    return r;
}

YGG_HD inline void build_comb_tables(CombTables& tab)
{
    Ge25519 p = ge_base();  // p = 2^(8k) * B while filling window k
    std::array<Ge25519, 256> pts{};
    std::array<Fe25519, 256> zs{};
    std::array<Fe25519, 256> pre{};
    for (int k = 0; k < 32; ++k) {
        pts[0] = ge_identity();
        pts[1] = p;
        for (int v = 2; v < 256; ++v) {
            pts[v] = ge_add(pts[v - 1], p);
        }
        // one Montgomery batch inversion normalises the whole window
        for (int v = 0; v < 256; ++v) {
            zs[v] = pts[v].Z;
        }
        fe_invert_batch(zs.data(), pre.data(), 256);
        for (int v = 0; v < 256; ++v) {
            tab.w[k][v] = ge_to_precomp(pts[v], zs[v]);
        }
        for (int i = 0; i < 8; ++i) {
            p = ge_double(p);  // p = 256*p  (advances one window)
        }
    }
}

/// r = p + q where q is a precomputed affine entry: 7 fe_mul. This is the
/// strongly-unified formula of ge_add with the affine substitutions of q
/// (Z_q = 1, T_q = x*y, the d2 factor) folded into the stored entry, so it
/// stays valid for p == q, p == -q and the identity.
YGG_HD inline Ge25519 ge_madd(const Ge25519& p, const GePrecomp& q)
{
    const Fe25519 a = fe_mul(fe_sub(p.Y, p.X), q.yminusx);
    const Fe25519 b = fe_mul(fe_add(p.Y, p.X), q.yplusx);
    const Fe25519 c = fe_mul(p.T, q.xy2d);
    const Fe25519 d = fe_add(p.Z, p.Z);  // 2*Z1*Z2 with Z2 = 1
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

/// s36: 36-byte clamped scalar (the extra 4 bytes are zero padding kept for
/// call-site compatibility; only bytes 0..31 are read). Returns s*B as 32
/// radix-8 comb steps, 7 fe_mul each.
YGG_HD inline Ge25519 ge_scalarmult_base(const std::array<uint8_t, 36>& s36,
                                         const CombTables& tab)
{
    Ge25519 r = ge_identity();
    for (int k = 0; k < 32; ++k) {
        const uint8_t v = s36[k];  // window k covers scalar bits [8k, 8k+8)
        if (v != 0) {
            r = ge_madd(r, tab.w[k][v]);
        }
    }
    return r;
}

}  // namespace ygg_genkeys::crypto
