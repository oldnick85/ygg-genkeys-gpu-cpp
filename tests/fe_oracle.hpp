/// \file
/// \brief An intentionally simple, obviously-correct oracle for
/// GF(2^255-19) arithmetic used by the unit tests to cross-check the fast
/// 26/25-bit limb implementation in src/core/fe25519.hpp.
///
/// Values are 256-bit little-endian `std::array<uint64_t, 4>`; multiplication
/// goes through a 512-bit byte-schoolbook and a shift-subtract reduction.
/// Slow on purpose: clarity beats speed here.
#pragma once

#include <array>
#include <cstdint>

namespace ygg_genkeys::test
{

struct Oracle256
{
    std::array<uint64_t, 4> w{};  // little-endian
};

inline Oracle256 o_from_bytes(const std::array<uint8_t, 32>& s)
{
    Oracle256 r{};
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 8; ++j) r.w[i] |= (uint64_t)s[i * 8 + j] << (8 * j);
    return r;
}

inline void o_to_bytes(const Oracle256& a, std::array<uint8_t, 32>& out)
{
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 8; ++j) out[i * 8 + j] = (uint8_t)(a.w[i] >> (8 * j));
}

inline Oracle256 o_add(const Oracle256& a, const Oracle256& b)
{
    Oracle256 r{};
    unsigned carry = 0;
    for (int i = 0; i < 4; ++i) {
        unsigned __int128 s = (unsigned __int128)a.w[i] + b.w[i] + carry;
        r.w[i] = (uint64_t)s;
        carry = (unsigned)(s >> 64);
    }
    return r;
}

inline Oracle256 o_sub(const Oracle256& a, const Oracle256& b)
{
    Oracle256 r{};
    unsigned __int128 borrow = 0;
    for (int i = 0; i < 4; ++i) {
        unsigned __int128 t = (unsigned __int128)b.w[i] + borrow;
        const auto sub = (uint64_t)t;
        const auto wrap = (unsigned)(t >> 64);
        r.w[i] = a.w[i] - sub;
        borrow = wrap | (a.w[i] < sub ? 1 : 0);
    }
    return r;
}

inline bool o_ge(const Oracle256& a, const Oracle256& b)
{
    for (int i = 3; i >= 0; --i) {
        if (a.w[i] > b.w[i]) return true;
        if (a.w[i] < b.w[i]) return false;
    }
    return true;  // equal counts as >=
}

inline Oracle256 o_p()
{
    std::array<uint8_t, 32> p{};
    for (int i = 0; i < 32; ++i) p[i] = 0xff;
    p[0] = 0xed;
    p[31] = 0x7f;
    return o_from_bytes(p);
}

inline Oracle256 o_mod_p(const Oracle256& a)
{
    Oracle256 r = a;
    const Oracle256 p = o_p();
    while (o_ge(r, p)) r = o_sub(r, p);
    return r;
}

/// 512-bit little-endian helper for multiplication.
struct Oracle512
{
    std::array<uint64_t, 8> w{};
};

inline bool o512_ge(const Oracle512& a, const Oracle512& b)
{
    for (int i = 7; i >= 0; --i) {
        if (a.w[i] > b.w[i]) return true;
        if (a.w[i] < b.w[i]) return false;
    }
    return true;
}

inline Oracle512 o512_sub(const Oracle512& a, const Oracle512& b)
{
    Oracle512 r{};
    unsigned __int128 borrow = 0;
    for (int i = 0; i < 8; ++i) {
        unsigned __int128 t = (unsigned __int128)b.w[i] + borrow;
        const auto sub = (uint64_t)t;
        const auto wrap = (unsigned)(t >> 64);
        r.w[i] = a.w[i] - sub;
        borrow = wrap | (a.w[i] < sub ? 1 : 0);
    }
    return r;
}

/// a * b mod p, via full 512-bit product and shift-subtract reduction.
inline Oracle256 o_mulmod(const Oracle256& a, const Oracle256& b)
{
    // byte-wise schoolbook into 64-byte accumulator (byte i of a times byte
    // j of b contributes to byte i+j of the product)
    std::array<uint64_t, 64> acc{};
    for (int i = 0; i < 32; ++i) {
        const uint64_t av = (a.w[i >> 3] >> (8 * (i & 7))) & 0xff;
        if (av == 0) continue;
        for (int j = 0; j < 32; ++j) {
            const uint64_t bv = (b.w[j >> 3] >> (8 * (j & 7))) & 0xff;
            acc[i + j] += av * bv;  // <= 32*255*255 < 2^21: no overflow
        }
    }
    // propagate to bytes
    std::array<uint8_t, 64> prod{};
    for (int k = 0; k < 63; ++k) {
        acc[k + 1] += acc[k] >> 8;
        prod[k] = (uint8_t)(acc[k] & 0xff);
    }
    prod[63] = (uint8_t)(acc[63] & 0xff);
    // load into Oracle512
    Oracle512 q{};
    for (int i = 0; i < 8; ++i) {
        uint64_t v = 0;
        for (int j = 7; j >= 0; --j) v = (v << 8) | prod[i * 8 + j];
        q.w[i] = v;
    }
    // p shifted into 512-bit
    const Oracle256 p256 = o_p();
    Oracle512 p{};
    for (int i = 0; i < 4; ++i) p.w[i] = p256.w[i];
    // shift-subtract: clear bits 511..255
    for (int bit = 511; bit >= 255; --bit) {
        const int word = bit >> 6, off = bit & 63;
        if ((q.w[word] >> off) & 1) {
            // q -= p << (bit - 255)
            Oracle512 sp{};
            const int limb = (bit - 255) >> 6, sh = (bit - 255) & 63;
            if (sh == 0) {
                for (int i = 0; i + limb < 8 and i < 4; ++i) sp.w[i + limb] = p.w[i];
            } else {
                for (int i = 0; i + limb < 8 and i < 4; ++i) {
                    sp.w[i + limb] |= p.w[i] << sh;
                    if (i + limb + 1 < 8) sp.w[i + limb + 1] |= p.w[i] >> (64 - sh);
                }
            }
            q = o512_sub(q, sp);
        }
    }
    // q < 2^255 now; final mod p
    Oracle256 lo{{q.w[0], q.w[1], q.w[2], q.w[3]}};
    return o_mod_p(lo);
}

}  // namespace ygg_genkeys::test
