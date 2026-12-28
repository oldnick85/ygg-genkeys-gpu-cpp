/// \file
/// \brief Portable SHA-512 (FIPS 180-4), host + CUDA device.
///
/// Written for the ygg-genkeys-gpu-cpp hot path: hashing a 32-byte ed25519
/// seed (one block). The generic streaming API exists for tests and tools.
///
/// The constants below were generated from the fractional parts of the square
/// roots / cube roots of the first primes and verified against hashlib
/// (see scripts/gen_test_vectors.py).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "portable.hpp"

namespace ygg_genkeys::crypto
{

// Device-readable constants: nvcc's device pass only materialises
// namespace-scope variables annotated __device__ (YGG_DV) -- without it a
// runtime-indexed read inside a __host__ __device__ function fails with
// "identifier ... is undefined in device code". Host builds and nvcc's host
// pass see plain constexpr (see portable.hpp), so host readers are unaffected.
YGG_DV constexpr std::array<uint64_t, 8> kIv{{
    0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL, 0x3c6ef372fe94f82bULL,
    0xa54ff53a5f1d36f1ULL, 0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL,
    0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL,
}};

YGG_DV constexpr std::array<uint64_t, 80> kK{{
    0x428a2f98d728ae22ULL, 0x7137449123ef65cdULL, 0xb5c0fbcfec4d3b2fULL,
    0xe9b5dba58189dbbcULL, 0x3956c25bf348b538ULL, 0x59f111f1b605d019ULL,
    0x923f82a4af194f9bULL, 0xab1c5ed5da6d8118ULL, 0xd807aa98a3030242ULL,
    0x12835b0145706fbeULL, 0x243185be4ee4b28cULL, 0x550c7dc3d5ffb4e2ULL,
    0x72be5d74f27b896fULL, 0x80deb1fe3b1696b1ULL, 0x9bdc06a725c71235ULL,
    0xc19bf174cf692694ULL, 0xe49b69c19ef14ad2ULL, 0xefbe4786384f25e3ULL,
    0x0fc19dc68b8cd5b5ULL, 0x240ca1cc77ac9c65ULL, 0x2de92c6f592b0275ULL,
    0x4a7484aa6ea6e483ULL, 0x5cb0a9dcbd41fbd4ULL, 0x76f988da831153b5ULL,
    0x983e5152ee66dfabULL, 0xa831c66d2db43210ULL, 0xb00327c898fb213fULL,
    0xbf597fc7beef0ee4ULL, 0xc6e00bf33da88fc2ULL, 0xd5a79147930aa725ULL,
    0x06ca6351e003826fULL, 0x142929670a0e6e70ULL, 0x27b70a8546d22ffcULL,
    0x2e1b21385c26c926ULL, 0x4d2c6dfc5ac42aedULL, 0x53380d139d95b3dfULL,
    0x650a73548baf63deULL, 0x766a0abb3c77b2a8ULL, 0x81c2c92e47edaee6ULL,
    0x92722c851482353bULL, 0xa2bfe8a14cf10364ULL, 0xa81a664bbc423001ULL,
    0xc24b8b70d0f89791ULL, 0xc76c51a30654be30ULL, 0xd192e819d6ef5218ULL,
    0xd69906245565a910ULL, 0xf40e35855771202aULL, 0x106aa07032bbd1b8ULL,
    0x19a4c116b8d2d0c8ULL, 0x1e376c085141ab53ULL, 0x2748774cdf8eeb99ULL,
    0x34b0bcb5e19b48a8ULL, 0x391c0cb3c5c95a63ULL, 0x4ed8aa4ae3418acbULL,
    0x5b9cca4f7763e373ULL, 0x682e6ff3d6b2b8a3ULL, 0x748f82ee5defb2fcULL,
    0x78a5636f43172f60ULL, 0x84c87814a1f0ab72ULL, 0x8cc702081a6439ecULL,
    0x90befffa23631e28ULL, 0xa4506cebde82bde9ULL, 0xbef9a3f7b2c67915ULL,
    0xc67178f2e372532bULL, 0xca273eceea26619cULL, 0xd186b8c721c0c207ULL,
    0xeada7dd6cde0eb1eULL, 0xf57d4f7fee6ed178ULL, 0x06f067aa72176fbaULL,
    0x0a637dc5a2c898a6ULL, 0x113f9804bef90daeULL, 0x1b710b35131c471bULL,
    0x28db77f523047d84ULL, 0x32caab7b40c72493ULL, 0x3c9ebe0a15c9bebcULL,
    0x431d67c49c100d4cULL, 0x4cc5d4becb3e42b6ULL, 0x597f299cfc657e2aULL,
    0x5fcb6fab3ad6faecULL, 0x6c44198c4a475817ULL,
}};

namespace detail
{
YGG_HD inline uint64_t rotr64(uint64_t x, unsigned n)
{
    return (x >> n) | (x << (64 - n));
}

YGG_HD inline void sha512_block(const uint8_t* p,
                                std::array<uint64_t, 8>& h)
{
    std::array<uint64_t, 80> w{};
    for (std::size_t i = 0; i < 16; ++i) {
        w[i] = (uint64_t)p[8 * i] << 56 | (uint64_t)p[8 * i + 1] << 48 |
               (uint64_t)p[8 * i + 2] << 40 | (uint64_t)p[8 * i + 3] << 32 |
               (uint64_t)p[8 * i + 4] << 24 | (uint64_t)p[8 * i + 5] << 16 |
               (uint64_t)p[8 * i + 6] << 8 | (uint64_t)p[8 * i + 7];
    }
    for (int i = 16; i < 80; ++i) {
        const uint64_t s0 = rotr64(w[i - 15], 1) ^ rotr64(w[i - 15], 8) ^
                            (w[i - 15] >> 7);
        const uint64_t s1 = rotr64(w[i - 2], 19) ^ rotr64(w[i - 2], 61) ^
                            (w[i - 2] >> 6);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint64_t a = h[0], b = h[1], c = h[2], d = h[3];
    uint64_t e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 80; ++i) {
        const uint64_t S1 =
            rotr64(e, 14) ^ rotr64(e, 18) ^ rotr64(e, 41);
        const uint64_t ch = (e & f) ^ (~e & g);
        const uint64_t t1 = hh + S1 + ch + kK[i] + w[i];
        const uint64_t S0 = rotr64(a, 28) ^ rotr64(a, 34) ^ rotr64(a, 39);
        const uint64_t mj = (a & b) ^ (a & c) ^ (b & c);
        const uint64_t t2 = S0 + mj;
        hh = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }
    h[0] += a;
    h[1] += b;
    h[2] += c;
    h[3] += d;
    h[4] += e;
    h[5] += f;
    h[6] += g;
    h[7] += hh;
}
}  // namespace detail

/// Streaming SHA-512 context (host + device).
struct Sha512Ctx
{
    std::array<uint64_t, 8> h{};
    uint64_t total{};                ///< total message bytes so far
    std::array<uint8_t, 128> buf{};  ///< pending partial block
    uint32_t buflen{};               ///< bytes buffered (< 128)
};

YGG_HD inline void sha512_init(Sha512Ctx& ctx)
{
    for (int i = 0; i < 8; ++i) {
        ctx.h[i] = kIv[i];
    }
    ctx.total = 0;
    ctx.buflen = 0;
}

YGG_HD inline void sha512_update(Sha512Ctx& ctx, const uint8_t* msg,
                                 size_t len)
{
    ctx.total += len;
    size_t off = 0;
    if (ctx.buflen > 0) {
        const size_t need = 128 - ctx.buflen;
        const size_t take = (len < need) ? len : need;
        for (size_t i = 0; i < take; ++i) {
            ctx.buf[ctx.buflen + i] = msg[i];
        }
        ctx.buflen += (uint32_t)take;
        off = take;
        if (ctx.buflen == 128) {
            detail::sha512_block(ctx.buf.data(), ctx.h);
            ctx.buflen = 0;
        }
    }
    while (off + 128 <= len) {
        detail::sha512_block(msg + off, ctx.h);
        off += 128;
    }
    for (; off < len; ++off) {
        ctx.buf[ctx.buflen++] = msg[off];
    }
}

YGG_HD inline void sha512_final(Sha512Ctx& ctx, std::array<uint8_t, 64>& out)
{
    // Append 0x80, then zeros so that the 16-byte length field ends a block.
    const uint64_t bits = ctx.total * 8;
    ctx.buf[ctx.buflen++] = 0x80;
    if (ctx.buflen > 112) {  // no room for the length field in this block
        while (ctx.buflen < 128) {
            ctx.buf[ctx.buflen++] = 0;
        }
        detail::sha512_block(ctx.buf.data(), ctx.h);
        ctx.buflen = 0;
    }
    while (ctx.buflen < 112) {
        ctx.buf[ctx.buflen++] = 0;
    }
    for (int i = 0; i < 8; ++i) {  // high 64 bits of the 128-bit bit-length
        ctx.buf[ctx.buflen++] = 0;
    }
    for (int i = 7; i >= 0; --i) {  // low 64 bits, big-endian
        ctx.buf[ctx.buflen++] = (uint8_t)(bits >> (8 * i));
    }
    detail::sha512_block(ctx.buf.data(), ctx.h);
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            out[8 * i + j] = (uint8_t)(ctx.h[i] >> (56 - 8 * j));
        }
    }
}

YGG_HD inline void sha512(const uint8_t* msg, size_t len,
                          std::array<uint8_t, 64>& out)
{
    Sha512Ctx ctx;
    sha512_init(ctx);
    sha512_update(ctx, msg, len);
    sha512_final(ctx, out);
}

}  // namespace ygg_genkeys::crypto
