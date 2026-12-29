/// \file
/// \brief The ed25519 keygen hot path: ed25519 seed -> public key.
/// Host + CUDA device, shared by the CPU engine and the GPU kernel.
#pragma once

#include <array>
#include <cstdint>

#include "ge25519.hpp"
#include "sha512.hpp"

namespace ygg_genkeys::crypto
{

/// Clamp the first half of SHA512(seed) into an ed25519 scalar
/// (RFC 8032, 5.1.5).
YGG_HD inline void clamp_scalar(std::array<uint8_t, 36>& s36)
{
    s36[0] &= 248;
    s36[31] &= 127;
    s36[31] |= 64;
}

/// Public key (32 bytes) for an ed25519 seed, using the fixed-base comb
/// tables. This is the per-attempt hot path of the address search.
YGG_HD inline void ed25519_pub(std::array<uint8_t, 32>& out,
                               const std::array<uint8_t, 32>& seed,
                               const CombTables& tab)
{
    std::array<uint8_t, 64> h{};
    sha512(seed.data(), 32, h);
    std::array<uint8_t, 36> s36{};
    for (int i = 0; i < 32; ++i) {
        s36[i] = h[i];
    }
    clamp_scalar(s36);
    const Ge25519 A = ge_scalarmult_base(s36, tab);
    ge_encode(out, A);
}

/// Batch capacity of ed25519_pub_batch: 16 amortises the single field
/// inversion of a batch over 16 keys (~20 field operations per key instead
/// of ~265 for a standalone inversion) while keeping the per-lane scratch
/// (points + inversion buffers) around 4 KB.
inline constexpr int kKeygenBatch = 16;

/// Batched variant of ed25519_pub: the same per-key outputs, but the Z
/// inversions of all n points are folded into one Montgomery batch
/// inversion (fe_invert_batch). `pubs` and `seeds` are caller-owned arrays
/// of at least n elements; n must be within [1, kKeygenBatch]. Partial
/// batches (n < kKeygenBatch) are allowed -- the engines use them to
/// finish a bounded tail.
YGG_HD inline void ed25519_pub_batch(std::array<uint8_t, 32>* pubs,
                                     const std::array<uint8_t, 32>* seeds,
                                     int n, const CombTables& tab)
{
    std::array<Ge25519, kKeygenBatch> pts{};
    std::array<Fe25519, kKeygenBatch> zs{};
    std::array<Fe25519, kKeygenBatch> pre{};
    for (int j = 0; j < n; ++j) {
        std::array<uint8_t, 64> h{};
        sha512(seeds[j].data(), 32, h);
        std::array<uint8_t, 36> s36{};
        for (int i = 0; i < 32; ++i) {
            s36[i] = h[i];
        }
        clamp_scalar(s36);
        pts[j] = ge_scalarmult_base(s36, tab);
        zs[j] = pts[j].Z;
    }
    fe_invert_batch(zs.data(), pre.data(), n);
    for (int j = 0; j < n; ++j) {
        ge_encode_zinv(pubs[j], pts[j], zs[j]);
    }
}

}  // namespace ygg_genkeys::crypto
