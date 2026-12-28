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

}  // namespace ygg_genkeys::crypto
