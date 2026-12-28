/// \file
/// \brief The Yggdrasil addressing scheme as portable host/device code
/// (`std::array` payloads, no other standard library dependencies), shared
/// by the CPU engine, the GPU kernel and the tests.
///
/// Faithful port of yggdrasil-go src/address/address.go:
///   address = 0x02 | ones | inverted-key-bits...
/// where `ones` counts the leading 1-bits of the inverted public key, i.e.
/// the leading zero bits of the public key itself.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "portable.hpp"

namespace ygg_genkeys::crypto
{

// Scalar constexpr: YGG_DV (__device__) form -- on variables the __host__ half
// of YGG_HD is meaningless and nvcc warns about it.
YGG_DV constexpr uint8_t kYggPrefix = 0x02;

/// Out gets the yggdrasil IPv6 address (16 bytes) for a 32-byte public key.
YGG_HD inline void addr_for_key(const std::array<uint8_t, 32>& pub,
                                 std::array<uint8_t, 16>& out)
{
    std::array<uint8_t, 32> inverted{};
    for (int i = 0; i < 32; ++i) {
        inverted[i] = (uint8_t)(~pub[i]);
    }
    uint8_t ones = 0;
    uint8_t bits = 0;
    int n_bits = 0;
    bool done = false;
    int out_pos = 2;  // prefix + ones first
    std::array<uint8_t, 16> result{};
    result[0] = kYggPrefix;
    for (int idx = 0; idx < 256; ++idx) {
        const auto bit = (uint8_t)((inverted[idx >> 3] &
                                       (0x80u >> (idx & 7))) >>
                                      (7 - (idx & 7)));
        if (not done and bit != 0) {
            ++ones;
            continue;
        }
        if (not done and bit == 0) {
            done = true;
            continue;
        }
        bits = (uint8_t)((bits << 1) | bit);
        if (++n_bits == 8) {
            n_bits = 0;
            if (out_pos < 16) {
                result[out_pos++] = bits;
            }
            bits = 0;
        }
    }
    result[1] = ones;
    out = result;
}

/// Out gets the /64 subnet (8 bytes): prefix|1 + address bytes 1..7.
YGG_HD inline void subnet_for_key(const std::array<uint8_t, 32>& pub,
                                   std::array<uint8_t, 8>& out)
{
    std::array<uint8_t, 16> addr{};
    addr_for_key(pub, addr);
    out[0] = (uint8_t)(addr[0] | 0x01u);
    for (int i = 1; i < 8; ++i) {
        out[i] = addr[i];
    }
}

/// Leading zero bits of the 32-byte key (0..256).
YGG_HD inline uint32_t leading_zero_bits(const std::array<uint8_t, 32>& key)
{
    uint32_t count = 0;
    for (int i = 0; i < 32; ++i) {
        const uint8_t b = key[i];
        if (b == 0) {
            count += 8;
            continue;
        }
        uint32_t bits = 0;
        uint8_t m = 0x80;
        while ((b & m) == 0) {
            ++bits;
            m >>= 1;
        }
        return count + bits;
    }
    return count;  // all-zero key
}

/// Number of consecutive all-zero 16-bit groups in the address (skip group 0).
YGG_HD inline uint32_t address_zero_blocks(const std::array<uint8_t, 16>& addr)
{
    uint32_t max_run = 0;
    uint32_t run = 0;
    for (std::size_t i = 1; i < 8; ++i) {
        const bool zero = (addr[2 * i] == 0) and (addr[2 * i + 1] == 0);
        if (zero) {
            ++run;
            if (run > max_run) {
                max_run = run;
            }
        } else {
            run = 0;
        }
    }
    return max_run;
}

}  // namespace ygg_genkeys::crypto
