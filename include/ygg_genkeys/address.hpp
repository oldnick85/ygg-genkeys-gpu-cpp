/// \file
/// \brief Host-side wrappers over the portable addressing core
/// (src/core/ygg_address.hpp) with the project's Blob types and strings.
#pragma once

#include <array>
#include <cstdint>
#include <string>

#include "bytes.hpp"
#include "ipv6_addr.hpp"
#include "../../src/core/ygg_address.hpp"

namespace ygg_genkeys
{

inline constexpr uint8_t kPrefix = crypto::kYggPrefix;

/// The 16-byte yggdrasil IPv6 address for a public key.
inline IPv6Address AddrForKey(const PublicKey& public_key)
{
    IPv6Address addr{};
    crypto::addr_for_key(public_key.bytes, addr.bytes);
    return addr;
}

/// The 8-byte /64 subnet for a public key.
inline Subnet SubnetForKey(const PublicKey& public_key)
{
    Subnet snet{};
    crypto::subnet_for_key(public_key.bytes, snet.bytes);
    return snet;
}

/// Leading zero bits of the public key -- the "height" metric (address byte 1).
inline uint32_t LeadingZeroBits(const PublicKey& key)
{
    return crypto::leading_zero_bits(key.bytes);
}

/// Consecutive zero 16-bit groups of the IPv6 address (skip the prefix group).
inline uint32_t AddressZeroBlocks(const IPv6Address& addr)
{
    return crypto::address_zero_blocks(addr.bytes);
}

inline std::string AddrToString(const IPv6Address& addr)
{
    return IPv6ToString(addr.bytes);
}

/// Subnet as "<prefix>::/64"-style text (8 bytes zero-extended).
inline std::string SubnetToString(const Subnet& snet)
{
    std::array<uint8_t, 16> padded{};
    for (std::size_t i = 0; i < 8; ++i) padded[i] = snet.bytes[i];
    return IPv6ToString(padded) + "/64";
}

}  // namespace ygg_genkeys
