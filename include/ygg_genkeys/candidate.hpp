/// \file
/// \brief A search candidate (key pair + metrics) and the "better"
/// comparison rules, ported from yggdrasil-cpp-genkeys.
#pragma once

#include <cstdint>

#include "address.hpp"
#include "bytes.hpp"

namespace ygg_genkeys
{

struct Candidate
{
    Seed seed{};
    PublicKey public_key{};
    IPv6Address addr{};
    uint32_t zero_bits = 0;
    uint32_t ipv6_zero_blocks = 0;

    /// Default metric: more leading zero bits wins. With ipv6_nice: more
    /// zero groups in the address wins, zero bits break ties.
    [[nodiscard]] bool IsBetter(const Candidate& other, bool ipv6_nice) const
    {
        if (ipv6_nice) {
            if (ipv6_zero_blocks != other.ipv6_zero_blocks) {
                return ipv6_zero_blocks > other.ipv6_zero_blocks;
            }
            return zero_bits > other.zero_bits;
        }
        return zero_bits > other.zero_bits;
    }
};

}  // namespace ygg_genkeys
