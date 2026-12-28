/// \file
/// \brief Addressing scheme + IPv6 formatting + metrics.
#include <gtest/gtest.h>

#include <array>
#include <cstring>
#include <string>
#include <vector>

#include "ygg_genkeys/address.hpp"
#include "ygg_genkeys/ipv6_addr.hpp"
#include "vectors_gen.hpp"

using namespace ygg_genkeys;

namespace
{
std::string str(const std::string_view sv) { return std::string(sv); }
PublicKey pub_from_hex(const std::string& h)
{
    PublicKey p;
    p.FromHex(h);
    return p;
}
}  // namespace

TEST(Address, AddrForKeySubnetForKeyGoldenVectorsOldRepoGenerated)
{
    for (const auto& v : ygg_genkeys::test_vectors::kKeyAddr) {
        const auto pub = pub_from_hex(str(v.pub));
        const auto addr = AddrForKey(pub);
        EXPECT_TRUE(AddrToString(addr) == str(v.ipv6));
        EXPECT_TRUE(SubnetToString(SubnetForKey(pub)) == str(v.subnet));
        // the leading-zero metric equals address byte 1
        EXPECT_TRUE(LeadingZeroBits(pub) == addr.bytes[1]);
    }
}

TEST(Address, YggdrasilGoTestVector)
{
    const std::array<uint8_t, 32> pk{189, 186, 207, 216, 34, 64, 222, 61,
                                     205, 18, 57, 36, 203, 181, 82, 86, 251,
                                     141, 171, 8, 170, 152, 227, 5, 82, 138,
                                     184, 79, 65, 158, 110, 251};
    PublicKey pub;
    std::memcpy(pub.bytes.data(), pk.data(), 32);
    const auto addr = AddrForKey(pub);
    const std::array<uint8_t, 16> expect{2, 0, 132, 138, 96, 79, 187, 126,
                                         67, 132, 101, 219, 141, 182, 104, 149};
    EXPECT_TRUE(std::memcmp(addr.bytes.data(), expect.data(), 16) == 0);
    EXPECT_TRUE(AddrToString(addr) == "200:848a:604f:bb7e:4384:65db:8db6:6895");
    const std::array<uint8_t, 8> expect_sn{3, 0, 132, 138, 96, 79, 187, 126};
    const auto sn = SubnetForKey(pub);
    EXPECT_TRUE(std::memcmp(sn.bytes.data(), expect_sn.data(), 8) == 0);
}

TEST(Address, Ipv6CompressionMatchesRfc5952)
{
    struct Case
    {
        std::array<uint8_t, 16> bytes;
        const char* want;
    };
    const std::vector<Case> cases = {
        // groups: 0200 0000 0000 0000 0000 0000 0000 0001 -> "200::1"
        {{{0x02, 0x00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1}}, "200::1"},
        {{{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}}, "::"},
        // isolated zero groups (2, 4, 6): no compression
        {{{0x02, 0x00, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 4}},
         "200:1:0:2:0:3:0:4"},
        // 0200 3456 [0 0 0 0] 89ab 0001 -> run of four
        {{{0x02, 0x00, 0x34, 0x56, 0, 0, 0, 0, 0, 0, 0, 0, 0x89, 0xab, 0, 1}},
         "200:3456::89ab:1"},
        // single zero group at the start: NOT compressed
        {{{0, 0, 0, 1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0, 7}},
         "0:1:2:3:4:5:6:7"},
        // run at the end
        {{{0x02, 0x00, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}}, "200:2::"},
        // run at the very start
        {{{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1}}, "::1"},
        // leftmost run wins on ties: groups 0-1 and 6-7 both zero
        {{{0, 0, 0, 0, 0, 1, 0, 2, 0, 3, 0, 4, 0, 0, 0, 0}},
         "::1:2:3:4:0:0"},
    };
    for (const auto& c : cases) {
        EXPECT_TRUE(IPv6ToString(c.bytes) == c.want);
    }
}

TEST(Address, LeadingZeroBitsEdgeCases)
{
    EXPECT_TRUE(LeadingZeroBits(pub_from_hex(std::string(64, '0'))) == 256);
    EXPECT_TRUE(LeadingZeroBits(pub_from_hex(
              "01" + std::string(62, 'f'))) == 7);
    EXPECT_TRUE(LeadingZeroBits(pub_from_hex(
              "ff" + std::string(62, '0'))) == 0);
    EXPECT_TRUE(LeadingZeroBits(pub_from_hex(
              "0080" + std::string(60, 'f'))) == 8);
}

TEST(Address, AddressZeroBlocks)
{
    // construct addresses with known zero-group runs
    IPv6Address a{};
    a.bytes[0] = 2;
    // group 1 nonzero
    a.bytes[2] = 1; a.bytes[3] = 1;
    // group 2 zero
    a.bytes[6] = 0; a.bytes[7] = 0;   // group 3 zero
    a.bytes[8] = 0; a.bytes[9] = 0;  // group 4 zero
    a.bytes[10] = 5; a.bytes[11] = 0;  // group 5 nonzero
    EXPECT_TRUE(AddressZeroBlocks(a) == 3);
    // all groups (1..7) zero -> 7
    IPv6Address b{};
    b.bytes[0] = 2; b.bytes[1] = 3;
    EXPECT_TRUE(AddressZeroBlocks(b) == 7);
    // no zero groups
    IPv6Address c{};
    c.bytes[0] = 2;
    for (int i = 2; i < 16; i += 2) c.bytes[i] = 1;
    EXPECT_TRUE(AddressZeroBlocks(c) == 0);
}
