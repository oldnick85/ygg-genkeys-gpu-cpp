/// \file
/// \brief Hex helpers and Blob types.
#include <gtest/gtest.h>

#include <algorithm>
#include <string>

#include "ygg_genkeys/bytes.hpp"

using namespace ygg_genkeys;

TEST(Bytes, HexRoundTrip)
{
    Blob<7> b;
    b.bytes = {0x12, 0x34, 0x56, 0x78, 0x90, 0xab, 0xcd};
    EXPECT_TRUE(b.ToHex() == "1234567890abcd");
    Blob<7> b2;
    b2.FromHex("1234567890abcd");
    EXPECT_TRUE(b2 == b);
}

TEST(Bytes, HexIsCaseInsensitiveOnInput)
{
    Blob<4> b;
    EXPECT_TRUE(b.TryFromHex("0a0B0c0d"));
    EXPECT_TRUE((b.bytes == std::array<uint8_t, 4>{0x0a, 0x0b, 0x0c, 0x0d}));
    EXPECT_TRUE(b.TryFromHex("0A0B0C0D"));
    EXPECT_TRUE((b.bytes == std::array<uint8_t, 4>{0x0a, 0x0b, 0x0c, 0x0d}));
}

TEST(Bytes, HexRejectsMalformedInput)
{
    Blob<4> b;
    b.bytes = {1, 2, 3, 4};
    EXPECT_TRUE(not b.TryFromHex("zzzzzzzz"));
    EXPECT_TRUE((b.bytes == std::array<uint8_t, 4>{0, 0, 0, 0}));  // zeroed on fail
    EXPECT_TRUE(not b.TryFromHex("123"));  // too short
    EXPECT_TRUE(not b.TryFromHex("12 456789"));  // space is invalid
}

TEST(Bytes, BlobSizesAndEquality)
{
    static_assert(Seed::kSize == 32);
    static_assert(PublicKey::kSize == 32);
    static_assert(SecretKey::kSize == 64);
    static_assert(IPv6Address::kSize == 16);
    static_assert(Subnet::kSize == 8);
    Seed s1, s2;
    EXPECT_TRUE(s1 == s2);
    s1.bytes[31] = 1;
    EXPECT_TRUE(not (s1 == s2));
}

TEST(Bytes, SecretKeyConventionSeedPub)
{
    Seed seed;
    seed.FromHex(std::string(63, '0') + "2a");
    PublicKey pub;
    pub.FromHex(std::string(62, '0') + "ff");
    SecretKey sk;
    std::ranges::copy(seed.bytes, sk.bytes.begin());
    std::ranges::copy(pub.bytes, sk.bytes.begin() + 32);
    EXPECT_TRUE(sk.ToHex().substr(0, 64) == seed.ToHex());
    EXPECT_TRUE(sk.ToHex().substr(64) == pub.ToHex());
}
