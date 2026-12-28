/// \file
/// \brief sha512 golden vectors (NIST/PyNaCl/hashlib) + streaming API.
#include <gtest/gtest.h>

#include <array>
#include <cstring>
#include <string>
#include <vector>

#include "core/sha512.hpp"
#include "vectors_gen.hpp"

namespace
{
std::vector<uint8_t> unhex(const std::string& s)
{
    std::vector<uint8_t> r;
    auto h = [](char c) { return c <= '9' ? c - '0' : c - 'a' + 10; };
    for (size_t i = 0; i + 1 < s.size(); i += 2) {
        r.push_back((uint8_t)((h(s[i]) << 4) | h(s[i + 1])));
    }
    return r;
}
std::string tohex(const std::array<uint8_t, 64>& p)
{
    static constexpr std::string_view d{"0123456789abcdef"};
    std::string s;
    for (const uint8_t byte : p) {
        s += d[byte >> 4];
        s += d[byte & 15];
    }
    return s;
}
}  // namespace

using namespace ygg_genkeys::crypto;

TEST(Sha512, GoldenVectors)
{
    for (const auto& v : ygg_genkeys::test_vectors::kSha512) {
        const auto msg = unhex(std::string(v.msg));
        std::array<uint8_t, 64> out{};
        sha512(msg.data(), msg.size(), out);
        EXPECT_TRUE(tohex(out) == std::string(v.digest));
    }
}

TEST(Sha512, StreamingEqualsOneShot)
{
    // split each vector's message at every possible boundary
    for (const auto& v : ygg_genkeys::test_vectors::kSha512) {
        const auto msg = unhex(std::string(v.msg));
        for (size_t split = 0; split <= msg.size(); ++split) {
            Sha512Ctx ctx;
            sha512_init(ctx);
            sha512_update(ctx, msg.data(), split);
            sha512_update(ctx, msg.data() + split, msg.size() - split);
            std::array<uint8_t, 64> out{};
            sha512_final(ctx, out);
            std::array<uint8_t, 64> ref{};
            sha512(msg.data(), msg.size(), ref);
            EXPECT_TRUE(memcmp(out.data(), ref.data(), 64) == 0);
        }
    }
}

TEST(Sha512, ByteAtATimeStreaming)
{
    std::array<uint8_t, 64> out{};
    Sha512Ctx ctx;
    sha512_init(ctx);
    const std::string msg = "abc";
    for (char c : msg) {
        const auto b = (uint8_t)c;
        sha512_update(ctx, &b, 1);
    }
    sha512_final(ctx, out);
    // golden vector for "abc" from kSha512
    std::string want;
    for (const auto& v : ygg_genkeys::test_vectors::kSha512) {
        if (std::string(v.msg) == "616263") {
            want = std::string(v.digest);
        }
    }
    EXPECT_TRUE(not want.empty());
    EXPECT_TRUE(tohex(out) == want);
}

TEST(Sha512, EmptyMessage)
{
    std::array<uint8_t, 64> out{};
    const uint8_t* empty = nullptr;
    sha512(empty, 0, out);
    EXPECT_TRUE(tohex(out) ==
          std::string(
              "cf83e1357eefb8bdf1542850d66d8007d620e4050b5715dc83f4a921d36ce9"
              "ce47d0d13c5d85f2b0ff8318d2877eec2f63b931bd47417a81a538327af9"
              "27da3e"));
}

TEST(Sha512, KnownAbcDigest)
{
    std::array<uint8_t, 64> out{};
    const char* msg = "abc";
    sha512((const uint8_t*)msg, 3, out);
    EXPECT_TRUE(out[0] == 0xdd);
    EXPECT_TRUE(out[1] == 0xaf);
    EXPECT_TRUE(out[2] == 0x35);
    EXPECT_TRUE(out[3] == 0xa1);
}
