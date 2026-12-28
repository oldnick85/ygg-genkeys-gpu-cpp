/// \file
/// \brief Fixed-size byte arrays and hex helpers.
///
/// Ported from yggdrasil-cpp-genkeys (oldnick85) with case-insensitive hex
/// parsing and overflow-safe FromHex. All byte payloads are `std::array`-based
/// `Blob`s; all strings are `std::string`.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace ygg_genkeys
{

namespace detail
{
inline constexpr std::string_view kHexDigits{"0123456789abcdef"};

inline int hex_val(char c)
{
    if (c >= '0' and c <= '9') return c - '0';
    if (c >= 'a' and c <= 'f') return c - 'a' + 10;
    if (c >= 'A' and c <= 'F') return c - 'A' + 10;
    return -1;
}
}  // namespace detail

/// Lowercase hex of N bytes.
template <std::size_t N>
std::string BytesToHex(const std::array<uint8_t, N>& bytes)
{
    std::string hex;
    hex.reserve(N * 2);
    for (const uint8_t byte : bytes) {
        hex.push_back(detail::kHexDigits[byte >> 4]);
        hex.push_back(detail::kHexDigits[byte & 0x0f]);
    }
    return hex;
}

/// Parse exactly 2*N hex characters (case-insensitive). Returns false on any
/// malformed input; writes zeros on failure.
template <std::size_t N>
bool HexToBytes(std::string_view hex, std::array<uint8_t, N>& out)
{
    if (hex.size() < 2 * N) {
        out.fill(0);
        return false;
    }
    for (std::size_t i = 0; i < N; ++i) {
        const int hi = detail::hex_val(hex[2 * i]);
        const int lo = detail::hex_val(hex[2 * i + 1]);
        if (hi < 0 or lo < 0) {
            out.fill(0);
            return false;
        }
        out[i] = (uint8_t)((hi << 4) | lo);
    }
    return true;
}

/// Fixed-size byte blob with hex I/O.
template <std::size_t N>
struct Blob
{
    static constexpr std::size_t kSize = N;
    std::array<uint8_t, N> bytes{};

    [[nodiscard]] std::size_t size() const { return N; }
    [[nodiscard]] const uint8_t* data() const { return bytes.data(); }
    uint8_t* data() { return bytes.data(); }
    bool operator==(const Blob&) const = default;
    [[nodiscard]] std::string ToHex() const { return BytesToHex(bytes); }
    /// Parse hex (case-insensitive, exactly 2*N chars).
    void FromHex(std::string_view hex) { (void)HexToBytes(hex, bytes); }
    bool TryFromHex(std::string_view hex) { return HexToBytes(hex, bytes); }
};

using Seed = Blob<32>;
using PublicKey = Blob<32>;
using SecretKey = Blob<64>;  // libsodium-style: seed || pub
using IPv6Address = Blob<16>;
using Subnet = Blob<8>;

}  // namespace ygg_genkeys
