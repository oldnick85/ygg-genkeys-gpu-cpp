/// \file
/// \brief IPv6 textual formatting compatible with Go's
/// `net.IP.String()` (RFC 5952): lowercase hex groups without leading zeros
/// and "::" compression of the leftmost longest run of >= 2 zero groups.
///
/// The old yggdrasil-cpp-genkeys printed all eight groups; this version
/// matches the reference Go implementation byte-for-byte.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <format>
#include <string>

#include "bytes.hpp"

namespace ygg_genkeys
{

namespace detail
{
/// Append the hexadecimal form of a 16-bit group (no leading zeros).
inline void append_hex16(std::string& out, uint16_t v)
{
    if (v == 0) {
        out += '0';
        return;
    }
    std::format_to(std::back_inserter(out), "{:x}", v);
}
}  // namespace detail

/// Render 16 address bytes as a canonical IPv6 string.
inline std::string IPv6ToString(const std::array<uint8_t, 16>& a)
{
    std::array<uint16_t, 8> g{};
    for (std::size_t i = 0; i < 8; ++i) {
        g[i] = (uint16_t)((a[2 * i] << 8) | a[2 * i + 1]);
    }
    // leftmost longest run of zeros with length >= 2
    int best_start = -1, best_len = 0;
    int run_start = -1, run_len = 0;
    for (int i = 0; i < 8; ++i) {
        if (g[i] == 0) {
            if (run_start < 0) run_start = i;
            run_len++;
            if (run_len > best_len) {
                best_len = run_len;
                best_start = run_start;
            }
        } else {
            run_start = -1;
            run_len = 0;
        }
    }
    if (best_len < 2) best_start = -1;

    std::string out;
    if (best_start < 0) {
        for (int i = 0; i < 8; ++i) {
            if (i != 0) out += ':';
            detail::append_hex16(out, g[i]);
        }
        return out;
    }
    for (int i = 0; i < best_start; ++i) {
        if (i != 0) out += ':';
        detail::append_hex16(out, g[i]);
    }
    out += "::";
    for (int i = best_start + best_len; i < 8; ++i) {
        if (out.back() != ':' and i != best_start + best_len) out += ':';
        detail::append_hex16(out, g[i]);
    }
    return out;
}

}  // namespace ygg_genkeys
