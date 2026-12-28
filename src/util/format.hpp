/// \file
/// \brief Go-style duration formatting (ported from
/// yggdrasil-cpp-genkeys; mirrors Go's `time.Duration.String()`).
#pragma once

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <format>
#include <string>

namespace ygg_genkeys
{

namespace detail
{
inline std::string add_fraction(uint64_t fraction, int precision)
{
    if (fraction == 0) {
        return "";
    }
    std::string frac_str;
    while (precision > 0 and fraction > 0) {
        const auto digit = fraction % 10;
        if (not frac_str.empty() or digit != 0) {
            frac_str.insert(0, std::to_string(digit));
        }
        fraction /= 10;
        --precision;
    }
    if (frac_str.empty()) {
        return "";
    }
    return "." + frac_str;
}
}  // namespace detail

template <typename Rep, typename Period>
std::string format_duration_go_style(
    const std::chrono::duration<Rep, Period>& duration)
{
    using std::chrono::duration_cast;
    using std::chrono::nanoseconds;

    const auto nsec = duration_cast<nanoseconds>(duration);
    const auto total_ns = nsec.count();
    if (total_ns == 0) {
        return "0s";
    }
    const bool negative = total_ns < 0;
    auto abs_ns = static_cast<uint64_t>(llabs(total_ns));

    constexpr uint64_t ns_per_sec = 1'000'000'000ULL;
    constexpr uint64_t ns_per_min = 60 * ns_per_sec;
    constexpr uint64_t ns_per_hour = 60 * ns_per_min;

    std::string result;
    if (abs_ns < 1000) {
        result = std::format("{}{}ns", negative ? "-" : "", abs_ns);
    } else if (abs_ns < 1'000'000) {
        const uint64_t usec = abs_ns / 1000;
        result = std::format("{}{}{}us", negative ? "-" : "", usec,
                             detail::add_fraction(abs_ns % 1000, 3));
    } else if (abs_ns < ns_per_sec) {
        result = std::format("{}{}{}ms", negative ? "-" : "",
                             abs_ns / 1'000'000,
                             detail::add_fraction((abs_ns % 1'000'000) / 1000, 3));
    } else if (abs_ns < ns_per_min) {
        result = std::format("{}{}{}s", negative ? "-" : "",
                             abs_ns / ns_per_sec,
                             detail::add_fraction(abs_ns % ns_per_sec, 9));
    } else {
        // Go renders h, m AND s whenever the hours component exists,
        // and m AND s whenever minutes exist.
        std::string parts;
        if (abs_ns >= ns_per_hour) {
            parts += std::format("{}h", abs_ns / ns_per_hour);
            abs_ns %= ns_per_hour;
            parts += std::format("{}m", abs_ns / ns_per_min);
            abs_ns %= ns_per_min;
            parts += std::format("{}{}s", abs_ns / ns_per_sec,
                                 detail::add_fraction(abs_ns % ns_per_sec, 9));
        } else {
            parts += std::format("{}m", abs_ns / ns_per_min);
            abs_ns %= ns_per_min;
            parts += std::format("{}{}s", abs_ns / ns_per_sec,
                                 detail::add_fraction(abs_ns % ns_per_sec, 9));
        }
        result = (negative ? "-" : "") + parts;
    }
    return result;
}

}  // namespace ygg_genkeys
