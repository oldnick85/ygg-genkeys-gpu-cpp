/// \file
/// \brief `print`/`println` with an automatic fallback for libstdc++ without
/// `<print>` (GCC 13).
///
/// The application reports through the C++23 `std::print`/`std::println`
/// family, which libstdc++ only ships since GCC 14 (Clang driving libstdc++
/// 13 headers is affected likewise) -- while `<format>` itself has been
/// complete there since GCC 13. This header exposes `ygg_genkeys::print` /
/// `println` with the std signatures: on toolchains that do provide `<print>`
/// they are aliases of the std ones (identical behaviour, zero overhead);
/// otherwise the same signatures are implemented over `std::format` plus
/// `std::cout` / `std::FILE*` writes. Call sites therefore use the
/// unqualified names. Define `YGG_FORCE_PRINT_FALLBACK` to exercise the
/// fallback branch on a modern toolchain (the CI gcc-13 runners exercise it
/// naturally).
#pragma once

#include <cstdio>
#include <format>
#include <iostream>
#include <string>
#include <utility>

#if defined(YGG_FORCE_PRINT_FALLBACK)
#  define YGG_PRINT_HAVE_STD 0
#elif defined(__has_include)
#  if __has_include(<print>)
#    define YGG_PRINT_HAVE_STD 1
#    include <print>
#  endif
#endif

#ifndef YGG_PRINT_HAVE_STD
#  define YGG_PRINT_HAVE_STD 0
#endif

namespace ygg_genkeys
{

#if YGG_PRINT_HAVE_STD

using std::print;
using std::println;

#else

template <typename... Args>
void print(std::format_string<Args...> fmt, Args&&... args)
{
    std::cout << std::format(fmt, std::forward<Args>(args)...);
}

template <typename... Args>
void println(std::format_string<Args...> fmt, Args&&... args)
{
    std::cout << std::format(fmt, std::forward<Args>(args)...) << '\n';
}

template <typename... Args>
void print(std::FILE* stream, std::format_string<Args...> fmt, Args&&... args)
{
    std::fputs(std::format(fmt, std::forward<Args>(args)...).c_str(), stream);
}

template <typename... Args>
void println(std::FILE* stream, std::format_string<Args...> fmt, Args&&... args)
{
    const std::string line =
        std::format(fmt, std::forward<Args>(args)...) + '\n';
    std::fputs(line.c_str(), stream);
}

#endif

}  // namespace ygg_genkeys
