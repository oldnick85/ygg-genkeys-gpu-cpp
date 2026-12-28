/// \file
/// \brief Command-line parsing (hand-rolled, no external CLI library):
/// all flags of the old yggdrasil-cpp-genkeys plus the GPU-era ones.
#pragma once

#include <string>

#include "ygg_genkeys/settings.hpp"

namespace ygg_genkeys
{

struct ParseResult
{
    Settings settings;
    bool help = false;
    bool ok = false;
    std::string error;
};

/// Parse argv. On error: ok=false and error is set.
ParseResult ParseOptions(int argc, char** argv, const std::string& prog);

}  // namespace ygg_genkeys
