/// \file
/// \brief Hand-rolled CLI parsing (no external CLI library).
///
/// The option set is the old yggdrasil-cpp-genkeys one plus the GPU-era
/// flags. Accepted forms:
///   "-t 8"   "-t8"   "-t=8"   "--threads 8"   "--threads=8"
///   bundled boolean shorts: "-vn" (verbose + ipv6-nice)
#include "options.hpp"

#include <array>
#include <limits>
#include <string>
#include <string_view>

namespace ygg_genkeys
{

namespace
{

/// Everything the parser and the usage text need to know about an option.
struct OptionSpec
{
    std::string_view id;       ///< stable id used in error messages
    std::string_view short_name;  ///< "-t" or "" when there is no short form
    std::string_view long_name;  ///< "--threads"
    std::string_view value_name;  ///< "N" / "BITS" / "SEC"; "" for flags
    std::string_view help;        ///< one-line description
};

constexpr std::array<OptionSpec, 12> kOptions{{
    {"threads", "-t", "--threads", "N",
     "worker threads (0 = all cores)"},
    {"timeout", "-T", "--timeout", "SEC",
     "stop after SEC seconds (0 = unlimited)"},
    {"target-zeros", "-z", "--target-zeros", "BITS",
     "stop once BITS leading zero bits are found"},
    {"min-z", "-m", "--min-z", "BITS",
     "engine hit threshold: report keys with at least BITS zero bits"},
    {"blocks", "-B", "--blocks", "N",
     "GPU grid size in blocks, CUDA/OpenCL (0 = autodetect)"},
    {"verbose", "-v", "--verbose", "",
     "verbose statistics"},
    {"ipv6-nice", "-n", "--ipv6-nice", "",
     "search for zero groups in the IPv6 address instead"},
    {"subnet", "", "--subnet", "",
     "also print the /64 subnet"},
    {"cpu", "", "--cpu", "",
     "force the CPU backend"},
    {"gpu", "", "--gpu", "",
     "force the CUDA backend"},
    {"opencl", "", "--opencl", "",
     "force the OpenCL backend"},
    {"help", "-h", "--help", "",
     "show this help message"},
}};

/// Strict non-negative integer parsing (digits only, no sign, no blanks).
bool parse_uint(std::string_view text, long long& out)
{
    if (text.empty() or text.size() > 18) return false;
    long long value = 0;
    for (const char c : text) {
        if (c < '0' or c > '9') return false;
        value = value * 10 + (c - '0');
    }
    out = value;
    return true;
}

/// Basename of argv[0] so the usage line does not leak the build directory.
std::string_view prog_name(std::string_view prog)
{
    const auto slash = prog.find_last_of('/');
    return slash == std::string_view::npos ? prog : prog.substr(slash + 1);
}

std::string option_label(const OptionSpec& spec)
{
    std::string label = "    ";
    label += spec.short_name.empty() ? "    " : std::string(spec.short_name) + ", ";
    label += spec.long_name;
    if (not spec.value_name.empty()) {
        label += " <";
        label += spec.value_name;
        label += '>';
    }
    return label;
}

std::string BuildUsage(std::string_view prog)
{
    std::string text = "Usage:\n  ";
    text += prog;
    for (const auto& spec : kOptions) {
        text += " [";
        text += spec.short_name.empty() ? std::string(spec.long_name)
                                        : std::string(spec.short_name);
        if (not spec.value_name.empty()) {
            text += " <" + std::string(spec.value_name) + ">";
        }
        text += ']';
    }
    text += "\n\n";
    size_t width = 0;
    for (const auto& spec : kOptions) {
        width = std::max(width, option_label(spec).size());
    }
    for (const auto& spec : kOptions) {
        std::string line = option_label(spec);
        line.append(width - line.size() + 2, ' ');
        line += spec.help;
        text += line;
        text += '\n';
    }
    return text;
}

/// Destination of a parsed option value.
struct ParsedValues
{
    long long threads = 0;
    long long timeout = 0;
    long long target_zeros = 0;
    long long min_z = 8;
    long long blocks = 0;
};

}  // namespace

ParseResult ParseOptions(int argc, char** argv, const std::string& prog)
{
    ParseResult result;
    Settings& s = result.settings;
    ParsedValues v;
    bool help = false;
    bool opt_cpu = false;
    bool opt_gpu = false;
    bool opt_opencl = false;
    const std::string usage = BuildUsage(prog_name(prog));

    /// name arrives without the leading "--" (it is stripped from argv);
    /// the table stores the full "--threads" form for usage rendering.
    const auto find_long = [](std::string_view name) -> const OptionSpec* {
        for (const auto& spec : kOptions) {
            if (spec.long_name.substr(2) == name) return &spec;
        }
        return nullptr;
    };
    const auto find_short = [](char c) -> const OptionSpec* {
        for (const auto& spec : kOptions) {
            if (not spec.short_name.empty() and spec.short_name[1] == c) {
                return &spec;
            }
        }
        return nullptr;
    };

    /// Apply one recognised option (value already extracted).
    /// Returns false when the value does not fit; fills result.error.
    const auto apply = [&](const OptionSpec& spec,
                           const std::string& value) -> bool {
        if (spec.id == "verbose") { s.verbose = true; return true; }
        if (spec.id == "ipv6-nice") { s.ipv6_nice = true; return true; }
        if (spec.id == "subnet") { s.print_subnet = true; return true; }
        if (spec.id == "cpu") { opt_cpu = true; return true; }
        if (spec.id == "gpu") { opt_gpu = true; return true; }
        if (spec.id == "opencl") { opt_opencl = true; return true; }
        if (spec.id == "help") { help = true; return true; }
        long long number = 0;
        if (not parse_uint(value, number) or
            number > (long long)std::numeric_limits<int>::max()) {
            result.error = "invalid value for " + std::string(spec.long_name) +
                           ": '" + value + "'";
            return false;
        }
        if (spec.id == "threads") v.threads = number;
        else if (spec.id == "timeout") v.timeout = number;
        else if (spec.id == "target-zeros") v.target_zeros = number;
        else if (spec.id == "min-z") v.min_z = number;
        else if (spec.id == "blocks") v.blocks = number;
        return true;
    };

    for (int i = 1; i < argc and result.error.empty(); ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--") {
            // Everything after -- would be positional; none are accepted.
            if (i + 1 < argc) {
                result.error = "unexpected argument: ";
                result.error += argv[i + 1];
            }
            break;
        }
        if (arg.size() > 2 and arg.substr(0, 2) == "--") {
            const std::string_view body = arg.substr(2);
            const auto eq = body.find('=');
            const bool has_inline = eq != std::string_view::npos;
            const std::string_view name =
                has_inline ? body.substr(0, eq) : body;
            const std::string_view inline_value =
                has_inline ? body.substr(eq + 1) : std::string_view{};
            const OptionSpec* spec = find_long(name);
            if (spec == nullptr) {
                result.error = "unknown option: --";
                result.error += std::string(name);
                break;
            }
            if (spec->value_name.empty()) {
                if (not inline_value.empty()) {
                    result.error = "option ";
                    result.error += std::string(spec->long_name);
                    result.error += " does not take a value";
                    break;
                }
                apply(*spec, "");
                continue;
            }
            std::string value;
            if (has_inline) {
                value = std::string(inline_value);
            } else if (i + 1 < argc) {
                value = argv[++i];
            } else {
                result.error = "missing value for ";
                result.error += std::string(spec->long_name);
                break;
            }
            if (not apply(*spec, value)) break;
        } else if (arg.size() > 1 and arg[0] == '-') {
            // short-option cluster: -v, -vn, -t8, -t=8, -t 8
            bool done = false;
            for (size_t p = 1; p < arg.size() and not done; ++p) {
                const OptionSpec* spec = find_short(arg[p]);
                if (spec == nullptr) {
                    result.error = "unknown option: -";
                    result.error += arg[p];
                    break;
                }
                if (not spec->value_name.empty()) {
                    std::string_view rest = arg.substr(p + 1);
                    bool rest_was_inline = false;
                    if (not rest.empty() and rest.front() == '=') {
                        rest.remove_prefix(1);
                        rest_was_inline = true;
                    }
                    std::string value;
                    if (not rest.empty()) {
                        value = std::string(rest);
                    } else if (rest_was_inline) {
                        // "-t=" -- an explicit empty value is invalid
                        value.clear();
                    } else if (i + 1 < argc) {
                        value = argv[++i];
                    } else {
                        result.error = "missing value for -";
                        result.error += arg[p];
                        break;
                    }
                    apply(*spec, value);
                    done = true;  // the rest of the cluster was the value
                } else {
                    apply(*spec, "");
                }
            }
        } else {
            result.error = "unexpected argument: ";
            result.error += std::string(arg);
            break;
        }
    }

    if (not result.error.empty()) {
        result.settings.help_text = usage;
        return result;
    }
    if (help) {
        result.help = true;
        result.ok = true;
        result.settings.help_text = usage;
        return result;
    }
    if ((opt_cpu ? 1 : 0) + (opt_gpu ? 1 : 0) + (opt_opencl ? 1 : 0) > 1) {
        result.error = "--cpu, --gpu and --opencl are mutually exclusive";
        result.settings.help_text = usage;
        return result;
    }
    if (v.target_zeros > 256) {
        result.error = "--target-zeros cannot exceed 256";
        result.settings.help_text = usage;
        return result;
    }

    s.threads_count = (uint32_t)v.threads;
    s.max_duration = (uint32_t)v.timeout;
    s.target_leading_zeros = (uint32_t)v.target_zeros;
    s.min_zero_bits = (uint32_t)v.min_z;
    s.gpu_blocks = (uint32_t)v.blocks;
    s.engine = opt_cpu ? EngineKind::Cpu
              : opt_gpu ? EngineKind::Gpu
                        : opt_opencl ? EngineKind::Opencl
                                     : EngineKind::Auto;
    result.ok = true;
    return result;
}

}  // namespace ygg_genkeys
