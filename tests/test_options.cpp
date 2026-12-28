/// \file
/// \brief CLI parsing.
#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "../src/app/options.hpp"

using namespace ygg_genkeys;

namespace
{
ParseResult parse(const std::vector<const char*>& args)
{
    std::vector<char*> argv;
    std::string prog = "genkeys";
    argv.push_back(prog.data());
    for (const char* a : args) argv.push_back(const_cast<char*>(a));
    return ParseOptions((int)argv.size(), argv.data(), "genkeys");
}
}  // namespace

TEST(Options, Defaults)
{
    const auto r = parse({});
    ASSERT_TRUE(r.ok);
    EXPECT_TRUE(r.settings.threads_count == 0);
    EXPECT_TRUE(r.settings.max_duration == 0);
    EXPECT_TRUE(r.settings.target_leading_zeros == 0);
    EXPECT_TRUE(not r.settings.verbose);
    EXPECT_TRUE(not r.settings.ipv6_nice);
    EXPECT_TRUE(r.settings.engine == EngineKind::Auto);
    EXPECT_TRUE(r.settings.min_zero_bits == 8);
    EXPECT_TRUE(not r.settings.print_subnet);
}

TEST(Options, LegacyFlagsOfTheOldTool)
{
    auto r = parse({"-t", "8", "-T", "60", "-z", "20", "-v"});
    ASSERT_TRUE(r.ok);
    EXPECT_TRUE(r.settings.threads_count == 8);
    EXPECT_TRUE(r.settings.max_duration == 60);
    EXPECT_TRUE(r.settings.target_leading_zeros == 20);
    EXPECT_TRUE(r.settings.verbose);
    r = parse({"--threads", "4", "--timeout", "5", "--target-zeros", "30"});
    ASSERT_TRUE(r.ok);
    EXPECT_TRUE(r.settings.threads_count == 4);
    EXPECT_TRUE(r.settings.max_duration == 5);
    EXPECT_TRUE(r.settings.target_leading_zeros == 30);
    r = parse({"-n"});
    ASSERT_TRUE(r.ok);
    EXPECT_TRUE(r.settings.ipv6_nice);
    r = parse({"--ipv6-nice"});
    ASSERT_TRUE(r.ok);
    EXPECT_TRUE(r.settings.ipv6_nice);
}

TEST(Options, NewGPUEraFlags)
{
    auto r = parse({"--cpu"});
    ASSERT_TRUE(r.ok);
    EXPECT_TRUE(r.settings.engine == EngineKind::Cpu);
    r = parse({"--gpu"});
    ASSERT_TRUE(r.ok);
    EXPECT_TRUE(r.settings.engine == EngineKind::Gpu);
    r = parse({"--min-z", "12", "--blocks", "128", "--subnet"});
    ASSERT_TRUE(r.ok);
    EXPECT_TRUE(r.settings.min_zero_bits == 12);
    EXPECT_TRUE(r.settings.gpu_blocks == 128);
    EXPECT_TRUE(r.settings.print_subnet);
    r = parse({"-m", "4", "-B", "64"});
    ASSERT_TRUE(r.ok);
    EXPECT_TRUE(r.settings.min_zero_bits == 4);
    EXPECT_TRUE(r.settings.gpu_blocks == 64);
}

TEST(Options, Errors)
{
    EXPECT_TRUE(not parse({"--cpu", "--gpu"}).ok);  // mutually exclusive
    EXPECT_TRUE(not parse({"-z", "300"}).ok);       // out of range
    EXPECT_TRUE(not parse({"--unknown-flag"}).ok);   // unknown option
    EXPECT_TRUE(not parse({"-t"}).ok);               // missing value
    EXPECT_TRUE(not parse({"-t", "abc"}).ok);        // non-numeric value
    EXPECT_TRUE(not parse({"extra"}).ok);            // no positional arguments
    EXPECT_TRUE(parse({"-h"}).help);
    EXPECT_TRUE(parse({"--help"}).help);
    EXPECT_TRUE(parse({"-h"}).settings.help_text.find("--threads") !=
          std::string::npos);
}

TEST(Options, ValueForms)
{
    // --opt=value, -o value, -ovalue, -o=value and bundled boolean flags
    auto r = parse({"--threads=4"});
    EXPECT_TRUE(r.ok);
    EXPECT_TRUE(r.settings.threads_count == 4);
    r = parse({"-t4"});
    EXPECT_TRUE(r.ok);
    EXPECT_TRUE(r.settings.threads_count == 4);
    r = parse({"-t=4"});
    EXPECT_TRUE(r.ok);
    EXPECT_TRUE(r.settings.threads_count == 4);
    r = parse({"-vn"});
    EXPECT_TRUE(r.ok);
    EXPECT_TRUE(r.settings.verbose);
    EXPECT_TRUE(r.settings.ipv6_nice);
    // a value option cannot be bundled past its value: -vt 4 == verbose + -t 4
    r = parse({"-vt", "4"});
    EXPECT_TRUE(r.ok);
    EXPECT_TRUE(r.settings.verbose);
    EXPECT_TRUE(r.settings.threads_count == 4);
}
