/// \file
/// \brief Go-style duration formatting.
#include <gtest/gtest.h>

#include <chrono>

#include "../src/util/format.hpp"

using namespace ygg_genkeys;
using namespace std::chrono_literals;

TEST(Format, SubSecondDurations)
{
    EXPECT_TRUE(format_duration_go_style(0ns) == "0s");
    EXPECT_TRUE(format_duration_go_style(500ns) == "500ns");
    EXPECT_TRUE(format_duration_go_style(1500ns) == "1.5us");
    EXPECT_TRUE(format_duration_go_style(1500us) == "1.5ms");
    EXPECT_TRUE(format_duration_go_style(1ms) == "1ms");
    EXPECT_TRUE(format_duration_go_style(1us) == "1us");
}

TEST(Format, SecondsWithFractions)
{
    EXPECT_TRUE(format_duration_go_style(1500ms) == "1.5s");
    EXPECT_TRUE(format_duration_go_style(3s) == "3s");
}

TEST(Format, MinutesAndHours)
{
    EXPECT_TRUE(format_duration_go_style(90s) == "1m30s");
    EXPECT_TRUE(format_duration_go_style(3600s) == "1h0m0s");
    EXPECT_TRUE(format_duration_go_style(3661s) == "1h1m1s");
    EXPECT_TRUE(format_duration_go_style(61min) == "1h1m0s");
}

TEST(Format, NegativeDurations)
{
    EXPECT_TRUE(format_duration_go_style(-1500ns) == "-1.5us");
    EXPECT_TRUE(format_duration_go_style(-3s) == "-3s");
    EXPECT_TRUE(format_duration_go_style(-90s) == "-1m30s");
}

TEST(Format, LargeValues)
{
    EXPECT_TRUE(format_duration_go_style(25h) == "25h0m0s");
}
