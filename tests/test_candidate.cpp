/// \file
/// \brief The "better" comparison rules.
#include <gtest/gtest.h>

#include "ygg_genkeys/candidate.hpp"

using namespace ygg_genkeys;

namespace
{
Candidate with(uint32_t z, uint32_t blocks)
{
    Candidate c;
    c.zero_bits = z;
    c.ipv6_zero_blocks = blocks;
    return c;
}
}  // namespace

TEST(Candidate, DefaultMetricMoreZeroBitsWins)
{
    EXPECT_TRUE(with(5, 0).IsBetter(with(4, 0), false));
    EXPECT_TRUE(not with(4, 0).IsBetter(with(5, 0), false));
    EXPECT_TRUE(not with(5, 0).IsBetter(with(5, 0), false));  // equal is not better
}

TEST(Candidate, Ipv6NiceMetricBlocksFirstZeroBitsBreakTies)
{
    EXPECT_TRUE(with(1, 3).IsBetter(with(99, 2), true));
    EXPECT_TRUE(with(5, 2).IsBetter(with(4, 2), true));
    EXPECT_TRUE(not with(4, 2).IsBetter(with(5, 2), true));
    EXPECT_TRUE(not with(3, 2).IsBetter(with(4, 2), true));
    EXPECT_TRUE(not with(9, 1).IsBetter(with(9, 1), true));
}

TEST(Candidate, NiceModeIgnoresBitsWhenBlocksDiffer)
{
    EXPECT_TRUE(with(0, 2).IsBetter(with(200, 1), true));
    EXPECT_TRUE(not with(200, 1).IsBetter(with(0, 2), true));
}

TEST(Candidate, DefaultModeIgnoresBlocksEntirely)
{
    EXPECT_TRUE(not with(1, 7).IsBetter(with(2, 0), false));
    EXPECT_TRUE(with(2, 0).IsBetter(with(1, 7), false));
}
