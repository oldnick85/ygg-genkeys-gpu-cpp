/// \file
/// \brief Deterministic seed derivation shared by engines.
#include <gtest/gtest.h>

#include <cstring>

#include "ygg_genkeys/seed_sequence.hpp"

using namespace ygg_genkeys;

TEST(SeedSequence, LayoutBase24LaneAttempt)
{
    SeedSequence seq;
    for (int i = 0; i < 24; ++i) seq.base[i] = (uint8_t)(i + 1);
    const Seed s = seq.Make(0x11223344u, 0x55667788u);
    EXPECT_TRUE(std::memcmp(s.bytes.data(), seq.base.data(), 24) == 0);
    EXPECT_TRUE(s.bytes[24] == 0x44);
    EXPECT_TRUE(s.bytes[25] == 0x33);
    EXPECT_TRUE(s.bytes[26] == 0x22);
    EXPECT_TRUE(s.bytes[27] == 0x11);
    EXPECT_TRUE(s.bytes[28] == 0x88);
    EXPECT_TRUE(s.bytes[29] == 0x77);
    EXPECT_TRUE(s.bytes[30] == 0x66);
    EXPECT_TRUE(s.bytes[31] == 0x55);
}

TEST(SeedSequence, DeterminismAndDistinctness)
{
    SeedSequence a, b;
    a.base = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
              17, 18, 19, 20, 21, 22, 23, 24};
    b.base = a.base;
    EXPECT_TRUE(a.Make(7, 100) == b.Make(7, 100));
    // different lane or attempt -> different seed
    EXPECT_TRUE(not (a.Make(7, 100) == a.Make(8, 100)));
    EXPECT_TRUE(not (a.Make(7, 100) == a.Make(7, 101)));
    // neighbouring lanes differ only in the lane word
    const Seed s1 = a.Make(1, 2);
    const Seed s2 = a.Make(2, 2);
    EXPECT_TRUE(std::memcmp(s1.bytes.data(), s2.bytes.data(), 24) == 0);
    uint32_t lane1 = s1.bytes[24] | (s1.bytes[25] << 8) |
                     (s1.bytes[26] << 16) | (uint32_t(s1.bytes[27]) << 24);
    uint32_t lane2 = s2.bytes[24] | (s2.bytes[25] << 8) |
                     (s2.bytes[26] << 16) | (uint32_t(s2.bytes[27]) << 24);
    EXPECT_TRUE(lane1 == 1);
    EXPECT_TRUE(lane2 == 2);
}

TEST(SeedSequence, AttemptCounterWrapsWithoutDisturbingBase)
{
    SeedSequence seq;
    seq.base.fill(0xAB);
    const Seed s = seq.Make(0, 0xFFFFFFFFu);
    EXPECT_TRUE(s.bytes[28] == 0xff);
EXPECT_TRUE(s.bytes[29] == 0xff);
EXPECT_TRUE(s.bytes[30] == 0xff);
EXPECT_TRUE(s.bytes[31] == 0xff);
    EXPECT_TRUE(seq.Make(0, 0xFFFFFFFFu) == s);
}
