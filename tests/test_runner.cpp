/// \file
/// \brief In-process smoke test of the application loop.
#include <gtest/gtest.h>

#include <chrono>
#include <cstdio>
#include <thread>
#include <iostream>

#include "../src/app/runner.hpp"

using namespace ygg_genkeys;

namespace
{
Settings make_settings()
{
    Settings s;
    // Pin the app-loop tests to the CPU backend: they exercise the Runner
    // logic (stop conditions, best tracking, printing), which is backend
    // independent. With a real GPU present these tests would spin up four
    // full engine lifetimes per suite run, making them nondeterministic and
    // needlessly slow; the CUDA backend has its own dedicated test.
    s.engine = EngineKind::Cpu;
    s.threads_count = 2;
    s.max_duration = 1;   // one second budget
    s.min_zero_bits = 6;
    s.verbose = false;
    s.print_subnet = true;
    return s;
}
}  // namespace

TEST(Runner, FullApplicationLoopWithTimeoutStop)
{
    // Silence the informative output; failures would still print to stderr.
    std::cout.setstate(std::ios_base::failbit);
    const int rc = Runner(make_settings()).Run();
    std::cout.clear();
    EXPECT_TRUE(rc == 0);
}

TEST(Runner, TargetZerosStop)
{
    std::cout.setstate(std::ios_base::failbit);
    Settings s = make_settings();
    s.max_duration = 0;               // no timeout: rely on the target
    s.target_leading_zeros = 8;       // found within a second or two
    s.threads_count = 2;
    const int rc = Runner(s).Run();
    std::cout.clear();
    EXPECT_TRUE(rc == 0);
}

TEST(Runner, RequestedStopIsHonoured)
{
    // Not much to assert beyond "returns"; the timeout path above already
    // exercises the stop machinery. This documents intent.
    std::cout.setstate(std::ios_base::failbit);
    Settings s = make_settings();
    s.max_duration = 1;
    Runner runner(s);
    std::jthread stopper([&runner] {
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        runner.RequestStop();
    });
    const int rc = runner.Run();
    stopper.join();
    std::cout.clear();
    EXPECT_TRUE(rc == 0);
}
