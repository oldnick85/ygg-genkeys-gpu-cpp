/// \file
/// \brief The thread-safe queue.
#include <gtest/gtest.h>

#include <chrono>
#include <cstddef>
#include <thread>

#include "../src/util/queue.hpp"

using ygg_genkeys::ThreadSafeQueue;

TEST(Queue, FifoOrder)
{
    ThreadSafeQueue<int> q;
    q.push_back(1);
    q.push_back(2);
    q.push_back(3);
    EXPECT_TRUE(q.pop_front() == 1);
    EXPECT_TRUE(q.pop_front() == 2);
    EXPECT_TRUE(q.pop_front() == 3);
    EXPECT_TRUE(q.empty());
}

TEST(Queue, TryPopOnEmptyQueue)
{
    ThreadSafeQueue<int> q;
    EXPECT_TRUE(not q.try_pop_front().has_value());
    q.push_back(42);
    const auto v = q.try_pop_front();
    EXPECT_TRUE(v.has_value());
    EXPECT_TRUE(v == 42);
    EXPECT_TRUE(not q.try_pop_front().has_value());
}

TEST(Queue, PopWithTimeout)
{
    ThreadSafeQueue<int> q;
    const auto t0 = std::chrono::steady_clock::now();
    auto v = q.pop_front_for(std::chrono::milliseconds(50));
    const auto dt = std::chrono::steady_clock::now() - t0;
    EXPECT_TRUE(not v.has_value());
    EXPECT_TRUE(dt >= std::chrono::milliseconds(40));
    q.push_back(7);
    v = q.pop_front_for(std::chrono::milliseconds(100));
    EXPECT_TRUE(v.has_value());
    EXPECT_TRUE(v == 7);
}

TEST(Queue, MoveSemantics)
{
    ThreadSafeQueue<std::unique_ptr<int>> q;
    q.push_back(std::make_unique<int>(5));
    auto v = q.pop_front();
    ASSERT_TRUE(v != nullptr);
    EXPECT_TRUE(*v == 5);
}

TEST(Queue, ProducersAndConsumer)
{
    ThreadSafeQueue<int> q;
    constexpr std::size_t kItems = 10000;
    std::vector<std::jthread> producers;
    producers.reserve(4);
    for (int p = 0; p < 4; ++p) {
        producers.emplace_back([&q, p] {
            for (std::size_t i = 0; i < kItems; ++i) {
                q.push_back(static_cast<int>(p * kItems + i));
            }
        });
    }
    std::size_t received = 0;
    std::vector<bool> seen(4 * kItems, false);
    std::jthread consumer([&] {
        while (received < 4 * kItems) {
            auto v = q.pop_front_for(std::chrono::milliseconds(100));
            if (v) {
                EXPECT_TRUE(not seen[*v]);
                seen[*v] = true;
                ++received;
            }
        }
    });
    // join producers, then push nothing more; consumer finishes via timeout
}
