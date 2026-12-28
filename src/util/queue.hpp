/// \file
/// \brief A thread-safe queue (ported from yggdrasil-cpp-genkeys).
#pragma once

#include <condition_variable>
#include <mutex>
#include <optional>
#include <queue>
#include <utility>
#include <vector>

namespace ygg_genkeys
{

template <typename T>
class ThreadSafeQueue
{
  public:
    ThreadSafeQueue() = default;
    ThreadSafeQueue(const ThreadSafeQueue&) = delete;
    ThreadSafeQueue& operator=(const ThreadSafeQueue&) = delete;
    ThreadSafeQueue(ThreadSafeQueue&&) = delete;
    ThreadSafeQueue& operator=(ThreadSafeQueue&&) = delete;

    void push_back(const T& value)
    {
        {
            const std::scoped_lock lock(mutex_);
            queue_.push(value);
        }
        condition_.notify_one();
    }

    void push_back(T&& value)
    {
        {
            const std::scoped_lock lock(mutex_);
            queue_.push(std::move(value));
        }
        condition_.notify_one();
    }

    /// Blocking pop.
    T pop_front()
    {
        std::unique_lock<std::mutex> lock(mutex_);
        condition_.wait(lock, [this] { return not queue_.empty(); });
        T value = std::move(queue_.front());
        queue_.pop();
        return value;
    }

    /// Pop with timeout.
    template <typename Rep, typename Period>
    std::optional<T> pop_front_for(
        const std::chrono::duration<Rep, Period>& timeout)
    {
        std::unique_lock<std::mutex> lock(mutex_);
        if (condition_.wait_for(lock, timeout,
                                [this] { return not queue_.empty(); })) {
            std::optional<T> value = std::move(queue_.front());
            queue_.pop();
            return value;
        }
        return std::nullopt;
    }

    std::optional<T> try_pop_front()
    {
        const std::scoped_lock lock(mutex_);
        if (queue_.empty()) {
            return std::nullopt;
        }
        std::optional<T> value = std::move(queue_.front());
        queue_.pop();
        return value;
    }

    /// Drain everything currently queued (order preserved).
    std::optional<T> pop_all_into(std::vector<T>& out)
    {
        const std::scoped_lock lock(mutex_);
        std::optional<T> first;
        while (not queue_.empty()) {
            T value = std::move(queue_.front());
            queue_.pop();
            if (not first) {
                first = value;
            }
            out.push_back(std::move(value));
        }
        return first;
    }

    [[nodiscard]] bool empty() const
    {
        const std::scoped_lock lock(mutex_);
        return queue_.empty();
    }

  private:
    mutable std::mutex mutex_;
    std::queue<T> queue_;
    std::condition_variable condition_;
};

}  // namespace ygg_genkeys
