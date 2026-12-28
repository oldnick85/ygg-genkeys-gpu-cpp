/// \file
/// \brief The application loop: drives an engine, tracks the global best
/// candidate, raises the hit threshold, prints results and statistics.
/// Ported and extended from the old WorkerManager.
#pragma once

#include <atomic>
#include <chrono>
#include <memory>

#include "ygg_genkeys/candidate.hpp"
#include "ygg_genkeys/settings.hpp"

#include "../engine/engine.hpp"
#include "../util/queue.hpp"

namespace ygg_genkeys
{

class Runner
{
  public:
    explicit Runner(Settings settings);
    ~Runner();

    /// Blocking main loop (until timeout / target / Ctrl+C).
    int Run();

    /// Safe to call from the SIGINT handler.
    void RequestStop() { stop_.store(true, std::memory_order_relaxed); }

  private:
    void PrintBest();
    bool EngineSelectionMessage();

    Settings settings_;
    std::unique_ptr<IEngine> engine_;
    ThreadSafeQueue<Candidate> queue_{};
    std::atomic<uint32_t> threshold_{0};
    std::atomic<bool> stop_{false};
    Candidate best_{};
    std::chrono::steady_clock::time_point start_{};
};

}  // namespace ygg_genkeys
