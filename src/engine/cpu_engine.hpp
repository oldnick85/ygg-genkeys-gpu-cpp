/// \file
/// \brief Multithreaded CPU search backend (`std::jthread` pool).
#pragma once

#include <atomic>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>

#include "engine.hpp"

namespace ygg_genkeys
{

class CpuEngine final : public IEngine
{
  public:
    /// The comb tables are built once by the application and shared.
    explicit CpuEngine(const crypto::CombTables& tables);
    ~CpuEngine() override;

    void Start(const EngineParams& params,
               ThreadSafeQueue<Candidate>& out) override;
    void Stop() override;
    [[nodiscard]] uint64_t Attempts() const override;
    [[nodiscard]] std::string Name() const override { return "cpu"; }

  private:
    void WorkerLoop(uint32_t lane, const std::stop_token& stoken);

    const crypto::CombTables& tables_;
    EngineParams params_{};
    ThreadSafeQueue<Candidate>* out_ = nullptr;
    std::vector<std::jthread> workers_;
    std::atomic<uint64_t> attempts_{0};
    bool started_ = false;
};

/// Build the comb tables on the host (also used to upload them to the GPU).
const crypto::CombTables& HostTables();

}  // namespace ygg_genkeys
