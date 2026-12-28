/// \file
/// \brief The CUDA backend (host side). Compiled only when the CUDA support
/// is enabled in the build (`YGG_HAVE_CUDA`).
#pragma once

#include <string>

#include "../engine.hpp"

namespace ygg_genkeys
{

/// True when the process can see a usable CUDA device.
bool CudaAvailable();

/// Launch statistics probe: device name and multiprocessor count.
bool CudaProbe(std::string& name_out, int* sm_count);

class CudaEngine final : public IEngine
{
  public:
    CudaEngine();
    ~CudaEngine() override;

    /// Returns false (and sets an error message) if the device self-test
    /// against the golden vectors fails.
    [[nodiscard]] bool Ok() const { return ok_; }
    [[nodiscard]] const std::string& Error() const { return error_; }

    void Start(const EngineParams& params,
               ThreadSafeQueue<Candidate>& out) override;
    void Stop() override;
    [[nodiscard]] uint64_t Attempts() const override;
    [[nodiscard]] std::string Name() const override { return "cuda"; }

  private:
    struct Impl;
    Impl* impl_ = nullptr;
    bool ok_ = false;
    std::string error_;
};

}  // namespace ygg_genkeys
