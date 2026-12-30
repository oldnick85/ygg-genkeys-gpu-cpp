/// \file
/// \brief The OpenCL backend (host side). Compiled only when the OpenCL
/// support is enabled in the build (`YGG_HAVE_OPENCL`; needs
/// ocl-icd-opencl-dev / an OpenCL ICD + headers at configure time).
#pragma once

#include <cstdint>
#include <string>

#include "../engine.hpp"

namespace ygg_genkeys
{

/// True when the process can see an OpenCL GPU device on some platform.
bool OpenclAvailable();

/// Launch statistics probe: device name and compute-unit count.
bool OpenclProbe(std::string& name_out, uint32_t* cu_count);

class OpenclEngine final : public IEngine
{
  public:
    OpenclEngine();
    ~OpenclEngine() override;

    /// Returns false (and sets an error message) when the device self-test
    /// against the golden vectors fails (or no device is visible).
    [[nodiscard]] bool Ok() const { return ok_; }
    [[nodiscard]] const std::string& Error() const { return error_; }

    void Start(const EngineParams& params,
               ThreadSafeQueue<Candidate>& out) override;
    void Stop() override;
    [[nodiscard]] uint64_t Attempts() const override;
    [[nodiscard]] std::string Name() const override { return "opencl"; }

  private:
    struct Impl;
    Impl* impl_ = nullptr;
    bool ok_ = false;
    std::string error_;
};

}  // namespace ygg_genkeys
