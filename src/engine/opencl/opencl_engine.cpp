/// \file
/// \brief OpenCL backend implementation (host side only; the kernels live
/// in opencl_kernels.cl and are compiled by the OpenCL driver at runtime
/// from the embedded source string).
#include "opencl_engine.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <thread>

#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>

#include "ygg_genkeys/address.hpp"
#include "../../core/ed25519.hpp"
#include "../cpu_engine.hpp"
#include "opencl_kernels_str.h"
#include "opencl_state.hpp"
#include "../../util/print.hpp"

namespace ygg_genkeys
{

namespace
{

// Self-test vectors: RFC 8032 (5.1.5) tests 1-3, seed -> public key.
// TWO PARALLEL TIGHTLY-PACKED buffers (seeds and pubs each) are uploaded:
// the kernel indexes them as seeds + 32*i / pubs + 32*i -- the layout the
// CUDA backend learned the hard way (an interleaved {seed,pub} struct
// shipped [seed0|pub0|seed1] to BOTH device buffers and failed 3/3).
constexpr std::array<std::array<uint8_t, 32>, 3> kSelfSeeds{{
    {{
        0x9d, 0x61, 0xb1, 0x9d, 0xef, 0xfd, 0x5a, 0x60, 0xba, 0x84,
        0x4a, 0xf4, 0x92, 0xec, 0x2c, 0xc4, 0x44, 0x49, 0xc5, 0x69,
        0x7b, 0x32, 0x69, 0x19, 0x70, 0x3b, 0xac, 0x03, 0x1c, 0xae,
        0x7f, 0x60,
    }},
    {{
        0x4c, 0xcd, 0x08, 0x9b, 0x28, 0xff, 0x96, 0xda, 0x9d, 0xb6,
        0xc3, 0x46, 0xec, 0x11, 0x4e, 0x0f, 0x5b, 0x8a, 0x31, 0x9f,
        0x35, 0xab, 0xa6, 0x24, 0xda, 0x8c, 0xf6, 0xed, 0x4f, 0xb8,
        0xa6, 0xfb,
    }},
    {{
        0xc5, 0xaa, 0x8d, 0xf4, 0x3f, 0x9f, 0x83, 0x7b, 0xed, 0xb7,
        0x44, 0x2f, 0x31, 0xdc, 0xb7, 0xb1, 0x66, 0xd3, 0x85, 0x35,
        0x07, 0x6f, 0x09, 0x4b, 0x85, 0xce, 0x3a, 0x2e, 0x0b, 0x44,
        0x58, 0xf7,
    }},
}};
constexpr std::array<std::array<uint8_t, 32>, 3> kSelfPubs{{
    {{
        0xd7, 0x5a, 0x98, 0x01, 0x82, 0xb1, 0x0a, 0xb7, 0xd5, 0x4b,
        0xfe, 0xd3, 0xc9, 0x64, 0x07, 0x3a, 0x0e, 0xe1, 0x72, 0xf3,
        0xda, 0xa6, 0x23, 0x25, 0xaf, 0x02, 0x1a, 0x68, 0xf7, 0x07,
        0x51, 0x1a,
    }},
    {{
        0x3d, 0x40, 0x17, 0xc3, 0xe8, 0x43, 0x89, 0x5a, 0x92, 0xb7,
        0x0a, 0xa7, 0x4d, 0x1b, 0x7e, 0xbc, 0x9c, 0x98, 0x2c, 0xcf,
        0x2e, 0xc4, 0x96, 0x8c, 0xc0, 0xcd, 0x55, 0xf1, 0x2a, 0xf4,
        0x66, 0x0c,
    }},
    {{
        0xfc, 0x51, 0xcd, 0x8e, 0x62, 0x18, 0xa1, 0xa3, 0x8d, 0xa4,
        0x7e, 0xd0, 0x02, 0x30, 0xf0, 0x58, 0x08, 0x16, 0xed, 0x13,
        0xba, 0x33, 0x03, 0xac, 0x5d, 0xeb, 0x91, 0x15, 0x48, 0x90,
        0x80, 0x25,
    }},
}};

static_assert(sizeof(kSelfSeeds) == 3 * sizeof(kSelfSeeds[0]),
              "self-test seeds must be packed");
static_assert(sizeof(kSelfPubs) == 3 * sizeof(kSelfPubs[0]),
              "self-test pubs must be packed");

std::string cl_err_text(cl_int rc)
{
    return std::format("cl error {}", (int)rc);
}

// The engine takes a GPU by default. YGG_OPENCL_ALLOW_CPU=1 widens the
// device filter to CL_DEVICE_TYPE_ALL so CPU OpenCL runtimes (PoCL) can run
// the backend -- that is what the CI "opencl-pocl" job does (the only way
// to exercise a real clBuildProgram + device self-test on a runner without
// a GPU), and it lets a GPU-less user smoke the backend through PoCL.
// Device preference is unchanged in production: a discrete GPU platform is
// listed first and therefore still wins the "first device" pick.
cl_device_type device_type_filter()
{
    const char* v = std::getenv("YGG_OPENCL_ALLOW_CPU");
    const bool allow_any =
        v != nullptr and std::strcmp(v, "") != 0 and
        std::strcmp(v, "0") != 0 and std::strcmp(v, "false") != 0;
    return allow_any ? CL_DEVICE_TYPE_ALL : CL_DEVICE_TYPE_GPU;
}

}  // namespace

bool OpenclAvailable()
{
    cl_platform_id plats[16];
    cl_uint nplat = 0;
    if (clGetPlatformIDs(16, plats, &nplat) != CL_SUCCESS or nplat == 0) {
        return false;
    }
    for (cl_uint p = 0; p < nplat; ++p) {
        cl_device_id dev = nullptr;
        cl_uint ndev = 0;
        if (clGetDeviceIDs(plats[p], device_type_filter(), 1, &dev, &ndev) ==
                CL_SUCCESS and
            ndev > 0) {
            return true;
        }
    }
    return false;
}

bool OpenclProbe(std::string& name_out, uint32_t* cu_count)
{
    cl_platform_id plats[16];
    cl_uint nplat = 0;
    if (clGetPlatformIDs(16, plats, &nplat) != CL_SUCCESS or nplat == 0) {
        return false;
    }
    for (cl_uint p = 0; p < nplat; ++p) {
        cl_device_id dev = nullptr;
        cl_uint ndev = 0;
        if (clGetDeviceIDs(plats[p], device_type_filter(), 1, &dev, &ndev) ==
                CL_SUCCESS and
            ndev > 0) {
            char name[128] = {};
            cl_uint cus = 0;
            if (clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof(name), name,
                                nullptr) != CL_SUCCESS) {
                return false;
            }
            if (clGetDeviceInfo(dev, CL_DEVICE_MAX_COMPUTE_UNITS,
                                sizeof(cus), &cus, nullptr) != CL_SUCCESS) {
                return false;
            }
            name_out = name;
            *cu_count = cus;
            return true;
        }
    }
    return false;
}

struct OpenclEngine::Impl
{
    cl_device_id device = nullptr;
    cl_context context = nullptr;
    cl_program program = nullptr;
    cl_kernel ksearch = nullptr;
    cl_kernel kselftest = nullptr;
    cl_command_queue launch_q = nullptr;  // kernel launches (in-order)
    cl_command_queue ctrl_q = nullptr;    // host-side polling I/O
    cl_mem d_tables = nullptr;
    cl_mem d_base24 = nullptr;
    cl_mem d_state = nullptr;
    opencl::DeviceState shadow{};  // last observed host copy
    std::atomic<uint64_t> attempts{0};
    std::atomic<bool> stop{false};
    std::jthread poller;
    uint32_t cu_count = 0;
    uint32_t drained_hits = 0;
    bool started = false;
};

OpenclEngine::OpenclEngine()
{
    impl_ = new Impl;
    // Every failure path funnels through set_error: the message lands in
    // Error() for the callers that ask (runner, bench) AND goes to stderr
    // right away, so a failing init is also visible in contexts that never
    // look at Error() (meson test logs, a bare test/bench binary run -- the
    // first real-GPU run of the OpenCL backend failed here silently and the
    // gtest assertion showed a bare Ok()==false).
    const auto set_error = [this](const std::string_view msg) {
        error_ = std::string(msg);
        ok_ = false;
        println(stderr, "ygg opencl: init failed: {}", error_);
    };

    // ---- platform / device (first GPU on the first platform that has one)
    cl_platform_id plats[16];
    cl_uint nplat = 0;
    if (clGetPlatformIDs(16, plats, &nplat) != CL_SUCCESS or nplat == 0) {
        set_error("no OpenCL platform visible to this process "
                  "(is an ICD installed?)");
        return;
    }
    for (cl_uint p = 0; p < nplat and impl_->device == nullptr; ++p) {
        clGetDeviceIDs(plats[p], device_type_filter(), 1, &impl_->device,
                       nullptr);
    }
    if (impl_->device == nullptr) {
        set_error("no OpenCL GPU device visible to this process");
        return;
    }

    // ---- context + the two queues
    cl_int rc = 0;
    impl_->context =
        clCreateContext(nullptr, 1, &impl_->device, nullptr, nullptr, &rc);
    if (impl_->context == nullptr or rc != CL_SUCCESS) {
        set_error("clCreateContext failed (" + cl_err_text(rc) + ")");
        return;
    }
    // The search kernel runs indefinitely on launch_q. Host polling must
    // NEVER queue behind it: an in-order queue would serialise the reads
    // after the (never-finishing) kernel and deadlock. The polling I/O
    // therefore lives on its own control queue -- the twin of the CUDA
    // backend's non-blocking stream.
    impl_->launch_q = clCreateCommandQueue(impl_->context, impl_->device, 0,
                                           &rc);
    if (impl_->launch_q == nullptr or rc != CL_SUCCESS) {
        set_error("clCreateCommandQueue (launch) failed (" +
                  cl_err_text(rc) + ")");
        return;
    }
    impl_->ctrl_q = clCreateCommandQueue(impl_->context, impl_->device, 0,
                                         &rc);
    if (impl_->ctrl_q == nullptr or rc != CL_SUCCESS) {
        set_error("clCreateCommandQueue (control) failed (" +
                  cl_err_text(rc) + ")");
        return;
    }

    // ---- build the kernel source (embedded verbatim, see embed_cl.py).
    // Timed: on a real device this is the driver's runtime JIT and can
    // legitimately take seconds, the ms number separates "slow build" from
    // "failed fast" when reading a log.
    const char* kernel_source = opencl::kKernelSource;
    impl_->program = clCreateProgramWithSource(impl_->context, 1,
                                               &kernel_source, nullptr, &rc);
    if (impl_->program == nullptr or rc != CL_SUCCESS) {
        set_error("clCreateProgramWithSource failed (" + cl_err_text(rc) +
                  ")");
        return;
    }
    const auto build_t0 = std::chrono::steady_clock::now();
    rc = clBuildProgram(impl_->program, 1, &impl_->device, "-cl-std=CL1.2",
                        nullptr, nullptr);
    const auto build_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - build_t0)
            .count();
    if (rc != CL_SUCCESS) {
        // surface the driver's build log -- the actual compiler message is
        // the whole point of this path (e.g. the 64-bit atomic spelling)
        std::size_t nlog = 0;
        clGetProgramBuildInfo(impl_->program, impl_->device,
                               CL_PROGRAM_BUILD_LOG, 0, nullptr, &nlog);
        std::string log(nlog > 0 ? nlog - 1 : 0, '\0');
        if (nlog > 0) {
            clGetProgramBuildInfo(impl_->program, impl_->device,
                                   CL_PROGRAM_BUILD_LOG, nlog, log.data(),
                                   nullptr);
        }
        constexpr std::size_t kMax = 1024;
        if (log.size() > kMax) {
            log.resize(kMax);
            log.append("...");
        }
        set_error(std::format("clBuildProgram failed after {} ms ({}): {}",
                              build_ms, cl_err_text(rc), log));
        return;
    }
    impl_->ksearch = clCreateKernel(impl_->program, "search_kernel", &rc);
    if (impl_->ksearch == nullptr or rc != CL_SUCCESS) {
        set_error("clCreateKernel(search_kernel) failed (" + cl_err_text(rc) +
                  ")");
        return;
    }
    impl_->kselftest = clCreateKernel(impl_->program, "selftest_kernel", &rc);
    if (impl_->kselftest == nullptr or rc != CL_SUCCESS) {
        set_error("clCreateKernel(selftest_kernel) failed (" +
                  cl_err_text(rc) + ")");
        return;
    }
    (void)clGetDeviceInfo(impl_->device, CL_DEVICE_MAX_COMPUTE_UNITS,
                          sizeof(impl_->cu_count), &impl_->cu_count, nullptr);

    // ---- device-side self-test on the golden vectors
    {
        const int n = (int)kSelfSeeds.size();
        cl_int r2 = 0;
        cl_mem d_seeds = clCreateBuffer(
            impl_->context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
            sizeof(kSelfSeeds), (void*)kSelfSeeds.data(), &r2);
        cl_mem d_pubs = clCreateBuffer(
            impl_->context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
            sizeof(kSelfPubs), (void*)kSelfPubs.data(), &r2);
        cl_int zero = 0;
        cl_mem d_mm = clCreateBuffer(impl_->context,
                                     CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                     sizeof(cl_int), &zero, &r2);
        if (d_seeds == nullptr or d_pubs == nullptr or d_mm == nullptr or
            r2 != CL_SUCCESS) {
            if (d_mm != nullptr) {
                clReleaseMemObject(d_mm);
            }
            if (d_pubs != nullptr) {
                clReleaseMemObject(d_pubs);
            }
            if (d_seeds != nullptr) {
                clReleaseMemObject(d_seeds);
            }
            set_error("OpenCL out of memory (self-test)");
            return;
        }
        // tables must be uploaded first
        impl_->d_tables = clCreateBuffer(
            impl_->context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
            sizeof(crypto::CombTables), (void*)&HostTables(), &r2);
        if (impl_->d_tables == nullptr or r2 != CL_SUCCESS) {
            set_error("OpenCL out of memory (tables)");
            clReleaseMemObject(d_mm);
            clReleaseMemObject(d_pubs);
            clReleaseMemObject(d_seeds);
            return;
        }
        (void)clSetKernelArg(impl_->kselftest, 0, sizeof(cl_mem),
                              &impl_->d_tables);
        (void)clSetKernelArg(impl_->kselftest, 1, sizeof(cl_mem), &d_seeds);
        (void)clSetKernelArg(impl_->kselftest, 2, sizeof(cl_mem), &d_pubs);
        (void)clSetKernelArg(impl_->kselftest, 3, sizeof(cl_int), &n);
        (void)clSetKernelArg(impl_->kselftest, 4, sizeof(cl_mem), &d_mm);
        const std::size_t global = (std::size_t)n;
        const std::size_t local = 1;
        // Self-test verdict bookkeeping: the verdict must live in a LOCAL
        // flag, not in ok_. ok_ is still false at this point of the
        // constructor no matter what the self-test said (it only turns true
        // at the very end of the init), so testing it here threw away a
        // SUCCESSFUL self-test and aborted init silently -- empty Error(),
        // no stderr line, bare Ok()==false: exactly the first real-GPU run's
        // RealDeviceSearch failure (the driver built the kernel and the
        // crypto matched, the engine just never believed it). The CUDA twin
        // checks the mismatch count itself and never had this bug.
        bool selftest_failed = false;
        if (clEnqueueNDRangeKernel(impl_->launch_q, impl_->kselftest, 1,
                                   nullptr, &global, &local, 0, nullptr,
                                   nullptr) != CL_SUCCESS or
            clFinish(impl_->launch_q) != CL_SUCCESS or
            clEnqueueReadBuffer(impl_->ctrl_q, d_mm, CL_TRUE, 0,
                                sizeof(cl_int), &zero, 0, nullptr,
                                nullptr) != CL_SUCCESS) {
            set_error("OpenCL self-test could not execute");
            selftest_failed = true;
        } else if (zero != 0) {
            set_error(std::format(
                "OpenCL self-test FAILED ({} mismatches)", (int)zero));
            selftest_failed = true;
        }
        clReleaseMemObject(d_mm);
        clReleaseMemObject(d_pubs);
        clReleaseMemObject(d_seeds);
        if (selftest_failed) {
            return;
        }
    }

    // ---- persistent state buffers
    cl_int r3 = 0;
    impl_->d_base24 =
        clCreateBuffer(impl_->context, CL_MEM_READ_ONLY, 24, nullptr, &r3);
    if (impl_->d_base24 != nullptr and r3 == CL_SUCCESS) {
        r3 = 0;
        impl_->d_state = clCreateBuffer(impl_->context, CL_MEM_READ_WRITE,
                                        sizeof(opencl::DeviceState), nullptr,
                                        &r3);
    }
    if (impl_->d_base24 == nullptr or impl_->d_state == nullptr or
        r3 != CL_SUCCESS) {
        set_error("OpenCL out of memory (state)");
        return;
    }
    ok_ = true;
    // One ready line on stderr (tests capture stderr; the runner prints its
    // own nicer device line on stdout in verbose mode).
    {
        char devname[128] = {};
        (void)clGetDeviceInfo(impl_->device, CL_DEVICE_NAME, sizeof(devname),
                              devname, nullptr);
        println(stderr, "ygg opencl: ready on {} ({} CUs, kernel built in {} ms)",
                devname[0] != '\0' ? devname : "unknown device",
                impl_->cu_count, build_ms);
    }
}

OpenclEngine::~OpenclEngine()
{
    try {
        Stop();
    } catch (...) {
        // A destructor must not let exceptions escape (std::terminate).
        // The catch path reports via std::fputs, which cannot throw -- unlike
        // the println inside Stop().
        std::fputs("ygg opencl: error while stopping the engine\n", stderr);
    }
    if (impl_ != nullptr) {
        if (impl_->ksearch != nullptr) {
            clReleaseKernel(impl_->ksearch);
        }
        if (impl_->kselftest != nullptr) {
            clReleaseKernel(impl_->kselftest);
        }
        if (impl_->program != nullptr) {
            clReleaseProgram(impl_->program);
        }
        if (impl_->d_tables != nullptr) {
            clReleaseMemObject(impl_->d_tables);
        }
        if (impl_->d_base24 != nullptr) {
            clReleaseMemObject(impl_->d_base24);
        }
        if (impl_->d_state != nullptr) {
            clReleaseMemObject(impl_->d_state);
        }
        if (impl_->launch_q != nullptr) {
            clReleaseCommandQueue(impl_->launch_q);
        }
        if (impl_->ctrl_q != nullptr) {
            clReleaseCommandQueue(impl_->ctrl_q);
        }
        if (impl_->context != nullptr) {
            clReleaseContext(impl_->context);
        }
        delete impl_;
        impl_ = nullptr;
    }
}

void OpenclEngine::Start(const EngineParams& params,
                         ThreadSafeQueue<Candidate>& out)
{
    if (not ok_) {
        return;
    }
    const auto start_fail = [this](const std::string_view msg) {
        ok_ = false;
        error_ = std::string(msg);
        impl_->started = false;
        println(stderr, "ygg opencl: start failed: {}", error_);
    };
    // zero the device state, then set the threshold field (offset 0) and
    // the seed base -- all through the launch queue so they are ordered
    // before the kernel enqueue itself.
    opencl::DeviceState zero{};
    const cl_uint th = params.threshold->load(std::memory_order_relaxed);
    const std::array<uint8_t, 24> base24 = params.seeds.base;
    if (clEnqueueWriteBuffer(impl_->launch_q, impl_->d_state, CL_TRUE, 0,
                             sizeof(opencl::DeviceState), &zero, 0, nullptr,
                             nullptr) != CL_SUCCESS or
        clEnqueueWriteBuffer(impl_->launch_q, impl_->d_state, CL_TRUE,
                             offsetof(opencl::DeviceState, threshold),
                             sizeof(th), &th, 0, nullptr,
                             nullptr) != CL_SUCCESS or
        clEnqueueWriteBuffer(impl_->launch_q, impl_->d_base24, CL_TRUE, 0,
                             24, base24.data(), 0, nullptr,
                             nullptr) != CL_SUCCESS) {
        start_fail("uploading the device state failed (clEnqueueWriteBuffer)");
        return;
    }

    // ---- grid geometry: local size 256 mirrors the CUDA launch; the
    // work-group count comes from the compute units scaled by how many
    // work-groups of the kernel's local-memory usage (the 30 KiB staged
    // comb window) fit into the device's local memory (OpenCL has no
    // occupancy calculator; the CUDA twin asks nvcc's). --blocks overrides.
    std::size_t local = 256;
    std::size_t kernel_max_wg = 0;
    std::size_t dev_max_wg = 0;
    cl_ulong dev_local = 0;
    (void)clGetKernelWorkGroupInfo(
        impl_->ksearch, impl_->device, CL_KERNEL_WORK_GROUP_SIZE,
        sizeof(kernel_max_wg), &kernel_max_wg, nullptr);
    (void)clGetDeviceInfo(impl_->device, CL_DEVICE_MAX_WORK_GROUP_SIZE,
                          sizeof(dev_max_wg), &dev_max_wg, nullptr);
    if (kernel_max_wg > 0) {
        local = std::min(local, kernel_max_wg);
    }
    if (dev_max_wg > 0) {
        local = std::min(local, dev_max_wg);
    }
    (void)clGetDeviceInfo(impl_->device, CL_DEVICE_LOCAL_MEM_SIZE,
                          sizeof(dev_local), &dev_local, nullptr);
    cl_ulong kernel_local = 0;
    (void)clGetKernelWorkGroupInfo(
        impl_->ksearch, impl_->device, CL_KERNEL_LOCAL_MEM_SIZE,
        sizeof(kernel_local), &kernel_local, nullptr);
    uint64_t blocks = params.gpu_blocks;
    if (blocks == 0) {
        uint32_t per_cu = 1;
        if (kernel_local > 0 and dev_local > kernel_local) {
            per_cu = (uint32_t)(dev_local / (kernel_local + 1024));
            per_cu = std::min<uint32_t>(per_cu, 4);
        }
        blocks = (uint64_t)(impl_->cu_count == 0 ? 1 : impl_->cu_count) *
                 per_cu;
        // CPU OpenCL runtimes (PoCL) execute control-queue commands on the
        // same thread pool as the kernels, and that pool is sized to the
        // reported CU count: a persistent kernel that fills the whole grid
        // starves the poller's state reads and the stop write (deadlock --
        // measured on PoCL 6.0). Leave one work-group of headroom on CPU
        // devices; real GPU drivers service queues with dedicated hardware
        // and keep the full grid.
        cl_device_type dtype = 0;
        (void)clGetDeviceInfo(impl_->device, CL_DEVICE_TYPE, sizeof(dtype),
                              &dtype, nullptr);
        if ((dtype & CL_DEVICE_TYPE_CPU) != 0 and blocks > 1) {
            blocks -= 1;
        }
    }
    if (blocks == 0) {
        blocks = 1;
    }
    const std::size_t global =
        (std::size_t)blocks * local;  // every work-item is one lane

    (void)clSetKernelArg(impl_->ksearch, 0, sizeof(cl_mem),
                         &impl_->d_tables);
    (void)clSetKernelArg(impl_->ksearch, 1, sizeof(cl_mem), &impl_->d_base24);
    (void)clSetKernelArg(impl_->ksearch, 2, sizeof(cl_mem), &impl_->d_state);

    impl_->stop.store(false, std::memory_order_relaxed);
    impl_->drained_hits = 0;
    const cl_int launch_rc =
        clEnqueueNDRangeKernel(impl_->launch_q, impl_->ksearch, 1, nullptr,
                               &global, &local, 0, nullptr, nullptr);
    if (launch_rc != CL_SUCCESS) {
        start_fail(std::format(
            "clEnqueueNDRangeKernel(search_kernel) failed ({}, global {}, "
            "local {})",
            (int)launch_rc, global, local));
        return;
    }
    impl_->started = true;

    impl_->poller = std::jthread([this, params, &out](const std::stop_token&
                                                          st) {
        opencl::DeviceState snap{};
        uint32_t pushed_threshold =
            params.threshold->load(std::memory_order_relaxed);
        while (not st.stop_requested()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            // keep the device hit threshold in sync with the runner's bar
            // (the runner raises it after every printed improvement)
            const uint32_t want =
                params.threshold->load(std::memory_order_relaxed);
            if (want != pushed_threshold) {
                (void)clEnqueueWriteBuffer(
                    impl_->ctrl_q, impl_->d_state, CL_TRUE,
                    offsetof(opencl::DeviceState, threshold), sizeof(want),
                    &want, 0, nullptr, nullptr);
                pushed_threshold = want;
            }
            if (clEnqueueReadBuffer(impl_->ctrl_q, impl_->d_state, CL_TRUE, 0,
                                    sizeof(opencl::DeviceState), &snap, 0,
                                    nullptr, nullptr) != CL_SUCCESS) {
                break;
            }
            impl_->attempts.store(snap.attempts, std::memory_order_relaxed);
            // drain new ring records: only complete generations (the exact
            // seq match guarantees the record was fully written); ring-wrap
            // resync exactly as the CUDA poller (see cuda_engine.cpp).
            if (snap.hit_count - impl_->drained_hits > opencl::kRingSize) {
                impl_->drained_hits = snap.hit_count - opencl::kRingSize;
            }
            while (impl_->drained_hits != snap.hit_count) {
                const uint32_t idx =
                    impl_->drained_hits & (opencl::kRingSize - 1);
                const opencl::HitRecord& h = snap.ring[idx];
                if (h.seq != 2u * impl_->drained_hits + 2u) {
                    break;  // record mid-write: retry on the next tick
                }
                if (h.zero_bits >= params.threshold->load()) {
                    Candidate c{};
                    c.seed.bytes = h.seed;
                    c.public_key.bytes = h.pub;
                    c.zero_bits = h.zero_bits;
                    crypto::addr_for_key(h.pub, c.addr.bytes);
                    if (params.ipv6_nice) {
                        c.ipv6_zero_blocks =
                            crypto::address_zero_blocks(c.addr.bytes);
                    }
                    out.push_back(c);
                }
                ++impl_->drained_hits;
            }
            // stop conditions
            if (impl_->stop.load(std::memory_order_relaxed)) {
                break;
            }
        }
    });
}

void OpenclEngine::Stop()
{
    if (not ok_ or not impl_->started) {
        return;
    }
    impl_->stop.store(true, std::memory_order_relaxed);
    const cl_uint one = 1;
    (void)clEnqueueWriteBuffer(impl_->ctrl_q, impl_->d_state, CL_TRUE,
                               offsetof(opencl::DeviceState, stop), sizeof(one),
                               &one, 0, nullptr, nullptr);
    if (impl_->poller.joinable()) {
        impl_->poller.request_stop();
        impl_->poller.join();
    }
    // Bounded wait for the persistent kernel (poll, do not block forever):
    // a marker queued behind the kernel on the launch queue completes only
    // after the kernel does; poll its event status for up to ~5 s. An
    // OpenCL clFinish() would block indefinitely on a stuck kernel.
    cl_event marker = nullptr;
    bool stopped = false;
    if (clEnqueueMarkerWithWaitList(impl_->launch_q, 0, nullptr, &marker) ==
        CL_SUCCESS) {
        for (int i = 0; i < 500 and not stopped; ++i) {  // up to ~5 s
            cl_int status = 0;
            if (clGetEventInfo(marker, CL_EVENT_COMMAND_EXECUTION_STATUS,
                               sizeof(status), &status, nullptr) ==
                    CL_SUCCESS and
                status == CL_COMPLETE) {
                stopped = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        if (marker != nullptr) {
            clReleaseEvent(marker);
        }
    }
    if (not stopped) {
        println(stderr,
                "ygg opencl: search kernel did not stop within 5s; "
                "abandoning the queue");
    }
    impl_->started = false;
}

uint64_t OpenclEngine::Attempts() const
{
    return impl_->attempts.load(std::memory_order_relaxed);
}

}  // namespace ygg_genkeys
