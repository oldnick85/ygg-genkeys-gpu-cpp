/// \file
/// \brief CUDA backend implementation (host side only; kernel launches come
/// from kernels.cu via extern "C" wrappers).
#include "cuda_engine.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <format>
#include <thread>

#include <cuda_runtime.h>

#include "ygg_genkeys/address.hpp"
#include "../../core/ed25519.hpp"
#include "../cpu_engine.hpp"
#include "cuda_state.hpp"
#include "../../util/print.hpp"

extern "C"
{
// from kernels.cu (nvcc object)
cudaError_t ygg_launch_search(cudaStream_t stream, unsigned blocks,
                               unsigned threads, const void* tables,
                               const void* base24, void* state);
cudaError_t ygg_launch_selftest(cudaStream_t stream, unsigned blocks,
                                 unsigned threads, const void* tables,
                                 const void* seeds, const void* pubs, int n,
                                 void* mismatches);
cudaError_t ygg_search_max_blocks(unsigned threads, unsigned* out);
}

namespace ygg_genkeys
{

bool CudaAvailable()
{
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess or count <= 0) {
        return false;
    }
    return true;
}

bool CudaProbe(std::string& name_out, int* sm_count)
{
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess or count <= 0) {
        return false;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        return false;
    }
    name_out = prop.name;
    *sm_count = prop.multiProcessorCount;
    return true;
}

struct CudaEngine::Impl
{
    const crypto::CombTables* tables = nullptr;
    crypto::CombTables* d_tables = nullptr;
    uint8_t* d_base24 = nullptr;
    cuda::DeviceState* d_state = nullptr;
    cuda::DeviceState shadow{};       // last observed host copy
    std::atomic<uint64_t> attempts{0};
    std::atomic<bool> stop{false};
    std::jthread poller;
    cudaStream_t stream = nullptr;
    uint32_t drained_hits = 0;
    bool started = false;
};

CudaEngine::CudaEngine()
{
    impl_ = new Impl;
    auto set_error = [this](const std::string_view msg) {
        error_ = std::string(msg);
        ok_ = false;
    };

    if (not CudaAvailable()) {
        set_error("no CUDA device visible to this process");
        return;
    }

    if (cudaSetDevice(0) != cudaSuccess) {
        set_error("cudaSetDevice failed");
        return;
    }
    impl_->tables = &HostTables();

    // ---- device-side self-test on the golden vectors
    {
        // Self-test vectors: RFC 8032 (5.1.5) tests 1-3, seed -> public key.
        // TWO PARALLEL TIGHTLY-PACKED buffers: the kernel indexes the device
        // buffers as seeds + 32*i / pubs + 32*i, so each upload must be
        // exactly 32*n contiguous bytes of ONE kind. (The first real-GPU
        // run shipped an interleaved {seed,pub} struct through a flat
        // 32*n-byte copy, so BOTH buffers received [seed0|pub0|seed1] and
        // the self-test failed 3/3 with "3 mismatches".)
        static constexpr std::array<std::array<uint8_t, 32>, 3> kSeeds{{
            {{0x9d, 0x61, 0xb1, 0x9d, 0xef, 0xfd, 0x5a, 0x60, 0xba, 0x84,
              0x4a, 0xf4, 0x92, 0xec, 0x2c, 0xc4, 0x44, 0x49, 0xc5, 0x69,
              0x7b, 0x32, 0x69, 0x19, 0x70, 0x3b, 0xac, 0x03, 0x1c, 0xae,
              0x7f, 0x60}},
            {{0x4c, 0xcd, 0x08, 0x9b, 0x28, 0xff, 0x96, 0xda, 0x9d, 0xb6,
              0xc3, 0x46, 0xec, 0x11, 0x4e, 0x0f, 0x5b, 0x8a, 0x31, 0x9f,
              0x35, 0xab, 0xa6, 0x24, 0xda, 0x8c, 0xf6, 0xed, 0x4f, 0xb8,
              0xa6, 0xfb}},
            {{0xc5, 0xaa, 0x8d, 0xf4, 0x3f, 0x9f, 0x83, 0x7b, 0xed, 0xb7,
              0x44, 0x2f, 0x31, 0xdc, 0xb7, 0xb1, 0x66, 0xd3, 0x85, 0x35,
              0x07, 0x6f, 0x09, 0x4b, 0x85, 0xce, 0x3a, 0x2e, 0x0b, 0x44,
              0x58, 0xf7}},
        }};
        static constexpr std::array<std::array<uint8_t, 32>, 3> kPubs{{
            {{0xd7, 0x5a, 0x98, 0x01, 0x82, 0xb1, 0x0a, 0xb7, 0xd5, 0x4b,
              0xfe, 0xd3, 0xc9, 0x64, 0x07, 0x3a, 0x0e, 0xe1, 0x72, 0xf3,
              0xda, 0xa6, 0x23, 0x25, 0xaf, 0x02, 0x1a, 0x68, 0xf7, 0x07,
              0x51, 0x1a}},
            {{0x3d, 0x40, 0x17, 0xc3, 0xe8, 0x43, 0x89, 0x5a, 0x92, 0xb7,
              0x0a, 0xa7, 0x4d, 0x1b, 0x7e, 0xbc, 0x9c, 0x98, 0x2c, 0xcf,
              0x2e, 0xc4, 0x96, 0x8c, 0xc0, 0xcd, 0x55, 0xf1, 0x2a, 0xf4,
              0x66, 0x0c}},
            {{0xfc, 0x51, 0xcd, 0x8e, 0x62, 0x18, 0xa1, 0xa3, 0x8d, 0xa4,
              0x7e, 0xd0, 0x02, 0x30, 0xf0, 0x58, 0x08, 0x16, 0xed, 0x13,
              0xba, 0x33, 0x03, 0xac, 0x5d, 0xeb, 0x91, 0x15, 0x48, 0x90,
              0x80, 0x25}},
        }};
        static_assert(sizeof(kSeeds) == 3 * sizeof(kSeeds[0]),
                      "self-test seeds must be packed");
        static_assert(sizeof(kPubs) == 3 * sizeof(kPubs[0]),
                      "self-test pubs must be packed");

        const int n = (int)kSeeds.size();
        uint8_t* d_seeds = nullptr;
        uint8_t* d_pubs = nullptr;
        int* d_mm = nullptr;
        const bool fail = cudaMalloc(&d_seeds, 32 * (size_t)n) != cudaSuccess or
                          cudaMalloc(&d_pubs, 32 * (size_t)n) != cudaSuccess or
                          cudaMalloc(&d_mm, sizeof(int)) != cudaSuccess;
        if (fail) {
            cudaFree(d_seeds);
            cudaFree(d_pubs);
            cudaFree(d_mm);
            set_error("CUDA out of memory (self-test)");
            return;
        }
        cudaMemset(d_mm, 0, sizeof(int));
        cudaMemcpy(d_seeds, kSeeds.data(), 32 * (size_t)n, cudaMemcpyHostToDevice);
        cudaMemcpy(d_pubs, kPubs.data(), 32 * (size_t)n, cudaMemcpyHostToDevice);
        // tables must be uploaded first
        if (cudaMalloc(&impl_->d_tables, sizeof(crypto::CombTables)) !=
            cudaSuccess) {
            set_error("CUDA out of memory (tables)");
            cudaFree(d_seeds);
            cudaFree(d_pubs);
            cudaFree(d_mm);
            return;
        }
        cudaMemcpy(impl_->d_tables, impl_->tables, sizeof(crypto::CombTables),
                   cudaMemcpyHostToDevice);
        ygg_launch_selftest(nullptr, (unsigned)n, 1u, impl_->d_tables,
                            d_seeds, d_pubs, n, d_mm);
        cudaDeviceSynchronize();
        int mm = 0;
        cudaMemcpy(&mm, d_mm, sizeof(int), cudaMemcpyDeviceToHost);
        cudaFree(d_seeds);
        cudaFree(d_pubs);
        cudaFree(d_mm);
        if (mm != 0) {
            error_ = std::format("CUDA self-test FAILED ({} mismatches)", mm);
            ok_ = false;
            return;
        }
    }

    // ---- persistent state buffers
    if (cudaMalloc(&impl_->d_base24, 24) != cudaSuccess or
        cudaMalloc(&impl_->d_state, sizeof(cuda::DeviceState)) != cudaSuccess) {
        set_error("CUDA out of memory (state)");
        return;
    }
    if (cudaStreamCreateWithFlags(&impl_->stream, cudaStreamNonBlocking) !=
        cudaSuccess) {
        // Non-blocking is essential: the search kernel runs indefinitely on
        // this stream, and the host snapshots/updates below use synchronous
        // memcpys on the legacy stream. With a blocking stream those copies
        // would implicitly wait for the (never-finishing) kernel: deadlock.
        set_error("cudaStreamCreate failed");
        return;
    }
    ok_ = true;
}

CudaEngine::~CudaEngine()
{
    try {
        Stop();
    } catch (...) {
        // A destructor must not let exceptions escape (std::terminate).
        // The catch path reports via std::fputs, which cannot throw -- unlike
        // the println inside Stop().
        std::fputs("ygg cuda: error while stopping the engine\n", stderr);
    }
    if (impl_ != nullptr) {
        if (impl_->stream != nullptr) {
            cudaStreamDestroy(impl_->stream);
        }
        cudaFree(impl_->d_tables);
        cudaFree(impl_->d_base24);
        cudaFree(impl_->d_state);
        delete impl_;
        impl_ = nullptr;
    }
}

void CudaEngine::Start(const EngineParams& params,
                       ThreadSafeQueue<Candidate>& out)
{
    if (not ok_) {
        return;
    }
    // zero the device state, then set the threshold field (offset 0)
    cudaMemset(impl_->d_state, 0, sizeof(cuda::DeviceState));
    const uint32_t th = params.threshold->load(std::memory_order_relaxed);
    cudaMemcpy(impl_->d_state, &th, 4, cudaMemcpyHostToDevice);

    const std::array<uint8_t, 24> base24 = params.seeds.base;
    cudaMemcpy(impl_->d_base24, base24.data(), 24, cudaMemcpyHostToDevice);

    // grid size: the kernel stages a 30 KiB comb window row in shared
    // memory, so the resident blocks per SM are shared-memory bound (2-3 on
    // consumer parts); ask the occupancy calculator for the wave size
    // instead of guessing. --blocks still overrides everything.
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    unsigned blocks = params.gpu_blocks;
    if (blocks == 0) {
        unsigned per_sm = 0;
        if (ygg_search_max_blocks(256u, &per_sm) != cudaSuccess or
            per_sm == 0) {
            per_sm = 1u;
        }
        blocks = (unsigned)prop.multiProcessorCount * per_sm;
    }
    blocks = (blocks == 0) ? 128u : blocks;
    const unsigned threads = 256u;

    impl_->stop.store(false, std::memory_order_relaxed);
    impl_->started = true;
    impl_->drained_hits = 0;
    if (ygg_launch_search(impl_->stream, blocks, threads, impl_->d_tables,
                          impl_->d_base24, impl_->d_state) != cudaSuccess) {
        return;
    }

    impl_->poller = std::jthread([this, params, &out](const std::stop_token& st) {
        cuda::DeviceState snap{};
        uint32_t pushed_threshold =
            params.threshold->load(std::memory_order_relaxed);
        while (not st.stop_requested()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            // keep the device hit threshold in sync with the runner's bar
            // (the runner raises it after every printed improvement)
            const uint32_t want =
                params.threshold->load(std::memory_order_relaxed);
            if (want != pushed_threshold) {
                cudaMemcpy((uint8_t*)impl_->d_state +
                               offsetof(cuda::DeviceState, threshold),
                           &want, 4, cudaMemcpyHostToDevice);
                pushed_threshold = want;
            }
            cudaMemcpy(&snap, impl_->d_state, sizeof(cuda::DeviceState),
                       cudaMemcpyDeviceToHost);
            impl_->attempts.store(snap.attempts, std::memory_order_relaxed);
            // drain new ring records: only complete generations (the exact
            // seq match guarantees the record was fully written)
            //
            // Ring-wrap resync: if the producer got more than kRingSize
            // hits ahead of our drain cursor, the records in between were
            // overwritten and are unrecoverable; without the resync the
            // cursor's slot would forever hold a newer generation's seq,
            // the exact-match check would fail every tick, and the drain
            // would freeze permanently (dropping every later hit).
            if (snap.hit_count - impl_->drained_hits > cuda::kRingSize) {
                impl_->drained_hits = snap.hit_count - cuda::kRingSize;
            }
            while (impl_->drained_hits != snap.hit_count) {
                const uint32_t idx =
                    impl_->drained_hits & (cuda::kRingSize - 1);
                const cuda::HitRecord& h = snap.ring[idx];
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

void CudaEngine::Stop()
{
    if (not ok_ or not impl_->started) {
        return;
    }
    impl_->stop.store(true, std::memory_order_relaxed);
    static const uint32_t kOne = 1;
    const cudaError_t wrc =
        cudaMemcpy((uint8_t*)impl_->d_state +
                       offsetof(ygg_genkeys::cuda::DeviceState, stop),
                   &kOne, 4, cudaMemcpyHostToDevice);
    if (wrc != cudaSuccess) {
        println(stderr, "ygg cuda: writing the stop flag failed: {}",
                cudaGetErrorString(wrc));
    }
    if (impl_->poller.joinable()) {
        impl_->poller.request_stop();
        impl_->poller.join();
    }
    // Bounded wait for the persistent kernel (poll, do not block forever):
    // every thread re-reads state->stop each attempt, so the kernel exits
    // promptly; a non-terminating wait here would hang the whole process.
    bool stopped = false;
    for (int i = 0; i < 500 and not stopped; ++i) {  // up to ~5 s
        stopped = (cudaStreamQuery(impl_->stream) == cudaSuccess);
        if (not stopped) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    }
    if (not stopped) {
        println(stderr,
                "ygg cuda: search kernel did not stop within 5s "
                "(stop write rc={}); abandoning the stream",
                (int)wrc);
    }
    impl_->started = false;
}

uint64_t CudaEngine::Attempts() const
{
    return impl_->attempts.load(std::memory_order_relaxed);
}

}  // namespace ygg_genkeys
