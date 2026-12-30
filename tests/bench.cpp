/// \file
/// \brief Micro benchmarks: SHA-512, ed25519 keygen, CPU engine rate.
///
/// Usage: ygg_genkeys_bench [seconds]
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <thread>

#include "ygg_genkeys/address.hpp"

#include "../src/engine/cpu_engine.hpp"
#include "../src/util/print.hpp"
#include "../src/util/queue.hpp"

#if defined(YGG_HAVE_CUDA)
#include "../src/engine/cuda/cuda_engine.hpp"
#endif
#if defined(YGG_HAVE_OPENCL)
#include "../src/engine/opencl/opencl_engine.hpp"
#endif


using namespace ygg_genkeys;

namespace
{
double now_secs()
{
    return std::chrono::duration<double>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

int run_benchmarks(int argc, char** argv)
{
    double secs = 1.0;
    if (argc > 1) {
        char* end = nullptr;
        const double parsed = std::strtod(argv[1], &end);
        if (end != argv[1] and *end == '\0' and parsed > 0) {
            secs = parsed;
        }
    }
    println("ygg-genkeys-gpu-cpp micro-benchmarks ({}s per test)",
            secs);

    // ---- SHA-512 of 32-byte messages
    {
        std::array<uint8_t, 32> seed{};
        for (int i = 0; i < 32; ++i) seed[i] = (uint8_t)i;
        std::array<uint8_t, 64> out{};
        uint64_t n = 0;
        const double t0 = now_secs();
        while (now_secs() - t0 < secs) {
            for (int i = 0; i < 4096; ++i) {
                crypto::sha512(seed.data(), 32, out);
                seed[0] = out[0];
            }
            n += 4096;
        }
        const double dt = now_secs() - t0;
        println("sha512(32B)      : {:8.2f} Mhashes/s  ({} total)",
               static_cast<double>(n) / dt / 1e6, n);
    }

    // ---- ed25519 keygen single-thread
    {
        const crypto::CombTables& tab = HostTables();
        std::array<uint8_t, 32> seed{};
        std::array<uint8_t, 32> pub{};
        for (int i = 0; i < 32; ++i) seed[i] = (uint8_t)i;
        uint64_t n = 0;
        const double t0 = now_secs();
        while (now_secs() - t0 < secs) {
            for (int i = 0; i < 256; ++i) {
                crypto::ed25519_pub(pub, seed, tab);
                seed[31] = pub[0];
            }
            n += 256;
        }
        const double dt = now_secs() - t0;
        println("ed25519 keygen   : {:8.2f} Mkeys/s (1 thread, {} total)",
               static_cast<double>(n) / dt / 1e6, n);
    }

    // ---- ed25519 keygen single-thread, batched inversion (16 per batch)
    {
        const crypto::CombTables& tab = HostTables();
        constexpr int kBatch = crypto::kKeygenBatch;
        std::array<std::array<uint8_t, 32>, kBatch> seeds{};
        std::array<std::array<uint8_t, 32>, kBatch> pubs{};
        for (int j = 0; j < kBatch; ++j) {
            seeds[j].fill((uint8_t)(j + 1));
        }
        uint64_t n = 0;
        const double t0 = now_secs();
        while (now_secs() - t0 < secs) {
            for (int i = 0; i < 16; ++i) {
                crypto::ed25519_pub_batch(pubs.data(), seeds.data(), kBatch,
                                          tab);
                seeds[0][31] = pubs[0][0];
            }
            n += 16 * (uint64_t)kBatch;
        }
        const double dt = now_secs() - t0;
        println("ed25519 keygen(b) : {:8.2f} Mkeys/s (1 thread, batched, {} total)",
               static_cast<double>(n) / dt / 1e6, n);
    }

    // ---- field sqrt of a ratio (the point-decoding path; one full-size
    // exponentiation, the same cost class as a standalone inversion)
    {
        std::array<uint8_t, 32> ub{}, vb{};
        for (int i = 0; i < 32; ++i) {
            ub[i] = (uint8_t)(i * 7 + 1);
            vb[i] = (uint8_t)(i * 13 + 5);
        }
        crypto::Fe25519 root{};
        uint64_t n = 0;
        const double t0 = now_secs();
        while (now_secs() - t0 < secs) {
            for (int i = 0; i < 256; ++i) {
                (void)crypto::fe_sqrt_ratio(root, crypto::fe_from_bytes(ub),
                                             crypto::fe_from_bytes(vb));
                ub[0] = (uint8_t)(ub[0] + 1u);
                vb[1] = (uint8_t)(vb[1] + 3u);
            }
            n += 256;
        }
        const double dt = now_secs() - t0;
        println("fe sqrt(u/v)     : {:8.2f} Mops/s ({} total)",
               static_cast<double>(n) / dt / 1e6, n);
    }

    // ---- CPU engine throughput
    {
        const unsigned threads =
            std::max(1u, std::thread::hardware_concurrency());
        std::atomic<uint32_t> threshold{40};  // suppress hit I/O noise
        CpuEngine engine(HostTables());
        ThreadSafeQueue<Candidate> queue;
        EngineParams params;
        params.seeds = SeedSequence{};
        params.threads = threads;
        params.threshold = &threshold;
        engine.Start(params, queue);
        std::this_thread::sleep_for(
            std::chrono::duration<double>(secs));
        engine.Stop();
        // drain
        while (queue.try_pop_front()) {
        }
        println("cpu engine       : {:8.2f} Mkeys/s ({} threads)",
               static_cast<double>(engine.Attempts()) / secs / 1e6,
               threads);
    }

#if defined(YGG_HAVE_CUDA)
    // ---- GPU engine throughput (CUDA builds; needs a visible device)
    {
        CudaEngine engine;
        if (not engine.Ok()) {
            println("gpu engine       : unavailable ({})",
                    engine.Error());
        } else {
            std::string name;
            int sms = 0;
            CudaProbe(name, &sms);
            std::atomic<uint32_t> threshold{40};  // suppress hit I/O noise
            ThreadSafeQueue<Candidate> queue;
            EngineParams params;
            params.seeds = SeedSequence{};
            params.threads = 1;
            params.threshold = &threshold;
            engine.Start(params, queue);
            std::this_thread::sleep_for(
                std::chrono::duration<double>(secs));
            engine.Stop();
            while (queue.try_pop_front()) {
            }
            println("gpu engine       : {:8.2f} Mkeys/s ({}, {} SMs)",
                   static_cast<double>(engine.Attempts()) / secs / 1e6,
                   name, sms);
        }
    }
#endif
#if defined(YGG_HAVE_OPENCL)
    // ---- OpenCL engine throughput (OpenCL builds; needs a visible device)
    {
        OpenclEngine engine;
        if (not engine.Ok()) {
            println("opencl engine   : unavailable ({})",
                    engine.Error());
        } else {
            std::string name;
            uint32_t cus = 0;
            OpenclProbe(name, &cus);
            std::atomic<uint32_t> threshold{40};  // suppress hit I/O noise
            ThreadSafeQueue<Candidate> queue;
            EngineParams params;
            params.seeds = SeedSequence{};
            params.threads = 1;
            params.threshold = &threshold;
            engine.Start(params, queue);
            std::this_thread::sleep_for(
                std::chrono::duration<double>(secs));
            engine.Stop();
            while (queue.try_pop_front()) {
            }
            println("opencl engine   : {:8.2f} Mkeys/s ({}, {} CUs)",
                   static_cast<double>(engine.Attempts()) / secs / 1e6,
                   name, cus);
        }
    }
#endif
    return 0;
}
}  // namespace

int main(int argc, char** argv)
{
    try {
        return run_benchmarks(argc, argv);
    } catch (const std::exception& e) {
        // The catch path reports via std::fputs, which cannot throw.
        std::fputs("error: unhandled exception: ", stderr);
        std::fputs(e.what(), stderr);
        std::fputc('\n', stderr);
        return 2;
    } catch (...) {
        std::fputs("error: unknown exception\n", stderr);
        return 2;
    }
}
