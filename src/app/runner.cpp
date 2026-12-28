/// \file
/// \brief Application loop implementation.
#include "runner.hpp"

#include <algorithm>
#include <print>
#include <random>
#include <utility>

#include "ygg_genkeys/address.hpp"

#include "../engine/cpu_engine.hpp"
#if defined(YGG_HAVE_CUDA)
#include "../engine/cuda/cuda_engine.hpp"
#endif
#include "../util/format.hpp"

namespace ygg_genkeys
{

namespace
{
SeedSequence RandomSeedSequence()
{
    SeedSequence seq{};
    // std::random_device on Linux is backed by getrandom(2): a CSPRNG.
    std::random_device rd;
    for (size_t i = 0; i < 6; ++i) {
        const uint32_t w = rd();
        for (int b = 0; b < 4; ++b) {
            seq.base[i * 4 + b] = (uint8_t)(w >> (8 * b));
        }
    }
    return seq;
}
}  // namespace

Runner::Runner(Settings settings) : settings_(std::move(settings))
{
    threshold_.store(settings_.min_zero_bits, std::memory_order_relaxed);
}

Runner::~Runner() = default;

bool Runner::EngineSelectionMessage()
{
    const std::string name = engine_->Name();
    if (settings_.verbose) {
        std::println("Engine: {}", name);
    }
    return true;
}

int Runner::Run()
{
    // ---- engine setup
    EngineParams params{};
    params.seeds = RandomSeedSequence();
    params.threads =
        settings_.threads_count == 0
            ? std::max(1u, std::thread::hardware_concurrency())
            : settings_.threads_count;
    params.threshold = &threshold_;
    params.ipv6_nice = settings_.ipv6_nice;
    params.gpu_blocks = settings_.gpu_blocks;

#if !defined(YGG_HAVE_CUDA)
    if (settings_.engine == EngineKind::Gpu) {
        std::println(stderr,
            "warning: --gpu requested but this binary was built without "
            "CUDA support (nvcc was not available at configure time); "
            "using the CPU backend");
    }
#endif

#if defined(YGG_HAVE_CUDA)
    const bool want_gpu = settings_.engine != EngineKind::Cpu;
    if (want_gpu) {
        auto gpu = std::make_unique<CudaEngine>();
        if (gpu->Ok()) {
            engine_ = std::move(gpu);
            if (settings_.verbose) {
                std::string name;
                int sms = 0;
                if (CudaProbe(name, &sms)) {
                    std::println("CUDA device: {} ({} SMs)", name, sms);
                }
            }
        } else if (settings_.engine == EngineKind::Gpu) {
            std::println(stderr, "error: CUDA backend unavailable: {}",
                         gpu->Error());
            return 1;
        } else {
            std::println("CUDA unavailable ({}); falling back to CPU",
                         gpu->Error());
        }
    }
#endif
    if (not engine_) {
        engine_ = std::make_unique<CpuEngine>(HostTables());
    }
    if (not EngineSelectionMessage()) {
        return 1;
    }

    if (settings_.verbose) {
        std::println("Threads: {} (engine: {})", params.threads,
                     engine_->Name());
    } else {
        std::println("Threads: {}", params.threads);
    }

    start_ = std::chrono::steady_clock::now();
    engine_->Start(params, queue_);

    constexpr auto kPoll = std::chrono::milliseconds(100);
    while (not stop_.load(std::memory_order_relaxed)) {
        std::this_thread::sleep_for(kPoll);

        // drain the hit queue
        bool improved = false;
        while (auto hit = queue_.try_pop_front()) {
            if ((*hit).IsBetter(best_, settings_.ipv6_nice)) {
                best_ = *hit;
                improved = true;
            }
        }
        if (improved) {
            PrintBest();
        }

        // timeout
        if (settings_.max_duration != 0) {
            const auto elapsed = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - start_);
            if (elapsed.count() >= settings_.max_duration) {
                stop_.store(true, std::memory_order_relaxed);
            }
        }
        // target reached
        if (settings_.target_leading_zeros != 0 and
            best_.zero_bits >= settings_.target_leading_zeros) {
            stop_.store(true, std::memory_order_relaxed);
        }
    }

    engine_->Stop();
    return 0;
}

void Runner::PrintBest()
{
    // raise the hit threshold to "strictly better than the current best"
    threshold_.store(best_.zero_bits + 1, std::memory_order_relaxed);

    const auto now = std::chrono::steady_clock::now();
    const auto duration =
        std::chrono::duration_cast<std::chrono::duration<double>>(now -
                                                                  start_);
    const uint64_t attempts = engine_->Attempts();
    if (attempts > 0) {
        std::println("----- {} --- {} keys tried",
                     format_duration_go_style(duration), attempts);
    }
    if (settings_.verbose) {
        const double secs = duration.count();
        if (secs > 0) {
            std::println("----- generation speed {:.0f} keys per second",
                         (double)attempts / secs);
        }
        std::println("----- best z={}", best_.zero_bits);
    }

    // SecretKey display convention of the old tool: hex of seed || pub.
    SecretKey sk{};
    std::ranges::copy(best_.seed.bytes, sk.bytes.begin());
    std::ranges::copy(best_.public_key.bytes, sk.bytes.begin() + 32);
    std::println("Priv: {}", sk.ToHex());
    std::println("Pub: {}", best_.public_key.ToHex());
    const auto addr = AddrForKey(best_.public_key);
    best_.addr = addr;
    std::println("IP: {}", AddrToString(addr));
    if (settings_.print_subnet) {
        std::println("Subnet: {}", SubnetToString(SubnetForKey(best_.public_key)));
    }
}

}  // namespace ygg_genkeys
