/// \file
/// \brief CPU backend implementation.
#include "cpu_engine.hpp"

namespace ygg_genkeys
{

const crypto::CombTables& HostTables()
{
    static const crypto::CombTables tables = [] {
        crypto::CombTables t{};
        crypto::build_comb_tables(t);
        return t;
    }();
    return tables;
}

CpuEngine::CpuEngine(const crypto::CombTables& tables) : tables_(tables) {}

CpuEngine::~CpuEngine()
{
    Stop();
}

void CpuEngine::Start(const EngineParams& params,
                       ThreadSafeQueue<Candidate>& out)
{
    params_ = params;
    out_ = &out;
    workers_.reserve(params.threads);
    for (uint32_t lane = 0; lane < params.threads; ++lane) {
        workers_.emplace_back(
            [this, lane](const std::stop_token& stoken) { WorkerLoop(lane, stoken); });
    }
    started_ = true;
}

void CpuEngine::Stop()
{
    for (auto& w : workers_) {
        w.request_stop();
    }
    for (auto& w : workers_) {
        if (w.joinable()) {
            w.join();
        }
    }
    workers_.clear();
    started_ = false;
}

uint64_t CpuEngine::Attempts() const
{
    return attempts_.load(std::memory_order_relaxed);
}

void CpuEngine::WorkerLoop(uint32_t lane, const std::stop_token& stoken)
{
    const SeedSequence& seeds = params_.seeds;
    // Keygen in batches: one Montgomery batch inversion per kKeygenBatch
    // keys instead of a standalone fe_invert per key.
    constexpr int kBatch = crypto::kKeygenBatch;
    std::array<std::array<uint8_t, 32>, kBatch> seed_bytes{};
    std::array<std::array<uint8_t, 32>, kBatch> pub_bytes{};
    uint32_t attempt = 0;
    while (not stoken.stop_requested()) {
        for (int j = 0; j < kBatch; ++j) {
            seed_bytes[j] = seeds.Make(lane, attempt + (uint32_t)j).bytes;
        }
        crypto::ed25519_pub_batch(pub_bytes.data(), seed_bytes.data(),
                                  kBatch, tables_);
        attempts_.fetch_add(kBatch, std::memory_order_relaxed);

        // The threshold is still read per key (the runner may raise it
        // after every hit), so the batch changes nothing about which
        // candidates are reported.
        for (int j = 0; j < kBatch; ++j) {
            const uint32_t z = crypto::leading_zero_bits(pub_bytes[j]);

            IPv6Address addr{};
            uint32_t blocks = 0;
            if (params_.ipv6_nice) {
                crypto::addr_for_key(pub_bytes[j], addr.bytes);
                blocks = crypto::address_zero_blocks(addr.bytes);
            }
            if (IsHit(z, *params_.threshold, params_.ipv6_nice, blocks)) {
                Candidate c{};
                c.seed.bytes = seed_bytes[j];
                c.public_key.bytes = pub_bytes[j];
                c.addr = addr;
                c.zero_bits = z;
                if (params_.ipv6_nice) {
                    c.ipv6_zero_blocks = blocks;
                }
                out_->push_back(c);
            }
        }
        attempt += kBatch;  // wraps at 2^32; see docs/security notes
    }
}

}  // namespace ygg_genkeys
