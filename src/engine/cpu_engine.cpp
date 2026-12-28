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
    uint32_t attempt = 0;
    while (not stoken.stop_requested()) {
        const Seed seed = seeds.Make(lane, attempt);
        PublicKey pub{};
        crypto::ed25519_pub(pub.bytes, seed.bytes, tables_);
        const uint32_t z = crypto::leading_zero_bits(pub.bytes);
        attempts_.fetch_add(1, std::memory_order_relaxed);

        IPv6Address addr{};
        uint32_t blocks = 0;
        if (params_.ipv6_nice) {
            crypto::addr_for_key(pub.bytes, addr.bytes);
            blocks = crypto::address_zero_blocks(addr.bytes);
        }
        if (IsHit(z, *params_.threshold, params_.ipv6_nice, blocks)) {
            Candidate c{};
            c.seed = seed;
            c.public_key = pub;
            c.addr = addr;
            c.zero_bits = z;
            if (params_.ipv6_nice) {
                c.ipv6_zero_blocks = blocks;
            }
            out_->push_back(c);
        }
        ++attempt;  // wraps at 2^32; see docs/security notes
    }
}

}  // namespace ygg_genkeys
