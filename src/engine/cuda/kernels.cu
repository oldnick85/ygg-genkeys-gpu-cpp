/// \file
/// \brief The CUDA search kernel and its launchers.
///
/// Compiled by nvcc for the GPU. ALSO compiled by plain C++ compilers in
/// host-simulation mode (-DYGG_CUDA_HOST_SIM, see cuda_compat.hpp) so the
/// kernel logic is testable without NVIDIA hardware.
#include "cuda_compat.hpp"

#include <array>
#include <cstdint>
#include <cstring>

#include "cuda_state.hpp"
#include "../../core/portable.hpp"  // YGG_HD for the kernel-side helpers
#include "../../core/ed25519.hpp"
#include "../../core/ygg_address.hpp"

namespace ygg_genkeys::cuda
{

namespace
{
/// Build the seed for (lane, attempt): base24 || lane || attempt.
// YGG_HD: nvcc treats an unannotated function in a .cu file as __host__-only,
// so calling it from a __global__ kernel is an error.
YGG_HD inline void make_seed(std::array<uint8_t, 32>& seed,
                             const uint8_t* base24,
                             uint32_t lane, uint32_t attempt)
{
    for (int i = 0; i < 24; ++i) {
        seed[i] = base24[i];
    }
    seed[24] = (uint8_t)(lane & 0xff);
    seed[25] = (uint8_t)(lane >> 8);
    seed[26] = (uint8_t)(lane >> 16);
    seed[27] = (uint8_t)(lane >> 24);
    seed[28] = (uint8_t)(attempt & 0xff);
    seed[29] = (uint8_t)(attempt >> 8);
    seed[30] = (uint8_t)(attempt >> 16);
    seed[31] = (uint8_t)(attempt >> 24);
}

YGG_HD inline bool bytes_equal(const uint8_t* a, const uint8_t* b, int n)
{
    for (int i = 0; i < n; ++i) {
        if (a[i] != b[i]) {
            return false;
        }
    }
    return true;
}
}  // namespace

/// Persistent search kernel: each thread owns one lane and loops attempts
/// until the host sets state->stop. Hits are written to the ring.
///
/// The keygen of one lane-batch (crypto::kKeygenBatch keys) runs in three
/// phases:
///   A. seed -> clamped scalar (SHA-512 + clamp);
///   B. the fixed-base scalar multiplication as a radix-8 comb: the block
///      cooperatively stages each 256-entry window row (30 KiB, one GePrecomp
///      per digit value) in shared memory, and every thread mixes its
///      per-key digits out of shared memory (7 fe_mul per digit via
///      ge_madd) -- the table traffic per block is 32 rows per batch instead
///      of one global-memory read per (key, window);
///   C. one Montgomery batch inversion per lane-batch plus the encoding.
/// The per-lane point scratch (the pts array) lives in local memory; halve
/// crypto::kKeygenBatch in ed25519.hpp if a GPU ever shows local-memory
/// pressure.
YGG_KERNEL void search_kernel(const crypto::CombTables* tables,
                              const uint8_t* base24, DeviceState* state)
{
    const uint32_t lane = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t tid = threadIdx.x;
    uint32_t threshold = state->threshold;
    uint32_t attempt = 0;
    uint32_t pending = 0;  // attempts since the last counter flush
    constexpr int kBatch = crypto::kKeygenBatch;
    __shared__ std::array<crypto::GePrecomp, 256> row;  // staged comb window
    std::array<std::array<uint8_t, 32>, kBatch> seeds{};
    std::array<std::array<uint8_t, 32>, kBatch> pubs{};
#if defined(YGG_CUDA_HOST_SIM)
    const uint32_t kSimMaxAttempts = 8192;  // bounded run for unit tests
#endif
    while (state->stop == 0) {
        uint32_t n = kBatch;
#if defined(YGG_CUDA_HOST_SIM)
        if (attempt >= kSimMaxAttempts) {
            // the bounded sim ends mid-batch: flush the pending tail so the
            // reported attempts match the exact total this run made (the
            // real device never exits here -- it flushes at the next
            // boundary under the host's periodic snapshots)
            if (pending > 0) {
                ygg_atomic_add64(&state->attempts, pending);
            }
            break;
        }
        if (kSimMaxAttempts - attempt < n) {
            n = kSimMaxAttempts - attempt;
        }
#endif
        for (int j = 0; j < (int)n; ++j) {
            make_seed(seeds[j], base24, lane, attempt + (uint32_t)j);
        }
        // Phase A: seeds -> clamped scalars. The comb digit of window k is
        // literally byte k of the clamped scalar (32 windows x 8 bits).
        std::array<std::array<uint8_t, 36>, kBatch> s36{};
        for (int j = 0; j < (int)n; ++j) {
            std::array<uint8_t, 64> h{};
            crypto::sha512(seeds[j].data(), 32, h);
            for (int i = 0; i < 32; ++i) {
                s36[j][i] = h[i];
            }
            crypto::clamp_scalar(s36[j]);
        }
        // Phase B: radix-8 comb over the block-staged window rows. The
        // staging loop plus the __syncthreads() pair keep the whole block on
        // the same window k; digits and accumulators are per-lane state.
        std::array<crypto::Ge25519, kBatch> pts{};
        for (int j = 0; j < (int)n; ++j) {
            pts[j] = crypto::ge_identity();
        }
        for (int k = 0; k < 32; ++k) {
            for (uint32_t v = tid; v < 256u; v += blockDim.x) {
                row[v] = tables->w[k][v];
            }
            __syncthreads();
            for (int j = 0; j < (int)n; ++j) {
                const uint8_t d = s36[j][k];
                if (d != 0) {
                    pts[j] = crypto::ge_madd(pts[j], row[d]);
                }
            }
            __syncthreads();
        }
        // Phase C: one Montgomery batch inversion per lane-batch, then the
        // encoding and the hit policy exactly as before.
        std::array<crypto::Fe25519, kBatch> zs{};
        std::array<crypto::Fe25519, kBatch> pre{};
        for (int j = 0; j < (int)n; ++j) {
            zs[j] = pts[j].Z;
        }
        crypto::fe_invert_batch(zs.data(), pre.data(), (int)n);
        for (int j = 0; j < (int)n; ++j) {
            crypto::ge_encode_zinv(pubs[j], pts[j], zs[j]);
            const uint32_t z = crypto::leading_zero_bits(pubs[j]);
            if (z >= threshold) {
                // Reserve the slot, then publish via the generation sequence:
                // odd seq marks the record as being written, the data write is
                // fenced, and even seq (2g+2) marks it complete. The host only
                // accepts a record whose seq matches 2g+2 exactly.
                const uint32_t g = atomicAdd(&state->hit_count, 1u);
                HitRecord& h = state->ring[g & (kRingSize - 1)];
                h.seq = 2 * g + 1;
                __threadfence();
                h.seed = seeds[j];
                h.pub = pubs[j];
                h.zero_bits = z;
                __threadfence();
                h.seq = 2 * g + 2;
            }
        }
        attempt += n;  // wraps at 2^32; documented
        pending += n;
        // Flush every 256 attempts: the counter becomes visible to the host
        // within ~a second per thread, and the (volatile) threshold pick-up
        // stays fresh; the shared-atomic traffic is ~1/256 of keygen. The
        // first real-GPU run used 4096 batches: at ~1e2 keys/s/thread no
        // thread ever reached a flush, so the host saw "0 keys/s" forever.
        // The FIRST batch therefore flushes unconditionally (attempt == n
        // only on the first pass, or after a rare 2^32 wrap): on a slow
        // device a 256-per-lane batching shows "0 attempts" for seconds
        // (the OpenCL twin measured that on PoCL CPU), so the counter is
        // alive from the first round on every device.
        if (pending >= 256u or attempt == n) {
            ygg_atomic_add64(&state->attempts, pending);
            pending = 0;
            threshold = state->threshold;   // pick up host updates
        }
    }
}

/// Compute one self-test vector: true when the keygen result matches the
/// expected public key. Split out of the kernel so the host simulation can
/// run the exact same per-vector work (atomicAdd stays in the __global__
/// entry point: nvcc only permits device-only intrinsics there).
YGG_HD inline bool selftest_one(const crypto::CombTables* tables,
                                const uint8_t* seeds, const uint8_t* pubs,
                                int i)
{
    std::array<uint8_t, 32> seed{};
    for (int k = 0; k < 32; ++k) {
        seed[k] = seeds[32 * (size_t)i + k];
    }
    std::array<uint8_t, 32> pub{};
    crypto::ed25519_pub(pub, seed, *tables);
    return bytes_equal(pub.data(), pubs + 32 * (size_t)i, 32);
}

/// Device-side self-test: compute keygen for golden seeds and count
/// mismatches against the expected public keys. One thread per vector.
YGG_KERNEL void selftest_kernel(const crypto::CombTables* tables,
                                 const uint8_t* seeds, const uint8_t* pubs,
                                 int n, int* mismatches)
{
    // uint32 grid arithmetic narrowed to the conventional int thread id;
    // the cast is explicit so bugprone-narrowing-conversions stays quiet.
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n and not selftest_one(tables, seeds, pubs, i)) {
        atomicAdd(mismatches, 1);
    }
}

}  // namespace ygg_genkeys::cuda

// ---------------------------------------------------------------- launchers
// Host-callable wrappers; compiled by nvcc (real launches) and by the host
// simulation (direct call for the simulated thread).

extern "C" cudaError_t ygg_launch_search(cudaStream_t stream,
                                          unsigned blocks, unsigned threads,
                                          const void* tables,
                                          const void* base24, void* state)
{
    const auto* t = (const ygg_genkeys::crypto::CombTables*)tables;
    const auto* b = (const uint8_t*)base24;
    auto* s = (ygg_genkeys::cuda::DeviceState*)state;
#if defined(YGG_CUDA_HOST_SIM)
    (void)stream;
    (void)blocks;
    (void)threads;
    ygg_genkeys::cuda::search_kernel(t, b, s);
    return cudaSuccess;
#else
    ygg_genkeys::cuda::search_kernel<<<dim3(blocks), dim3(threads), 0, stream>>>(
        t, b, s);
    return cudaGetLastError();
#endif
}

extern "C" cudaError_t ygg_launch_selftest(cudaStream_t stream,
                                           unsigned blocks, unsigned threads,
                                           const void* tables,
                                           const void* seeds, const void* pubs,
                                           int n, void* mismatches)
{
    const auto* t = (const ygg_genkeys::crypto::CombTables*)tables;
    const auto* s = (const uint8_t*)seeds;
    const auto* p = (const uint8_t*)pubs;
    auto* m = (int*)mismatches;
#if defined(YGG_CUDA_HOST_SIM)
    (void)stream;
    (void)blocks;
    (void)threads;
    // The device grid covers every i in [0, n) (one thread per vector); the
    // sim runs the same vectors sequentially on the calling thread.
    for (int i = 0; i < n; ++i) {
        if (not ygg_genkeys::cuda::selftest_one(t, s, p, i)) {
            ++*m;
        }
    }
    return cudaSuccess;
#else
    ygg_genkeys::cuda::selftest_kernel<<<dim3(blocks), dim3(threads), 0, stream>>>(
        t, s, p, n, m);
    return cudaGetLastError();
#endif
}

extern "C" cudaError_t ygg_search_max_blocks(unsigned threads, unsigned* out)
{
#if defined(YGG_CUDA_HOST_SIM)
    (void)threads;
    *out = 1u;  // the simulated block is one thread
    return cudaSuccess;
#else
    // The search kernel stages a 30 KiB comb window row in static shared
    // memory, so the resident-block count per SM is shared-memory bound
    // (2-3 on consumer parts) and must come from the occupancy calculator
    // rather than a hard-coded wave size.
    return cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        (int*)out, (const void*)&ygg_genkeys::cuda::search_kernel,
        (int)threads, 0);
#endif
}
