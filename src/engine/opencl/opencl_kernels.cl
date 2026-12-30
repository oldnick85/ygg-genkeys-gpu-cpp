/* opencl_kernels.cl -- the OpenCL search kernels and the crypto core they
 * need, written in OpenCL C 1.2 (C99 subset).
 *
 * SINGLE SOURCE OF TRUTH, TWO COMPILATIONS:
 *  * the OpenCL driver compiles this text at RUN time (clBuildProgram) --
 *    the engine embeds it via the build-time generated opencl_kernels_str.h
 *    (scripts/embed_cl.py); __OPENCL_VERSION__ is defined here;
 *  * a plain C++ compiler compiles the SAME file into the unit tests in
 *    host-simulation mode (the opencl_host_sim.hpp prelude included first
 *    by tests/opencl_kernels_include.hpp); the exact kernel body then runs
 *    single-threaded and is fuzzed against the oracle-verified host core.
 *
 * Language note: OpenCL C is C99-based, so the C++ alternative operator
 * spellings (not/and/or) of the project style DO NOT exist here -- this file
 * deliberately uses !/&&/|| and plain C arrays (the surrounding C++ project
 * code keeps the house style).
 *
 * The field/group arithmetic below is a line-by-line translation of
 * src/core/fe25519.hpp, sha512.hpp and the radix-8 comb of ge25519.hpp /
 * kernels.cu: same limbs (26/25-bit), same carry passes, same exponent
 * ladders, same batch sizes, same hit-ring mailbox protocol. The unit tests
 * fuzz every primitive of this file against the C++ core bit for bit, and
 * the simulated kernel must reproduce the deterministic golden first hits.
 *
 * Device requirements: OpenCL 1.2 plus cl_khr_int64_base_atomics /
 * cl_khr_int64_extended_atomics for the 64-bit attempts counter (supported
 * by every desktop NVIDIA/AMD/Intel driver and by PoCL on 64-bit hosts).
 *
 * Atomics spelling note (bit us once, on the first real GPU run): in OpenCL
 * C 1.2 the core atomic_* built-ins are 32-BIT ONLY -- the 64-bit forms of
 * cl_khr_int64_base_atomics are spelled atom_add / atom_inc / ... (the
 * unified atomic_* spellings only exist since OpenCL C 2.0). Strict CL1.2
 * front ends (the post-470 NVIDIA drivers compile OpenCL C 3.0 and enforce
 * the 1.2 rules under -cl-std=CL1.2) reject atomic_add on a ulong pointer
 * with "no matching function". The host simulation prelude deliberately
 * declares ONLY the spec-shaped overloads, so a wrong spelling breaks the
 * test-suite build instead of a device-only build failure.
 */

// clang-tidy guard: this file is OpenCL C, not C++ -- it is pulled into the
// unit-test TU as plain text behind the opencl_host_sim.hpp prelude, which
// makes the C++-only checks (std::array, using-declarations, enum macros,
// bool literals...) fire on it. They do not apply to a C99-based kernel
// language; the file's own gate is the strict OpenCL C 1.2 syntax-check CI
// job plus the bit-for-bit parity fuzz tests against the C++ core.
// NOLINTBEGIN

#ifdef __OPENCL_VERSION__
#pragma OPENCL EXTENSION cl_khr_int64_base_atomics : enable
#pragma OPENCL EXTENSION cl_khr_int64_extended_atomics : enable
#endif

/* ------------------------------------------------------------------ types */

typedef struct { uint t[10]; } fe25519;  /* 26/25-bit limbs, see fe_mask */
typedef struct { fe25519 X, Y, Z, T; } ge25519;
typedef struct { fe25519 yplusx, yminusx, xy2d; } ge_precomp;

/* Hit ring record: odd seq = writing, 2g+2 = complete (Lamport mailbox). */
typedef struct {
    volatile uint seq;
    uchar seed[32];
    uchar pub[32];
    uint zero_bits;
} ocl_hitrecord;

/* The persistent-kernel mailbox shared with the host engine (the host
 * mirror is opencl_state.hpp; the unit tests static_assert field offsets
 * match). Plain C data only: identical layout in both compilations. */
typedef struct {
    volatile uint threshold;  /* host-updatable hit threshold */
    volatile uint stop;       /* host sets 1 to finish the kernel */
    ulong attempts;           /* approximate total (batched updates) */
    uint hit_count;           /* total hits ever (slots via atomic_inc) */
    ocl_hitrecord ring[1024];
} ocl_device_state;

#define YCL_BATCH 16      /* keygen batch = crypto::kKeygenBatch */
#define YCL_RING_MASK 1023u

/* ------------------------------------------------------------- constants */

/* p = 2^255-19, canonical limbs; 2*p as raw limbs (dominates any live
 * limb, keeps fe_sub's intermediates non-negative). Same values as kP /
 * kTwoP in src/core/fe25519.hpp (tests cross-check elementwise). */
__constant uint ycl_p[10] = {
    0x3ffffedu, 0x1ffffffu, 0x3ffffffu, 0x1ffffffu, 0x3ffffffu,
    0x1ffffffu, 0x3ffffffu, 0x1ffffffu, 0x3ffffffu, 0x1ffffffu,
};
__constant uint ycl_two_p[10] = {
    0x7ffffdau, 0x3fffffeu, 0x7fffffeu, 0x3fffffeu, 0x7fffffeu,
    0x3fffffeu, 0x7fffffeu, 0x3fffffeu, 0x7fffffeu, 0x3fffffeu,
};

/* SHA-512 IV and round constants (FIPS 180-4); same values as kIv / kK in
 * src/core/sha512.hpp, verified there against hashlib. */
__constant ulong ycl_iv[8] = {
    0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL, 0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL, 0x510e527fade682d1ULL,
    0x9b05688c2b3e6c1fULL, 0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL,
};
__constant ulong ycl_kk[80] = {
    0x428a2f98d728ae22ULL, 0x7137449123ef65cdULL, 0xb5c0fbcfec4d3b2fULL, 0xe9b5dba58189dbbcULL, 0x3956c25bf348b538ULL,
    0x59f111f1b605d019ULL, 0x923f82a4af194f9bULL, 0xab1c5ed5da6d8118ULL, 0xd807aa98a3030242ULL, 0x12835b0145706fbeULL,
    0x243185be4ee4b28cULL, 0x550c7dc3d5ffb4e2ULL, 0x72be5d74f27b896fULL, 0x80deb1fe3b1696b1ULL, 0x9bdc06a725c71235ULL,
    0xc19bf174cf692694ULL, 0xe49b69c19ef14ad2ULL, 0xefbe4786384f25e3ULL, 0x0fc19dc68b8cd5b5ULL, 0x240ca1cc77ac9c65ULL,
    0x2de92c6f592b0275ULL, 0x4a7484aa6ea6e483ULL, 0x5cb0a9dcbd41fbd4ULL, 0x76f988da831153b5ULL, 0x983e5152ee66dfabULL,
    0xa831c66d2db43210ULL, 0xb00327c898fb213fULL, 0xbf597fc7beef0ee4ULL, 0xc6e00bf33da88fc2ULL, 0xd5a79147930aa725ULL,
    0x06ca6351e003826fULL, 0x142929670a0e6e70ULL, 0x27b70a8546d22ffcULL, 0x2e1b21385c26c926ULL, 0x4d2c6dfc5ac42aedULL,
    0x53380d139d95b3dfULL, 0x650a73548baf63deULL, 0x766a0abb3c77b2a8ULL, 0x81c2c92e47edaee6ULL, 0x92722c851482353bULL,
    0xa2bfe8a14cf10364ULL, 0xa81a664bbc423001ULL, 0xc24b8b70d0f89791ULL, 0xc76c51a30654be30ULL, 0xd192e819d6ef5218ULL,
    0xd69906245565a910ULL, 0xf40e35855771202aULL, 0x106aa07032bbd1b8ULL, 0x19a4c116b8d2d0c8ULL, 0x1e376c085141ab53ULL,
    0x2748774cdf8eeb99ULL, 0x34b0bcb5e19b48a8ULL, 0x391c0cb3c5c95a63ULL, 0x4ed8aa4ae3418acbULL, 0x5b9cca4f7763e373ULL,
    0x682e6ff3d6b2b8a3ULL, 0x748f82ee5defb2fcULL, 0x78a5636f43172f60ULL, 0x84c87814a1f0ab72ULL, 0x8cc702081a6439ecULL,
    0x90befffa23631e28ULL, 0xa4506cebde82bde9ULL, 0xbef9a3f7b2c67915ULL, 0xc67178f2e372532bULL, 0xca273eceea26619cULL,
    0xd186b8c721c0c207ULL, 0xeada7dd6cde0eb1eULL, 0xf57d4f7fee6ed178ULL, 0x06f067aa72176fbaULL, 0x0a637dc5a2c898a6ULL,
    0x113f9804bef90daeULL, 0x1b710b35131c471bULL, 0x28db77f523047d84ULL, 0x32caab7b40c72493ULL, 0x3c9ebe0a15c9bebcULL,
    0x431d67c49c100d4cULL, 0x4cc5d4becb3e42b6ULL, 0x597f299cfc657e2aULL, 0x5fcb6fab3ad6faecULL, 0x6c44198c4a475817ULL,
};

/* ------------------------------------------------------------- fe25519 */

uint fe_mask(int i)
{
    return (i % 2 == 0) ? 0x3ffffffu : 0x1ffffffu;
}

uint fe_bits(int i)
{
    return (i % 2 == 0) ? 26u : 25u;
}

void fe_clear(fe25519* r)
{
    for (int i = 0; i < 10; ++i) {
        r->t[i] = 0;
    }
}

fe25519 fe_zero(void)
{
    fe25519 r;
    fe_clear(&r);
    return r;
}

fe25519 fe_one(void)
{
    fe25519 r;
    fe_clear(&r);
    r.t[0] = 1;
    return r;
}

/* One carry pass: pre/postconditions exactly as fe_carry_pass in the core. */
void fe_carry_pass(fe25519* r)
{
    const uint q = r->t[9] >> 25;   /* overflow of limb 9 (weight 2^255) */
    r->t[9] &= 0x1ffffffu;
    uint carry = 19u * q;
    for (int i = 0; i < 10; ++i) {
        const ulong v = (ulong)r->t[i] + carry;
        r->t[i] = (uint)(v & fe_mask(i));
        carry = (uint)(v >> fe_bits(i));
    }
    r->t[0] += 19u * carry;         /* carry-out of limb 9, weight 2^255 */
}

/* Canonicalize in place: limbs <= mask(i) strictly, value in [0, p).
 * The p-subtraction uses the unsigned borrow form (x + 2^bits - sub),
 * equivalent to the signed difference of the core (all operands < 2^28). */
void fe_reduce_strict(fe25519* x)
{
    for (int k = 0; k < 4; ++k) {
        fe_carry_pass(x);
    }
    int cmp = 0;
    for (int i = 9; i >= 0; --i) {
        if (x->t[i] > ycl_p[i]) { cmp = 1; break; }
        if (x->t[i] < ycl_p[i]) { cmp = -1; break; }
    }
    if (cmp < 0) {
        return;
    }
    uint borrow = 0;
    for (int i = 0; i < 10; ++i) {
        const ulong sub = (ulong)ycl_p[i] + borrow;
        if ((ulong)x->t[i] >= sub) {
            x->t[i] = (uint)((ulong)x->t[i] - sub);
            borrow = 0;
        } else {
            x->t[i] = (uint)((ulong)x->t[i] + (1ULL << fe_bits(i)) - sub);
            borrow = 1;
        }
    }
}

/* Canonical little-endian bytes of the value (in [0, p)). */
void fe_to_bytes(const fe25519 a, uchar out[32])
{
    fe25519 x = a;
    fe_reduce_strict(&x);
    ulong acc = 0;
    int nbits = 0;
    int outpos = 0;
    for (int i = 0; i < 10; ++i) {
        acc |= (ulong)x.t[i] << nbits;
        nbits += (int)fe_bits(i);
        while (nbits >= 8) {
            out[outpos++] = (uchar)(acc & 0xffu);
            acc >>= 8;
            nbits -= 8;
        }
    }
    out[31] = (uchar)(acc & 0x7fu); /* remaining 7 bits (255 = 31*8 + 7) */
}

/* Unpack 32 little-endian bytes; the caller guarantees value < 2^255. */
fe25519 fe_from_bytes(const uchar s[32])
{
    uchar pad[40];
    for (int i = 0; i < 40; ++i) {
        pad[i] = 0;
    }
    for (int i = 0; i < 32; ++i) {
        pad[i] = s[i];
    }
    const int byteoff[10] = {0, 3, 6, 9, 12, 16, 19, 22, 25, 28};
    const int bitoff[10] = {0, 2, 3, 5, 6, 0, 1, 3, 4, 6};
    fe25519 r;
    fe_clear(&r);
    for (int i = 0; i < 10; ++i) {
        ulong w = 0;
        for (int k = 7; k >= 0; --k) {
            w = (w << 8) | (ulong)pad[byteoff[i] + k];
        }
        r.t[i] = (uint)((w >> bitoff[i]) & fe_mask(i));
    }
    return r;
}

fe25519 fe_add(fe25519 a, fe25519 b)
{
    fe25519 r;
    for (int i = 0; i < 10; ++i) {
        r.t[i] = a.t[i] + b.t[i]; /* <= 2*(mask+38) < 2^27.6, fits u32 */
    }
    fe_carry_pass(&r);
    fe_carry_pass(&r);
    return r;
}

fe25519 fe_sub(fe25519 a, fe25519 b)
{
    fe25519 r;
    for (int i = 0; i < 10; ++i) {
        /* ycl_two_p[i] >= mask(i)+38 >= b.t[i]: never underflows */
        r.t[i] = a.t[i] + ycl_two_p[i] - b.t[i];
    }
    fe_carry_pass(&r);
    fe_carry_pass(&r);
    return r;
}

fe25519 fe_mul(fe25519 a, fe25519 b)
{
    ulong c[19];
    for (int i = 0; i < 19; ++i) {
        c[i] = 0;
    }
    /* Mixed-radix subtlety (see fe_mul in the core): odd x odd product
     * terms carry the two 0.5-bit roundings and are therefore doubled. */
    for (int i = 0; i < 10; ++i) {
        const ulong ai = a.t[i];
        const ulong odd_i = (i & 1) ? ai + ai : ai;
        for (int j = 0; j < 10; ++j) {
            c[i + j] += (j & 1) ? odd_i * (ulong)b.t[j]
                                : ai * (ulong)b.t[j];
        }
    }
    /* Fold the high half into the low half (2^255 == 19 mod p). */
    for (int j = 0; j < 9; ++j) {
        c[j] += 19 * c[j + 10];
    }
    fe25519 r;
    fe_clear(&r);
    ulong carry = 0;
    for (int i = 0; i < 10; ++i) {
        const ulong v = c[i] + carry;
        r.t[i] = (uint)(v & fe_mask(i));
        carry = v >> fe_bits(i);
    }
    /* carry is the overflow past limb 9: fold with 19 into limb 0. */
    const ulong t0 = (ulong)r.t[0] + 19u * carry;
    r.t[0] = (uint)(t0 & fe_mask(0));
    const ulong t1add = t0 >> 26;
    r.t[1] = (uint)(r.t[1] + t1add);
    fe_carry_pass(&r);
    fe_carry_pass(&r);
    return r;
}

fe25519 fe_sq(fe25519 a)
{
    return fe_mul(a, a);
}

/* x^(2^k): k repeated squarings. */
fe25519 fe_pow_2k(fe25519 x, int k)
{
    for (int i = 0; i < k; ++i) {
        x = fe_sq(x);
    }
    return x;
}

/* z^(p-2) via the standard addition chain (254 squarings + 11 muls);
 * the raise-and-merge ladder of fe_invert in the core, same assembly. */
fe25519 fe_invert(fe25519 z)
{
    const fe25519 z2 = fe_sq(z);         /* z^2 */
    const fe25519 z4 = fe_sq(z2);         /* z^4 */
    const fe25519 z8 = fe_sq(z4);         /* z^8 */
    const fe25519 z9 = fe_mul(z8, z);    /* z^9 */
    const fe25519 z11 = fe_mul(z9, z2);  /* z^11 */
    const fe25519 z22 = fe_sq(z11);      /* z^22 */
    const fe25519 z31 = fe_mul(z22, z9); /* z^(2^5-1) */

    const fe25519 z2_10 = fe_mul(fe_pow_2k(z31, 5), z31);      /* z^(2^10-1) */
    const fe25519 z2_20 = fe_mul(fe_pow_2k(z2_10, 10), z2_10); /* z^(2^20-1) */
    const fe25519 z2_40 = fe_mul(fe_pow_2k(z2_20, 20), z2_20); /* z^(2^40-1) */
    const fe25519 z2_50 = fe_mul(fe_pow_2k(z2_40, 10), z2_10); /* z^(2^50-1) */
    const fe25519 z2_100 = fe_mul(fe_pow_2k(z2_50, 50), z2_50); /* z^(2^100-1) */
    const fe25519 z2_200 = fe_mul(fe_pow_2k(z2_100, 100), z2_100); /* z^(2^200-1) */
    const fe25519 z2_250 = fe_mul(fe_pow_2k(z2_200, 50), z2_50); /* z^(2^250-1) */
    return fe_mul(fe_pow_2k(z2_250, 5), z11); /* 2^255-21 = p-2 */
}

/* Montgomery batch inversion (n inversions for one fe_invert + 3(n-1)
 * muls); zs holds inputs on entry, inverses on return; inputs nonzero. */
void fe_invert_batch(fe25519* zs, fe25519* pre, int n)
{
    if (n <= 0) {
        return;
    }
    pre[0] = zs[0];
    for (int i = 1; i < n; ++i) {
        pre[i] = fe_mul(pre[i - 1], zs[i]);
    }
    fe25519 inv = fe_invert(pre[n - 1]);
    for (int i = n - 1; i > 0; --i) {
        const fe25519 zi = fe_mul(pre[i - 1], inv); /* zs[i]^-1 */
        inv = fe_mul(inv, zs[i]); /* (z_0*...*z_{i-1})^-1 */
        zs[i] = zi;
    }
    zs[0] = inv;
}

/* ---------------------------------------------------------------- sha512 */

ulong rotr64(ulong x, uint n)
{
    return (x >> n) | (x << (64u - n));
}

/* SHA-512 of exactly 32 bytes (one padded block) -- the keygen input
 * shape. Specialised from detail::sha512_block of the core: message in
 * w[0..3], the 0x80 terminator lands in w[4], w[5..14] are zero, w[15]
 * = 256 (the 256-bit message length). */
void sha512_32(const uchar msg32[32], uchar out[64])
{
    ulong w[80];
    for (int i = 0; i < 4; ++i) {
        w[i] = (ulong)msg32[8 * i] << 56 | (ulong)msg32[8 * i + 1] << 48 |
               (ulong)msg32[8 * i + 2] << 40 | (ulong)msg32[8 * i + 3] << 32 |
               (ulong)msg32[8 * i + 4] << 24 | (ulong)msg32[8 * i + 5] << 16 |
               (ulong)msg32[8 * i + 6] << 8 | (ulong)msg32[8 * i + 7];
    }
    w[4] = 0x80ULL << 56;   /* 0x80 terminator right after the message */
    for (int i = 5; i < 15; ++i) {
        w[i] = 0;
    }
    w[15] = 256;            /* 256-bit message length, big-endian slot */
    for (int i = 16; i < 80; ++i) {
        const ulong s0 =
            rotr64(w[i - 15], 1) ^ rotr64(w[i - 15], 8) ^ (w[i - 15] >> 7);
        const ulong s1 =
            rotr64(w[i - 2], 19) ^ rotr64(w[i - 2], 61) ^ (w[i - 2] >> 6);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    ulong h0 = ycl_iv[0], h1 = ycl_iv[1], h2 = ycl_iv[2], h3 = ycl_iv[3];
    ulong h4 = ycl_iv[4], h5 = ycl_iv[5], h6 = ycl_iv[6], h7 = ycl_iv[7];
    for (int i = 0; i < 80; ++i) {
        const ulong S1 = rotr64(h4, 14) ^ rotr64(h4, 18) ^ rotr64(h4, 41);
        const ulong ch = (h4 & h5) ^ (~h4 & h6);
        const ulong t1 = h7 + S1 + ch + ycl_kk[i] + w[i];
        const ulong S0 = rotr64(h0, 28) ^ rotr64(h0, 34) ^ rotr64(h0, 39);
        const ulong mj = (h0 & h1) ^ (h0 & h2) ^ (h1 & h2);
        const ulong t2 = S0 + mj;
        h7 = h6; h6 = h5; h5 = h4;
        h4 = h3 + t1;
        h3 = h2; h2 = h1; h1 = h0;
        h0 = t1 + t2;
    }
    h0 += ycl_iv[0]; h1 += ycl_iv[1]; h2 += ycl_iv[2]; h3 += ycl_iv[3];
    h4 += ycl_iv[4]; h5 += ycl_iv[5]; h6 += ycl_iv[6]; h7 += ycl_iv[7];
    ulong h[8];
    h[0] = h0; h[1] = h1; h[2] = h2; h[3] = h3;
    h[4] = h4; h[5] = h5; h[6] = h6; h[7] = h7;
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            out[8 * i + j] = (uchar)(h[i] >> (56 - 8 * j));
        }
    }
}

/* --------------------------------------------------------------- ge25519 */

ge25519 ge_identity(void)
{
    ge25519 r;
    r.X = fe_zero();
    r.Y = fe_one();
    r.Z = fe_one();
    r.T = fe_zero();
    return r;
}

/* r = p + q with q a precomputed affine comb entry: 7 fe_mul (the mixed
 * additions of the core's ge_madd with the affine substitutions folded in). */
ge25519 ge_madd(ge25519 p, ge_precomp q)
{
    const fe25519 a = fe_mul(fe_sub(p.Y, p.X), q.yminusx);
    const fe25519 b = fe_mul(fe_add(p.Y, p.X), q.yplusx);
    const fe25519 c = fe_mul(p.T, q.xy2d);
    const fe25519 d = fe_add(p.Z, p.Z); /* 2*Z1*Z2 with Z2 = 1 */
    const fe25519 e = fe_sub(b, a);
    const fe25519 f = fe_sub(d, c);
    const fe25519 g = fe_add(d, c);
    const fe25519 h = fe_add(b, a);
    ge25519 r;
    r.X = fe_mul(e, f);
    r.Y = fe_mul(g, h);
    r.T = fe_mul(e, h);
    r.Z = fe_mul(f, g);
    return r;
}

/* Encode a point given the precomputed inverse of its Z (the batched
 * keygen path amortises one fe_invert_batch over the whole batch). */
void ge_encode_zinv(uchar out[32], ge25519 p, fe25519 zinv)
{
    const fe25519 x = fe_mul(p.X, zinv);
    const fe25519 y = fe_mul(p.Y, zinv);
    uchar xb[32];
    fe_to_bytes(x, xb);
    fe_to_bytes(y, out);
    out[31] |= (uchar)((xb[0] & 1u) << 7);
}

/* Encode a point: 32 bytes, little-endian canonical y, sign bit of x in
 * the top bit of the last byte. */
void ge_encode(uchar out[32], ge25519 p)
{
    const fe25519 zi = fe_invert(p.Z);
    ge_encode_zinv(out, p, zi);
}

/* ---------------------------------------------------------------- helpers */

/* Clamp the first half of SHA512(seed) into an ed25519 scalar
 * (RFC 8032, 5.1.5) -- crypto::clamp_scalar. */
void clamp_scalar(uchar s36[36])
{
    s36[0] &= 248;
    s36[31] &= 127;
    s36[31] |= 64;
}

/* Public key (32 bytes) for an ed25519 seed: the per-attempt hot path,
 * global-table variant (selftest kernel; the search kernel stages rows). */
void ed25519_pub(uchar out[32], const uchar seed[32],
                 __global const ge_precomp* tables)
{
    uchar h[64];
    sha512_32(seed, h);
    uchar s36[36];
    for (int i = 0; i < 36; ++i) {
        s36[i] = 0;
    }
    for (int i = 0; i < 32; ++i) {
        s36[i] = h[i];
    }
    clamp_scalar(s36);
    ge25519 r = ge_identity();
    for (int k = 0; k < 32; ++k) {
        const uchar d = s36[k];
        if (d != 0) {
            r = ge_madd(r, tables[k * 256 + d]);
        }
    }
    ge_encode(out, r);
}

/* Leading zero bits of the 32-byte key (0..256) -- crypto::leading_zero_bits. */
uint leading_zero_bits(const uchar key[32])
{
    uint count = 0;
    for (int i = 0; i < 32; ++i) {
        const uchar b = key[i];
        if (b == 0) {
            count += 8;
            continue;
        }
        uint bits = 0;
        uchar m = 0x80;
        while ((b & m) == 0) {
            ++bits;
            m >>= 1;
        }
        return count + bits;
    }
    return count; /* all-zero key */
}

/* Build the seed for (lane, attempt): base24 || lane || attempt. */
void make_seed(uchar seed[32], const uchar base24[24], uint lane, uint attempt)
{
    for (int i = 0; i < 24; ++i) {
        seed[i] = base24[i];
    }
    seed[24] = (uchar)(lane & 0xff);
    seed[25] = (uchar)(lane >> 8);
    seed[26] = (uchar)(lane >> 16);
    seed[27] = (uchar)(lane >> 24);
    seed[28] = (uchar)(attempt & 0xff);
    seed[29] = (uchar)(attempt >> 8);
    seed[30] = (uchar)(attempt >> 16);
    seed[31] = (uchar)(attempt >> 24);
}

/* ---------------------------------------------------------------- kernels */

/* Persistent search kernel: each work-item owns one lane and loops
 * attempts until the host sets state->stop (the stop decision is broadcast
 * through __local so the whole work-group breaks together -- barriers stay
 * uniform). Keygen of one lane-batch runs in three phases, exactly like
 * the CUDA kernel:
 *   A. seed -> clamped scalar (SHA-512 + clamp);
 *   B. radix-8 comb: the work-group cooperatively stages each 256-entry
 *      window row (30 KiB of ge_precomp) in __local memory, every work-item
 *      mixes its per-key digits out of local (7 fe_mul per digit);
 *   C. one Montgomery batch inversion per lane-batch plus the encoding.
 * Hits go to the ring via the generation-sequence mailbox.
 */
__kernel void search_kernel(__global const ge_precomp* tables,
                            __global const uchar* base24_g,
                            __global ocl_device_state* state)
{
    const uint lane = (uint)get_global_id(0);
    const uint lid = (uint)get_local_id(0);
    const uint lsize = (uint)get_local_size(0);
    uchar base24[24]; /* private copy: make_seed stays a private function */
    for (int i = 0; i < 24; ++i) {
        base24[i] = base24_g[i];
    }
    uint threshold = state->threshold;
    uint attempt = 0;
    uint pending = 0; /* attempts since the last counter flush */
    const uint n_batch = YCL_BATCH;
    __local ge_precomp row[256]; /* staged comb window (30 KiB) */
    __local uint stop_flag;      /* group-uniform stop broadcast */
    uchar seeds[YCL_BATCH][32];
    uchar pubs[YCL_BATCH][32];
    while (1) {
        if (lid == 0) {
            stop_flag = state->stop;
        }
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
        if (stop_flag != 0) {
            break;
        }
        uint n = n_batch;
#ifndef __OPENCL_VERSION__
        const uint kSimMaxAttempts = 8192; /* bounded run for unit tests */
        if (attempt >= kSimMaxAttempts) {
            /* the bounded sim ends mid-batch: flush the pending tail so the
             * reported attempts match the exact total this run made (the
             * real device never exits here -- it flushes at the next
             * boundary under the host's periodic snapshots) */
            if (pending > 0) {
                atom_add((volatile __global ulong*)&state->attempts,
                         (ulong)pending);
            }
            break;
        }
        if (kSimMaxAttempts - attempt < n) {
            n = kSimMaxAttempts - attempt;
        }
#endif
        for (int j = 0; j < (int)n; ++j) {
            make_seed(seeds[j], base24, lane, attempt + (uint)j);
        }
        /* Phase A: seeds -> clamped scalars; the comb digit of window k
         * is literally byte k of the clamped scalar. */
        uchar s36[YCL_BATCH][36];
        for (int j = 0; j < (int)n; ++j) {
            uchar h[64];
            sha512_32(seeds[j], h);
            for (int i = 0; i < 36; ++i) {
                s36[j][i] = 0;
            }
            for (int i = 0; i < 32; ++i) {
                s36[j][i] = h[i];
            }
            clamp_scalar(s36[j]);
        }
        /* Phase B: radix-8 comb over the group-staged window rows. */
        ge25519 pts[YCL_BATCH];
        for (int j = 0; j < (int)n; ++j) {
            pts[j] = ge_identity();
        }
        for (int k = 0; k < 32; ++k) {
            for (uint v = lid; v < 256u; v += lsize) {
                row[v] = tables[k * 256 + v];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            for (int j = 0; j < (int)n; ++j) {
                const uchar d = s36[j][k];
                if (d != 0) {
                    pts[j] = ge_madd(pts[j], row[d]);
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        /* Phase C: one Montgomery batch inversion per lane-batch, then the
         * encoding and the hit policy exactly as the CUDA kernel. */
        fe25519 zs[YCL_BATCH];
        fe25519 pre[YCL_BATCH];
        for (int j = 0; j < (int)n; ++j) {
            zs[j] = pts[j].Z;
        }
        fe_invert_batch(zs, pre, (int)n);
        for (int j = 0; j < (int)n; ++j) {
            ge_encode_zinv(pubs[j], pts[j], zs[j]);
            const uint z = leading_zero_bits(pubs[j]);
            if (z >= threshold) {
                /* Reserve the slot, then publish via the generation
                 * sequence: odd seq marks writing, the data write is
                 * fenced, even seq (2g+2) marks complete. */
                const uint g =
                    atomic_inc((volatile __global uint*)&state->hit_count);
                __global ocl_hitrecord* hrec =
                    &state->ring[g & YCL_RING_MASK];
                hrec->seq = 2u * g + 1u;
                mem_fence(CLK_GLOBAL_MEM_FENCE);
                for (int i = 0; i < 32; ++i) {
                    hrec->seed[i] = seeds[j][i];
                    hrec->pub[i] = pubs[j][i];
                }
                hrec->zero_bits = z;
                mem_fence(CLK_GLOBAL_MEM_FENCE);
                hrec->seq = 2u * g + 2u;
            }
        }
        attempt += n; /* wraps at 2^32; documented in the CUDA twin */
        pending += n;
        /* Flush every 256 attempts (the counter becomes visible to the
         * host within ~a second per work-item and the threshold pick-up
         * stays fresh); the shared-atomic traffic is ~1/256 of keygen.
         * The FIRST batch flushes unconditionally (attempt == n only on
         * the first pass, or after a rare 2^32 wrap): on a slow device a
         * 256-per-lane batching would show "0 attempts" for seconds --
         * measured on PoCL CPU, where one whole-work-group round takes
         * ~90 ms -- so the counter is alive from the first round on every
         * device. */
        if (pending >= 256u || attempt == n) {
            /* atom_add, NOT atomic_add: in OpenCL C 1.2 the 64-bit forms of
             * cl_khr_int64_base_atomics are the atom_* spellings (see the
             * header note); atomic_add is 32-bit-only core. */
            atom_add((volatile __global ulong*)&state->attempts,
                     (ulong)pending);
            pending = 0;
            threshold = state->threshold; /* pick up host updates */
        }
    }
}

/* Device-side self-test: compute keygen for golden seeds and count
 * mismatches against the expected public keys. One work-item per vector. */
__kernel void selftest_kernel(__global const ge_precomp* tables,
                              __global const uchar* seeds,
                              __global const uchar* pubs, int n,
                              __global int* mismatches)
{
    const int i = (int)get_global_id(0);
    if (i < n) {
        uchar seed[32];
        for (int k = 0; k < 32; ++k) {
            seed[k] = seeds[32 * i + k];
        }
        uchar pub[32];
        ed25519_pub(pub, seed, tables);
        bool eq = true;
        for (int k = 0; k < 32; ++k) {
            if (pub[k] != pubs[32 * i + k]) {
                eq = false;
            }
        }
        if (!eq) {
            atomic_add((volatile __global int*)mismatches, 1);
        }
    }
}
// NOLINTEND
