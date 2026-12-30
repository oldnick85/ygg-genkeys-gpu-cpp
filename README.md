# ygg-genkeys-gpu-cpp

[English](README.md) | [Русский](README.ru.md)

[![CI](https://github.com/oldnick85/ygg-genkeys-gpu-cpp/actions/workflows/ci.yml/badge.svg)](https://github.com/oldnick85/ygg-genkeys-gpu-cpp/actions/workflows/ci.yml)
[![Release](https://github.com/oldnick85/ygg-genkeys-gpu-cpp/actions/workflows/release.yml/badge.svg)](https://github.com/oldnick85/ygg-genkeys-gpu-cpp/actions/workflows/release.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A GPU-accelerated miner for Yggdrasil "high addresses", written in C++23 with
CUDA and OpenCL backends and a pure-CPU fallback. It is the successor of
[yggdrasil-cpp-genkeys](https://github.com/oldnick85/yggdrasil-cpp-genkeys):
the proven domain logic, CLI conventions and golden test vectors were carried
over, while the cryptographic core was rewritten as host/GPU-portable code so
the same arithmetic runs on an NVIDIA GPU and on the CPU; the OpenCL backend
ships the same search as OpenCL C source that the driver compiles at runtime.

Both CMake and Meson build systems are first-class. The test suite (googletest,
an external dependency — nothing is vendored) covers the crypto core, the
addressing scheme, both engines and the CLI; CI additionally runs the suite
under ASan+UBSan, lints the sources with clang-tidy and publishes the Doxygen
API reference.

## How the search works

The Yggdrasil IPv6 address of an ed25519 public key is (see
`src/address.go` of [yggdrasil-go](https://github.com/yggdrasil-network/yggdrasil-go)):

```
address = 0x02 | z | remaining-bits-of(~pubkey)
```

where `z` is the number of leading zero bits of the public key — the second
byte of the address literally encodes it. An ordinary key has `z = 0`
(address `200:…`); every extra zero bit doubles the expected search time, so
`z` is the "height" of the address: `212:…` means `z = 18`, `21f:…` means
`z = 31`.

One attempt is: draw a 32-byte seed → ed25519 public key
(`SHA-512` of the seed clamped into a scalar, one fixed-base scalar
multiplication) → count leading zeros. The probability of `z` zero bits is
`2^-z`, so:

| target z | attempts | 24-thread CPU (1.08M/s measured) | GPU ~3M keys/s | GPU ~26M keys/s |
|---------|------------|------------------------------|----------------|-----------------|
| 30      | 1.1·10⁹    | ~17 min                      | ~6 min         | ~40 s           |
| 40      | 1.1·10¹²   | ~12 days                     | ~4.2 days      | ~12 h           |
| 50      | 1.1·10¹⁵   | ~33 years                    | ~12 years      | ~1.4 years      |

Reference points from public material: X25519 (variable base — harder than our
fixed-base case) reached 2.86M ops/s on a GTX 1080
([CNS'18 paper](https://zhengfangyu.github.io/assets/papers/CNS2018-X25519.pdf));
[ygglkan](https://github.com/averyanalex/ygglkan) (Rust + Vulkan) reports
3.0 MH/s on an RX 6800. First-generation CUDA numbers for this project should
be measured with `ygg_genkeys_bench` on your hardware — CUDA builds also bench
the GPU engine, and OpenCL builds add the `opencl engine` line.

## Building

Requirements: a C++23 compiler (GCC 13+/Clang 17+), CMake ≥ 3.20 or
Meson ≥ 1.2, plus the CUDA toolkit if you want the GPU backend. GCC 13
works out of the box: the `std::print`/`std::println` call sites go through
the tiny `src/util/print.hpp` polyfill, which falls back to `std::format`
when libstdc++ predates `<print>` (GCC 14). The test
dependency (GoogleTest) is external and resolved automatically: a system
package is used when present (`libgtest-dev` on Debian/Ubuntu, `gtest-devel`
on Fedora, `googletest` from Homebrew), otherwise both build systems fetch
the pinned GoogleTest v1.18.0 at configure time (Meson — via the wrapdb wrap
`subprojects/gtest.wrap`, CMake — via FetchContent); nothing is vendored.
For the OpenCL backend additionally install the ICD loader + headers
(`ocl-icd-opencl-dev` on Debian/Ubuntu).

### CMake

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/ygg-genkeys-gpu-cpp -h

# tests + benchmarks
cmake --build build --target ygg_genkeys_tests ygg_genkeys_bench
./build/ygg_genkeys_tests   # 73 tests / 15 suites (71 in a CUDA build, 74 in an OpenCL build)
./build/ygg_genkeys_bench 2  # micro benchmarks

# coverage (gcovr)
cmake -S . -B build-cov -DCMAKE_BUILD_TYPE=Debug -DENABLE_COVERAGE=ON -DBUILD_BENCH=OFF
cmake --build build-cov
./build-cov/ygg_genkeys_tests
gcovr -r . --txt --gcov-ignore-parse-errors suspicious_hits.warn_once_per_file
```

CUDA is enabled automatically when `nvcc` is found
(`-DENABLE_CUDA=OFF` to disable, `-DCMAKE_CUDA_ARCHITECTURES=native` to
override the target). The OpenCL backend is optional and off by default:
add `-DENABLE_OPENCL=ON` (needs `ocl-icd-opencl-dev`).

### Meson

```bash
meson setup build-meson -Dbuildtype=release
meson compile -C build-meson
meson test -C build-meson        # same googletest suite
./build-meson/ygg-genkeys-gpu-cpp -h
```

Without a system GoogleTest, the first `meson setup` downloads the pinned
GoogleTest v1.18.0 (`subprojects/gtest.wrap`, one-time network access) and
builds it as a subproject; `-Dbuild_tests=false` skips googletest entirely.

The CUDA backend is picked up automatically when `nvcc` is on `PATH`
(`-Denable_cuda=false` to disable, `-Dgpu_arch=sm_80` to override `native`,
`-Dnvcc_ccbin=g++-14` to point nvcc at a different host compiler).
nvcc compiles `src/engine/cuda/kernels.cu` through a `custom_target` and the
object is linked into the application together with libcudart — the standard
pattern for Meson projects that need CUDA without native language support.
The OpenCL backend is optional and off by default: add
`-Denable_opencl=true` (needs `ocl-icd-opencl-dev`; the `OpenCL` pkg-config
is looked up at configure time). The kernel source
`src/engine/opencl/opencl_kernels.cl` is embedded into the binary at build
time (`scripts/embed_cl.py` generates a raw-string header) and compiled by
the OpenCL driver at runtime — no data files next to the binary.

Meson additionally provides three quality targets:

```bash
meson compile -C build-meson docs          # Doxygen API reference -> <builddir>/doxygen/html
meson compile -C build-meson clang-tidy   # lint the project sources (config: .clang-tidy)
meson compile -C build-meson test-sanitize  # full suite under ASan+UBSan (build-sanitize/)
```

(`ninja -C build-meson docs clang-tidy test-sanitize` works the same; the
CMake build exposes the same `docs` and `clang-tidy` targets plus
`-DENABLE_SANITIZERS=ON`.)

### CUDA build notes

* `nvcc` must be visible **at configure time**. Ubuntu's `nvidia-cuda-toolkit`
  package installs it into `/usr/bin`; NVIDIA's own packages install into
  `/usr/local/cuda/bin` — `export PATH=/usr/local/cuda/bin:$PATH` before
  `meson setup`, and use a fresh build directory (the toolkit check is cached
  in an already-configured builddir).
* nvcc has a host-compiler version limit that varies by toolkit release:
  Ubuntu's `nvidia-cuda-toolkit` 12.4–12.6 accepts GCC ≤ 13, CUDA 12.8+
  accepts GCC ≤ 14, GCC 15 needs the CUDA 13.x generation. The exact maximum
  is written in the error message itself ("gcc versions later than N are not
  supported"). On a bleeding-edge distro install an older `g++-13` (or
  `g++-14`) alongside and point nvcc at it: `-Dnvcc_ccbin=g++-13` (Meson) /
  `-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13` (CMake). The symptom without it
  is `#error -- unsupported GNU version` from `crt/host_config.h`. Do not
  silence it with `-allow-unsupported-compiler`: this is cryptographic code,
  a miscompiling host compiler is not an acceptable risk.
* The GPU arch defaults to `native` (the installed GPU); override with
  `-Dgpu_arch=sm_80` (Meson) / `-DCMAKE_CUDA_ARCHITECTURES=...` (CMake).
* Both build systems pass `--expt-relaxed-constexpr` to nvcc: the kernel and
  the shared crypto headers call `std::array` member functions
  (`operator[]`, `data()`) from `__host__ __device__` / `__global__` code,
  and those host-only constexpr calls are exactly what this extension
  permits. It is the remedy nvcc's own diagnostic suggests; without it you
  get dozens of `#20013-D`/`#20015-D` warnings and a hard error at
  `kernels.cu` ("calling a constexpr `__host__` function from a `__global__`
  function is not allowed").
* In CUDA builds `ygg_genkeys_bench` also measures the device rate, and
  `--gpu` refuses to start when the device self-test fails.

### OpenCL build notes

* The backend needs only the ICD loader + headers at build time:
  `sudo apt install ocl-icd-opencl-dev` (Debian/Ubuntu; `opencl-headers`
  + `ocl-icd` on Fedora). The NVIDIA driver registers its ICD by itself —
  `clinfo` should list the GPU before the first run.
* Enable it with `-Denable_opencl=true` (Meson) / `-DENABLE_OPENCL=ON`
  (CMake). `--opencl` forces the backend; plain auto mode prefers CUDA,
  then OpenCL, then the CPU. `-B/--blocks` overrides the work-group count
  (auto = compute units × how many 30 KiB comb-window work-groups fit into
  the device's local memory — OpenCL has no occupancy calculator).
* Device requirements: OpenCL 1.2 and `cl_khr_int64_base_atomics`
  (every desktop NVIDIA/AMD/Intel driver, PoCL on 64-bit hosts). The driver
  compiles the embedded kernel source at engine start; a build failure
  surfaces as the engine error together with the driver's build log. The
  kernel sticks to the OpenCL C 1.2 language rules -- in particular the
  64-bit atomics of `cl_khr_int64_base_atomics` are the `atom_add`-style
  spellings (`atomic_*` is 32-bit-only core in 1.2) -- and CI type-checks
  the .cl with clang's OpenCL C frontend to keep it that way.
* Diagnostics: every engine failure echoes one line to stderr
  (`ygg opencl: ...` -- no platform/ICD visible, a context failure, the
  driver's `clBuildProgram` log, a failed device self-test), so `meson test`
  logs and a bare test/bench binary run carry the reason even when nobody
  asks `Error()`. An init failure with an empty `Error()` is treated as an
  engine bug -- the tests assert the reason is always recorded (the
  first real-GPU run once aborted silently because the self-test verdict
  was read off the not-yet-true `ok_` flag).
* `YGG_OPENCL_ALLOW_CPU=1` widens the device filter to ANY device, so CPU
  OpenCL runtimes (PoCL) can run the backend -- useful to smoke the
  kernel on a GPU-less machine and used by the CI `opencl-pocl` job,
  which runs the whole backend (real `clBuildProgram`, device self-test,
  persistent search, hit ring, `Stop`) on PoCL's CPU device. Production
  default stays GPU-only. On CPU devices the engine automatically leaves
  one work-group of headroom below the reported CU count: CPU runtimes
  service control-queue commands on the same thread pool as the kernels
  (PoCL 6.0 deadlock measured otherwise), while GPU drivers have
  dedicated queue hardware and keep the full grid.
* `--opencl` refuses to start when the device self-test (three RFC 8032
  vectors computed on the device) fails, exactly like `--gpu`.
* In OpenCL builds `ygg_genkeys_bench` adds the `opencl engine` line. The
  algorithm is identical to the CUDA one, but the kernel is JIT-compiled
  and the grid sizing is an estimate — expect somewhat below the CUDA rate
  and tune with `-B`.

A binary built without the CUDA toolkit degrades `--gpu` to the CPU with a
warning; the same holds for `--opencl` in a build without OpenCL support:

```
warning: --gpu requested but this binary was built without CUDA support (nvcc was not available at configure time); using the CPU backend
warning: --opencl requested but this binary was built without OpenCL support (ocl-icd-opencl-dev + -Denable_opencl=true at configure time); using the CPU backend
```

A build with a GPU backend but no visible device prints a diagnostic in auto
mode and runs on the CPU (a forced backend makes the absence an error):

```
GPU backends unavailable (cuda: no CUDA device visible to this process; opencl: no OpenCL platform visible to this process (is an ICD installed?)); falling back to CPU
error: OpenCL backend unavailable: no OpenCL platform visible to this process (is an ICD installed?)
```

## Usage

```
Usage:
  ygg-genkeys-gpu-cpp [-t <N>] [-T <SEC>] [-z <BITS>] [-m <BITS>] [-B <N>] [-v] [-n] [--subnet] [--cpu] [--gpu] [--opencl] [-h]

    -t, --threads <N>          worker threads (0 = all cores)
    -T, --timeout <SEC>        stop after SEC seconds (0 = unlimited)
    -z, --target-zeros <BITS>  stop once BITS leading zero bits are found
    -m, --min-z <BITS>         engine hit threshold: report keys with at least BITS zero bits
    -B, --blocks <N>           GPU grid size in blocks, CUDA/OpenCL (0 = autodetect)
    -v, --verbose              verbose statistics
    -n, --ipv6-nice            search for zero groups in the IPv6 address instead
        --subnet               also print the /64 subnet
        --cpu                  force the CPU backend
        --gpu                  force the CUDA backend
        --opencl               force the OpenCL backend
    -h, --help                 show this help message
```

The CLI is a small hand-rolled parser (`src/app/options.cpp`): the option set
and behaviour of the old `yggdrasil-cpp-genkeys` are preserved, and values are
accepted in every conventional form — `-t 8`, `-t8`, `-t=8`,
`--threads 8`, `--threads=8` — with bundled boolean shorts like `-vn`.
The output format is the same as the old tool:

```
----- 1.2s345ms --- 123456 keys tried
Priv: <seed||pub, 64 bytes hex>
Pub:  <32 bytes hex>
IP:   212:b008:8352:a194:a237:4512:987e:feb0
Subnet: 312:b008:8352:a194::/64        (with --subnet)
```

Examples:

```bash
# classic behaviour: 8 threads, stop after 60 s
./ygg-genkeys-gpu-cpp -t 8 -T 60

# GPU (auto), verbose, hunt z >= 30, print the subnet too
./ygg-genkeys-gpu-cpp -v -z 30 --subnet

# explicit CUDA grid size (SM count x N blocks of 256 threads)
./ygg-genkeys-gpu-cpp --gpu -B 4096 -m 12

# OpenCL backend (AMD/Intel GPUs, or NVIDIA without nvcc at build time)
./ygg-genkeys-gpu-cpp --opencl -m 12
```

## Architecture

```
include/ygg_genkeys/  domain layer: blobs/hex, IPv6 text (RFC 5952), addressing
                   (port of yggdrasil-go), candidate, seed sequence, settings
src/core/          portable crypto (C++17 subset): sha512, fe25519 (26/25-bit
                   limbs), ge25519 (extended twisted Edwards + fixed-base comb
                   tables, point compression/decompression), ed25519 keygen —
                   identical code compiles as host C++23 and as CUDA device code
src/engine/         IEngine abstraction:
                   cpu_engine   — std::jthread pool
                   cuda/        — kernels.cu (persistent search kernel +
                                  device self-test) and cuda_engine.cpp
                                  (CUDA runtime API host side)
                   opencl/      — opencl_kernels.cl (the same persistent
                                  search kernel as OpenCL C 1.2 source:
                                  embedded at build time, compiled by the
                                  driver at runtime, host-simulable as C++
                                  via opencl_host_sim.hpp) and
                                  opencl_engine.cpp (OpenCL host side)
src/app/            hand-rolled CLI options, the runner loop, main
src/util/           thread-safe queue, Go-style duration formatting,
                   print/println polyfill (libstdc++ 13 has no <print>)
tests/              googletest suite + fe_oracle (a deliberately simple
                   256-bit reference implementation) + generated golden vectors
subprojects/        gtest.wrap -- the pinned wrapdb wrap that fetches GoogleTest
                   v1.18.0 as a Meson subproject when no system package is present
```

The only non-system dependency is googletest, and it is external: a system
package is used when present, otherwise a pinned GoogleTest v1.18.0 is
fetched at configure time (Meson wrapdb wrap / CMake FetchContent) — nothing
is vendored in the repository. Both
engines derive seeds the same way —
`seed = base(24 random bytes) || lane(u32 LE) || attempt(u32 LE)` — which
makes runs reproducible and lets the tests cross-check CPU and GPU logic.

### Verification strategy

* **golden vectors**: RFC 8032 keygen vectors, the 17 seed→pub→IPv6 vectors
  from the old project, the yggdrasil-go `address_test.go` vector, and
  generated vectors (PyNaCl/hashlib are the source of truth —
  `scripts/gen_test_vectors.py` regenerates and re-verifies everything);
* **oracle fuzzing**: 400 random pairs per run, every fe25519 operation
  (add/sub/mul/sq/invert/neg/parity/pack) cross-checked against a naive
  256-bit big-integer oracle;
* **point decompression round-trip**: every encoded point decodes back via
  the ref10-style sqrt recovery of x (`fe_sqrt_ratio`) and re-encodes
  byte-identically — the golden small multiples, edge points (the identity,
  the order-4 point) and random comb outputs; a flipped sign bit decodes to
  the negated point, and non-curve encodings are rejected;
* **kernel simulation**: `kernels.cu` compiles in host-simulation mode
  (`-DYGG_CUDA_HOST_SIM`) into the unit tests — the exact kernel body runs
  single-threaded and its first hits must match the deterministic golden
  search vectors (a CUDA build replaces these three tests with
  `Cuda.RealDeviceSearch`, which runs a short live search on the visible
  device and re-verifies every hit with the host-side address computation);
* **OpenCL kernel simulation**: `opencl_kernels.cl` — the same search as
  OpenCL C 1.2 — also compiles as host C++ (the `opencl_host_sim.hpp`
  prelude) into the unit tests: every .cl primitive (field arithmetic,
  the inversion ladders, the Montgomery batch inversion, SHA-512, keygen,
  the z-count) is fuzzed bit for bit against the oracle-verified host core,
  and the simulated kernel must reproduce the same deterministic golden
  first hits as the CUDA simulation; an OpenCL build adds
  `Opencl.RealDeviceSearch` (a short live search with every hit re-verified
  by the host-side address computation) — hence 73 tests in a CPU build,
  71 with CUDA, 74 with OpenCL;
* **device self-test**: on `--gpu` and `--opencl` the engine first computes
  three RFC 8032 vectors *on the device* and refuses to start on any
  mismatch;
* coverage is measured with gcovr (crypto core 97–100%).

## Benchmarks

Measured on a 24-thread x86_64 desktop CPU with an RTX 3060 (gcc 15.2,
Meson release / `-O3`; the gpu line comes from a CUDA build):

```
sha512(32B)      :   4.3 M hashes/s  (1 thread)
ed25519 keygen   :  0.05 M keys/s    (1 thread)
ed25519 keygen(b) : 0.08 M keys/s    (1 thread, batched)
fe sqrt(u/v)     :  0.09 M ops/s    (1 thread)
cpu engine       :  1.08 M keys/s   (24 threads)
gpu engine       :     25 M keys/s   (RTX 3060, 28 SMs)
```

An OpenCL build of the same machine appends an `opencl engine` line: the
algorithm and the seed layout are identical to the CUDA backend, but the
kernel is JIT-compiled by the driver and the grid sizing is an estimate —
expect somewhat below the CUDA number and tune with `-B/--blocks`.

A single keygen is dominated by the fixed-base scalar multiplication — the
SHA-512 share is negligible, so tuning the hash alone would not move the
number. Field inversion, the second-largest block, is optimised in bulk:
`fe_invert` walks the standard 254-squaring/11-multiplication addition
chain, and both engines generate keys in batches of 16 with a single
Montgomery batch inversion per batch (the `ed25519 keygen(b)` bench line).
Point decoding keeps its own full-size exponentiation — the `fe sqrt(u/v)`
bench line recovers x from y ref10-style at the price of roughly one
standalone inversion — and lives off the keygen path: it serves the
decompression round-trip tests and any future verify-style workload.
The scalar multiplication itself is a radix-8 comb: 32 windows of 8 bits,
each entry precomputed in the (y+x, y−x, 2dxy) form, so one mixed addition
costs 7 field multiplications — down from 9 per 4-bit window over 64
windows, i.e. 576 → 224 multiplications per key. On the GPU the search
kernel stages each 256-entry window row (30 KiB) in shared memory for the
whole block, and the resident-block count per SM comes from the occupancy
calculator (shared-memory bound). The numbers in this section are from the
current comb build; a live `-v` GPU run gives the steady-state rate.
24 threads do not give 24× one thread here: on an SMT desktop the pool spans
both siblings of each core and the ALU-bound arithmetic reaches ≈0.55×
per-thread efficiency (1.08M/s measured vs ≈1.9M/s ideal). The CPU core
stays simple and portable (26/25-bit limbs). The same code
built with `-march=native` usually gains a few tens of percent:

```bash
meson setup build-native -Dbuildtype=release -Dcpp_args="-march=native"
```

On the GPU the same keygen runs inside the persistent kernel, one lane per
thread; the short bench sample above (≈25 Mkeys/s) includes the launch and
warm-up, while a live search (`-v`) on the same first-generation RTX 3060
sustains ≈26 Mkeys/s — ×2.1 over the ≈12.1 Mkeys/s of the batch-inversion
build and ×3.6 over the ≈7.1 Mkeys/s the optimisation campaign started
from.

## Security notes

* The per-run seed base comes from the OS CSPRNG (`std::random_device`,
  `getrandom(2)` on Linux), but within one run the seeds are a counter
  sequence — exactly like the `++seed` scheme of the old tool. **Use one key
  pair per run**; do not harvest multiple pairs from a single execution.
* The engine threshold (`-m`) only affects *which* hits are reported; it does
  not change which keys exist.
* Keys never leave the process; hits are printed and nothing is stored.

## Documentation

The API reference is generated with Doxygen directly from the sources (every
header carries `\file`/`\brief` doc comments) — locally:

```bash
meson compile -C build-meson docs        # -> build-meson/doxygen/html/index.html
cmake --build build --target docs       # the CMake build exposes the same target
```

On every push to `main` CI republishes the reference to the `gh-pages` branch
(GitHub Pages). `docs/mainpage.hpp` is the landing page; the config template
is `docs/Doxyfile.in`.

## Code quality

* **clang-tidy** — the curated check list lives in `.clang-tidy`; the
  hard-error set includes `modernize-avoid-c-arrays`, so a reintroduced
  `uint8_t addr[16]` fails the lint. Run it locally with
  `meson compile -C build-meson clang-tidy` (or
  `scripts/run_clang_tidy.sh <builddir>`). `kernels.cu` has no
  compile_commands.json entry (nvcc runs via a custom_target), but its logic
  is still linted through `tests/test_cuda.cpp`, which includes it in
  host-simulation mode.
* **Sanitizers** — `meson compile -C build-meson test-sanitize` (or
  `scripts/test_sanitizers.sh`) builds a separate CPU-only copy with
  `-Db_sanitize=address,undefined` and runs the whole suite under
  AddressSanitizer + UndefinedBehaviorSanitizer.
* **Coverage** — see the CMake section above (gcovr, crypto core 97–100%).
* **CI** (`.github/workflows/`) — on every push/PR: CPU build+test (Meson
  and CMake), a real nvcc CUDA build (device tests skip on CPU-only runners),
  clang-tidy, the sanitizer run and the Doxygen build; tags `v*` additionally
  cut a release with the source and a portable CPU binary. Add a self-hosted
  runner with a GPU to the `build-cuda` job (or a dedicated workflow) to get
  the device-side tests on real hardware in CI.

## Code style

Beyond the clang-tidy checks, the codebase follows three conventions:

* logical operators are spelled `not` / `and` / `or` (alternative operator
  spellings), never `!` / `&&` / `||`;
* fixed-size byte buffers are `std::array<uint8_t, N>` (or the `Blob` types
  built on it), never C arrays;
* strings are `std::string` / `std::string_view`, never `char` buffers.

The crypto core under `src/core/` additionally stays within a C++17 subset
(no exceptions, RTTI, or allocations) so the same headers compile as host
C++23 and as CUDA device code — see `src/core/portable.hpp`.

## Credits and licences

* `yggdrasil-cpp-genkeys` (MIT, oldnick85) — the predecessor CPU-only miner
  by the same author. The CLI conventions, the candidate comparison rules,
  the thread-safe queue, the Go-style duration formatting, the counter-mode
  seed design and the golden test vector set originate there.
* [yggdrasil-go](https://github.com/yggdrasil-network/yggdrasil-go) (LGPLv3,
  with a special exception, see its LICENSE file) — the Yggdrasil addressing
  scheme (`src/address/address.go`: AddrForKey / SubnetForKey) re-implemented
  here in `src/core/ygg_address.hpp`; the reference vector from its
  `address_test.go` is used in the test suite.
* [googletest](https://github.com/google/googletest) (BSD-3-Clause) — the test
  framework, consumed as an external dependency: the system package when
  present, otherwise pinned v1.18.0 fetched at configure time (Meson wrapdb
  wrap / CMake FetchContent) — nothing is vendored. The CLI parser is
  hand-rolled and has no third-party code at all.
* The ed25519/curve25519 implementation in `src/core/` was written for this
  project and is validated against RFC 8032 test vectors, PyNaCl-generated
  vectors and an independent big-integer oracle.

This project is MIT-licensed — see [LICENSE](LICENSE).
