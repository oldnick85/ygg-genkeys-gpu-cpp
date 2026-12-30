# ygg-genkeys-gpu-cpp -- meson build (the alternative to CMake).
project('ygg-genkeys-gpu-cpp', 'cpp',
  version: '0.3.0',
  license: 'MIT',
  default_options: [
    'cpp_std=c++23',
    'warning_level=2',
    'b_ndebug=if-release',
  ])

fs = import('fs')

root_inc = include_directories('include', 'src')

# ---------------------------------------------------------------- version.h
conf = configuration_data()
conf.set('PROJECT_NAME', meson.project_name())
conf.set('PROJECT_VERSION', meson.project_version())
version_h = configure_file(
  input: 'src/app/version.h.in',
  output: 'version.h',
  configuration: conf)

# ---------------------------------------------------------------- CUDA
cuda_enabled = false
cuda_inc = []
nvcc = find_program('nvcc', required: false)
if not nvcc.found()
  if get_option('enable_cuda')
    message('nvcc not found -- building CPU-only (use -Denable_cuda=false to silence)')
  endif
endif

kernels_o = []
cuda_deps = []
cuda_defines = []
if nvcc.found()
  cuda_enabled = true
  nvcc_path = nvcc.full_path()
  cuda_root = fs.parent(fs.parent(nvcc_path))  # typically /usr/local/cuda
  arch = get_option('gpu_arch')
  # nvcc host compiler override: CUDA 12.x refuses host gcc newer than the
  # toolkit supports; point -ccbin at an older g++ (see README).
  ccbin = get_option('nvcc_ccbin')

  # nvcc is not a language meson knows, so kernels.cu is compiled through a
  # custom_target and linked as an object (see meson issue #1003 for the
  # pattern). Plain -c (whole-program device compilation) embeds the fatbin
  # and its registration into kernels.o, so the object links with the
  # ordinary host linker + cudart. (--device-c would produce relocatable
  # device code whose __cudaRegisterLinkedBinary symbols are only resolved
  # by a separate device-link step this project does not have.)
  kernels_o = custom_target('kernels',
    input: 'src/engine/cuda/kernels.cu',
    output: 'kernels.o',
    command: [
      nvcc_path,
      ccbin != '' ? ['-ccbin', ccbin] : [],
      '-O3',
      '-std=c++17',
      # kernels.cu and the shared crypto headers use std::array members
      # (operator[], data(), ...) from __host__ __device__ code, and the
      # hit-ring mailbox is indexed directly inside the __global__ kernel.
      # Those member functions are host-only constexpr functions, which nvcc
      # only allows on the device side with this extension: without it every
      # such call from a __host__ __device__ function is a #20013-D/#20015-D
      # warning, and a direct call from a __global__ entry point is a HARD
      # ERROR ("calling a constexpr __host__ function ... is not allowed").
      '--expt-relaxed-constexpr',
      '-arch=' + arch,
      '-c',
      '-x', 'cu',
      '-I' + meson.current_source_dir() / 'src',
      '@INPUT@',
      '-o', '@OUTPUT@',
    ])
  cuda_defines += ['-DYGG_HAVE_CUDA=1']
  # Host-side sources (cuda_engine.cpp) include <cuda_runtime.h>; the
  # toolkit headers live in <cuda_root>/include both for /usr/local/cuda
  # style toolkits and for distro packages (/usr/bin/nvcc -> /usr). Marked
  # as SYSTEM: the toolkit is third-party, so -Wall and clang-tidy leave
  # its headers alone.
  if fs.is_dir(cuda_root / 'include')
    cuda_inc = include_directories(cuda_root / 'include', is_system: true)
  endif
  cudart = meson.get_compiler('cpp').find_library('cudart',
    dirs: [cuda_root / 'lib64', cuda_root / 'lib'],
    required: false)
  if cudart.found()
    cuda_deps += [cudart]
  else
    message('libcudart not found in ' + cuda_root + ' -- checking default paths')
    cudart = meson.get_compiler('cpp').find_library('cudart', required: false)
    if cudart.found()
      cuda_deps += [cudart]
    else
      error('nvcc found but libcudart is not; set CUDA_HOME or add the toolkit lib dir')
    endif
  endif
endif

# ---------------------------------------------------------------- OpenCL
# Optional third backend (-Denable_opencl=true): the kernels are OpenCL C
# source (opencl_kernels.cl) compiled by the DRIVER at runtime, so the build
# only needs the ICD loader + headers (ocl-icd-opencl-dev on Debian/Ubuntu)
# and embeds the source text via a small codegen step (scripts/embed_cl.py).
opencl_enabled = false
opencl_deps = []
opencl_defines = []
opencl_kernels_str = []
if get_option('enable_opencl')
  opencl_dep = dependency('OpenCL', required: false)
  if not opencl_dep.found()
    message('OpenCL not found (install ocl-icd-opencl-dev) -- building without the OpenCL backend (use -Denable_opencl=false to silence)')
  else
    opencl_enabled = true
    opencl_defines += ['-DYGG_HAVE_OPENCL=1']
    opencl_deps += [opencl_dep]
    # opencl_kernels.cl -> opencl_kernels_str.h (a raw-string header with
    # the verbatim kernel source; the driver compiles it at runtime).
    python3 = find_program('python3', required: true)
    opencl_kernels_str = custom_target('opencl_kernels_str',
      input: 'src/engine/opencl/opencl_kernels.cl',
      output: 'opencl_kernels_str.h',
      command: [python3, files('scripts/embed_cl.py'), '@INPUT@', '@OUTPUT@'])
  endif
endif

# ---------------------------------------------------------------- core
# runner.cpp lives in this library: the YGG_HAVE_* defines must reach it here
# (the exe/test/bench targets only add the engine objects themselves).
ygg_core_lib = static_library('ygg_genkeys_core',
  'src/engine/cpu_engine.cpp',
  'src/app/options.cpp',
  'src/app/runner.cpp',
  version_h,
  include_directories: root_inc,
  cpp_args: cuda_defines + opencl_defines,
  install: false)

# ---------------------------------------------------------------- app
exe_srcs = ['src/app/main.cpp']
if cuda_enabled
  exe_srcs += ['src/engine/cuda/cuda_engine.cpp', kernels_o]
endif
if opencl_enabled
  exe_srcs += ['src/engine/opencl/opencl_engine.cpp', opencl_kernels_str]
endif
exe = executable('ygg-genkeys-gpu-cpp', exe_srcs,
  include_directories: [root_inc] + cuda_inc,
  link_with: ygg_core_lib,
  dependencies: cuda_deps + opencl_deps,
  cpp_args: cuda_defines + opencl_defines,
  install: true)

# ---------------------------------------------------------------- tests
if get_option('build_tests')
  # GoogleTest is an external dependency -- nothing is vendored. Two ways to
  # get it, tried in order:
  #   1. the system package: pkg-config gtest.pc (libgtest-dev on Debian/Ubuntu,
  #      gtest-devel on Fedora, googletest from Homebrew);
  #   2. the pinned wrapdb wrap in subprojects/gtest.wrap: on the first setup
  #      Meson downloads GoogleTest v1.18.0 and builds it as a subproject
  #      (its patch declares gtest_dep / gtest_main_dep and overrides the
  #      'gtest' dependency name).
  # The lookup happens only for test builds, so -Dbuild_tests=false needs
  # neither googletest nor network.
  gtest_dep = dependency('gtest', fallback: ['gtest', 'gtest_dep'], required: false)
  if not gtest_dep.found()
    error('googletest (gtest) not found -- Meson fetches it automatically via subprojects/gtest.wrap on first setup (needs network once); otherwise install libgtest-dev (Debian/Ubuntu), gtest-devel (Fedora) or googletest (Homebrew), or configure with -Dbuild_tests=false')
  endif
  test_srcs = [
    'tests/test_main.cpp',
    'tests/test_sha512.cpp',
    'tests/test_fe25519.cpp',
    'tests/test_ge25519.cpp',
    'tests/test_ed25519.cpp',
    'tests/test_address.cpp',
    'tests/test_bytes.cpp',
    'tests/test_candidate.cpp',
    'tests/test_seed_sequence.cpp',
    'tests/test_queue.cpp',
    'tests/test_options.cpp',
    'tests/test_cpu_engine.cpp',
    'tests/test_format.cpp',
    'tests/test_runner.cpp',
    'tests/test_cuda.cpp',
    'tests/test_opencl.cpp',
  ]
  if cuda_enabled
    test_srcs += ['src/engine/cuda/cuda_engine.cpp', kernels_o]
  endif
  # test_opencl.cpp hosts the .cl host-simulation tests in EVERY build (no
  # OpenCL runtime needed); the real-device test compiles only when the
  # backend is enabled.
  if opencl_enabled
    test_srcs += ['src/engine/opencl/opencl_engine.cpp', opencl_kernels_str]
  endif
  tests_exe = executable('ygg_genkeys_tests', test_srcs,
    include_directories: [root_inc, include_directories('tests')] + cuda_inc,
    link_with: ygg_core_lib,
    cpp_args: cuda_defines + opencl_defines,
    dependencies: [gtest_dep, dependency('threads')] + cuda_deps + opencl_deps)
  test('ygg_genkeys_tests', tests_exe, timeout: 300)
endif

# ---------------------------------------------------------------- bench
if get_option('build_bench') and not get_option('enable_coverage')
  bench_srcs = ['tests/bench.cpp']
  if cuda_enabled
    bench_srcs += ['src/engine/cuda/cuda_engine.cpp', kernels_o]
  endif
  if opencl_enabled
    bench_srcs += ['src/engine/opencl/opencl_engine.cpp', opencl_kernels_str]
  endif
  executable('ygg_genkeys_bench', bench_srcs,
    include_directories: [root_inc] + cuda_inc,
    link_with: ygg_core_lib,
    cpp_args: cuda_defines + opencl_defines,
    dependencies: cuda_deps + opencl_deps)
endif

# ---------------------------------------------------------------- coverage
if get_option('enable_coverage')
  add_project_arguments('--coverage', language: 'cpp')
  add_project_link_arguments('--coverage', language: 'cpp')
endif

# ---------------------------------------------------------------- docs (doxygen)
doxygen = find_program('doxygen', required: false)
if doxygen.found()
  doxy_conf = configuration_data()
  doxy_conf.set('PROJECT_NAME', meson.project_name())
  doxy_conf.set('PROJECT_VERSION', meson.project_version())
  doxy_conf.set('OUTPUT', meson.current_build_dir() / 'doxygen')
  doxy_conf.set('INPUT', ' '.join([
      meson.current_source_dir() / 'docs',
      meson.current_source_dir() / 'include',
      meson.current_source_dir() / 'src',
      meson.current_source_dir() / 'tests',
    ]))
  doxyfile = configure_file(
    input: 'docs/Doxyfile.in',
    output: 'Doxyfile',
    configuration: doxy_conf)
  run_target('docs',
    command: [doxygen, doxyfile])
else
  message('doxygen not found -- the "docs" target is unavailable (install doxygen and reconfigure)')
endif

# ---------------------------------------------------------------- clang-tidy
clang_tidy = find_program('clang-tidy', required: false)
if clang_tidy.found()
  run_target('clang-tidy',
    command: [files('scripts/run_clang_tidy.sh'), meson.current_build_dir()])
  message('clang-tidy target: meson compile -C <builddir> clang-tidy')
else
  message('clang-tidy not found -- the "clang-tidy" target is unavailable (install clang-tidy and reconfigure)')
endif

# ---------------------------------------------------------------- sanitizers
# Full suite under ASan+UBSan in a separate CPU-only build directory.
run_target('test-sanitize',
  command: [files('scripts/test_sanitizers.sh'), 'build-sanitize'])
message('sanitizer target: meson compile -C <builddir> test-sanitize (build-sanitize/ is created at the repo root)')
