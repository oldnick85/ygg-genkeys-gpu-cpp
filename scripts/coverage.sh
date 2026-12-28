#!/bin/sh
# Coverage: build with instrumentation, run tests, print the report.
set -e
cd "$(dirname "$0")/.."
cmake -S . -B build-cov -DCMAKE_BUILD_TYPE=Debug -DENABLE_CUDA=OFF \
      -DENABLE_COVERAGE=ON -DBUILD_BENCH=OFF
cmake --build build-cov -j
./build-cov/ygg_genkeys_tests > /dev/null
gcovr -r . --txt --gcov-ignore-parse-errors suspicious_hits.warn_once_per_file \
      -e 'tests/.*'
