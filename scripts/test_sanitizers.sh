#!/bin/sh
# test_sanitizers.sh -- build a sanitizer-instrumented CPU-only copy of the
# project and run the full googletest suite under AddressSanitizer +
# UndefinedBehaviorSanitizer.
#
# Usage: scripts/test_sanitizers.sh [build-dir]     (default: build-sanitize)
#
# The build directory is created next to the other build directories in the
# source tree and reused on subsequent runs. Equivalent Meson invocation:
#   meson setup build-sanitize -Dbuildtype=debugoptimized -Denable_cuda=false \
#       -Db_sanitize=address,undefined -Db_lundef=false && meson test -C build-sanitize
set -e
cd "$(dirname "$0")/.."

BUILD_DIR="${1:-build-sanitize}"

if [ ! -f "$BUILD_DIR/build.ninja" ]; then
    meson setup "$BUILD_DIR" \
        -Dbuildtype=debugoptimized \
        -Denable_cuda=false \
        -Db_sanitize=address,undefined \
        -Db_lundef=false
fi

meson test -C "$BUILD_DIR" --print-errorlogs
