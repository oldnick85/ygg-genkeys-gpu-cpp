#!/bin/sh
# run_clang_tidy.sh -- run clang-tidy over the project's own translation
# units using a build directory's compile_commands.json (Meson and CMake
# both generate one).
#
# Usage: scripts/run_clang_tidy.sh <build-dir> [clang-tidy args...]
#
# Notes:
#  * diagnostics from system headers (CUDA toolkit, googletest) are
#    suppressed by .clang-tidy's HeaderFilterRegex;
#  * kernels.cu is compiled through nvcc (a custom_target), so it has no
#    entry in compile_commands.json; its logic is still linted through
#    tests/test_cuda.cpp, which includes kernels.cu in host-simulation mode.
set -e
cd "$(dirname "$0")/.."

BUILD_DIR="${1:?usage: run_clang_tidy.sh <build-dir> [clang-tidy args...]}"
shift

command -v clang-tidy >/dev/null 2>&1 || {
    echo "error: clang-tidy not found (apt install clang-tidy / brew install clang-tidy)" >&2
    exit 1
}
[ -f "$BUILD_DIR/compile_commands.json" ] || {
    echo "error: $BUILD_DIR/compile_commands.json missing (reconfigure the build)" >&2
    exit 1
}

# Translation units of the project itself. Paths are resolved against each
# entry's directory: meson records them relative to the build dir, and we
# run from the source root. A file compiled for several targets (e.g.
# cuda_engine.cpp in the app, the tests and the bench) is linted ONCE: the
# source is the same, so are the findings.
TUS=$(python3 - "$BUILD_DIR" <<'EOF'
import json, os, sys
db = json.load(open(sys.argv[1] + "/compile_commands.json"))
seen = set()
for entry in db:
    f = entry["file"]
    if not os.path.isabs(f):
        f = os.path.normpath(os.path.join(entry["directory"], f))
    if f in seen:
        continue
    seen.add(f)
    print(f)
EOF
)

echo "clang-tidy over $(echo "$TUS" | wc -l) translation units (config: .clang-tidy)"
# shellcheck disable=SC2086  # TUS is a newline-separated list of paths
echo "$TUS" | xargs clang-tidy --quiet -p "$BUILD_DIR" "$@"
echo "clang-tidy: clean"
