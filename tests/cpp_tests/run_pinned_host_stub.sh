#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
out=$(mktemp)
trap 'rm -f "$out"' EXIT
"${CXX:-c++}" -std=c++17 -DUSE_CUDA -I include -I"${CUDA_HOME:-/usr/local/cuda}/include" \
    -ffunction-sections -fdata-sections -Wl,--gc-sections -Wl,--wrap=madvise -fsanitize=address \
    src/cuda/cuda_utils.cpp tests/cpp_tests/pinned_host_runtime_stub.cpp -o "$out"
"$out"
