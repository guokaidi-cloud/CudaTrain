#!/usr/bin/env bash
set -euo pipefail
demo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
nvcc_bin="${NVCC:-/usr/local/cuda/bin/nvcc}"
mkdir -p "$demo_dir/build"
for demo in tmem_roundtrip tcgen05_async_mma; do
    "$nvcc_bin" -std=c++17 -O3 -lineinfo -gencode arch=compute_110a,code=sm_110a \
        "$demo_dir/$demo.cu" -o "$demo_dir/build/$demo"
done
printf 'Built Thor sm_110a demos in %s/build\n' "$demo_dir"
