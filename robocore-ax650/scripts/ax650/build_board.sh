#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
toolchain=${AX650_TOOLCHAIN:-/root/Projects/aim/robocore-toolchain}
runtime=${AX650_RUNTIME:-/root/Projects/aim/robocore-runtime}
# 仅暴露 Boost 头文件，避免 /usr/include 覆盖 Conda 编译器的 libc sysroot。
mkdir -p "$repo/build/sdk-headers"
ln -sfn /usr/include/boost "$repo/build/sdk-headers/boost"
"$toolchain/bin/cmake" -S "$repo" -B "$repo/build" -G Ninja \
  -DCMAKE_CXX_COMPILER="$toolchain/bin/aarch64-conda-linux-gnu-g++" \
  -DCMAKE_MAKE_PROGRAM="$toolchain/bin/ninja" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_BUILD_RPATH="$runtime;/soc/lib" \
  '-DCMAKE_EXE_LINKER_FLAGS=-Wl,-rpath-link,/usr/lib/aarch64-linux-gnu -Wl,-rpath-link,/usr/lib -Wl,-rpath-link,/soc/lib -Wl,--allow-shlib-undefined' \
  -DOpenCV_DIR=/usr/lib/aarch64-linux-gnu/cmake/opencv4 \
  -DEigen3_DIR=/usr/share/eigen3/cmake \
  -DBoost_INCLUDE_DIR="$repo/build/sdk-headers" \
  -DROBOCORE_WITH_IO=ON -DROBOCORE_WITH_FOXGLOVE=OFF \
  -DROBOCORE_BUILD_DEMOS=OFF -DROBOCORE_INFERENCE_BACKEND=AX650 -DBUILD_TESTING=ON
"$toolchain/bin/cmake" --build "$repo/build" -j "${BUILD_JOBS:-2}"
ldd -r "$repo/build/auto_aim_sentry"
