#!/usr/bin/env bash
# Run in the WalshLM root after python -m runtime.adapt .local/src/llama.cpp
set -euo pipefail
kind=$1
tree=${LLAMA_TREE:-.local/src/llama.cpp}
build=${LLAMA_BUILD:-.local/build-$kind}
bin=$build/bin
flags=()
case "$kind" in
    hip)
        if test -f runtime/choices.h; then "${WALSH_PYTHON:-python}" -m runtime.enable "$tree"; fi
        : "${ROCM_PATH:?set ROCM_PATH to the HIP SDK}"
        export HIP_PATH="$ROCM_PATH"
        export PATH="$ROCM_PATH/llvm/bin:$ROCM_PATH/bin:$PATH"
        export LD_LIBRARY_PATH="$ROCM_PATH/lib:${LD_LIBRARY_PATH:-}"
        flags=(-DGGML_HIP=ON -DGGML_HIP_RCCL=OFF -DGPU_TARGETS=gfx1100 -DCMAKE_HIP_ARCHITECTURES=gfx1100
               "-DCMAKE_HIP_COMPILER=$ROCM_PATH/llvm/bin/clang++" "-DCMAKE_HIP_COMPILER_ROCM_ROOT=$ROCM_PATH"
               "-DCMAKE_PREFIX_PATH=$ROCM_PATH" "-DCMAKE_HIP_FLAGS=--rocm-path=$ROCM_PATH ${EXTRA_HIP_FLAGS:-}")
        ;;
    cpu) ;;
    *) exit 2 ;;
esac
cmake -S "$tree" -B "$build" -G Ninja -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_OPENSSL=OFF \
    -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_UI=OFF \
    -DLLAMA_USE_PREBUILT_UI=OFF -DCMAKE_BUILD_TYPE=Release "${flags[@]}"
cmake --build "$build" -j "${JOBS:-2}" --target llama-cli llama-completion llama-server llama-bench llama-quantize
for target in worker linear; do
    g++ -O3 -std=c++17 "runtime/$target.cpp" "-I$tree/include" "-I$tree/ggml/include" "-L$bin" \
        -Wl,-rpath,'$ORIGIN' -lllama -lggml -lggml-base -o "$bin/walsh-$target"
done
