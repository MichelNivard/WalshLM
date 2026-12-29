# GGML extension

Use only with the pinned llama.cpp revision. The Python adapter inserts the additional type definitions, validators, scalar scale requirements and source for each kernel. It generates C and HIP constants from the same deterministic NumPy reference. Apply once to a clean tree. Standard llama.cpp builds do not implement these private types. Never feed an untrusted file to a development build.

```bash
git clone https://github.com/ggml-org/llama.cpp .local/src/llama.cpp
git -C .local/src/llama.cpp checkout --detach e7cf044795a45a80a7882f2399a462ab7135e521
python -m runtime.adapt .local/src/llama.cpp
bash runtime/build.sh cpu
python -m runtime.linear_test cpu
# For matching gfx1100 hardware, set ROCM_PATH to the SDK root.
# If automatic C++ header selection fails on Ubuntu 24.04 with g++-13
export EXTRA_HIP_FLAGS=--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/13
bash runtime/build.sh hip
ROCR_VISIBLE_DEVICES=0 python -m runtime.linear_test hip
```

The measured CPU build used CMake 3.31.10, Ninja 1.13.2, and the ROCm Python environment for exporting, with sentencepiece 0.2.1 and protobuf 4.25.8 added via a separate import path. The following example is for the initial development fit, before selecting any finalists. Both input directories must exist.

```bash
k=SmolLM2-135M
mkdir -p .local/gguf
python .local/src/llama.cpp/convert_hf_to_gguf.py --outtype bf16 --outfile ".local/gguf/$k-bf16.gguf" ".local/models/$k"
python -m runtime.export .local/src/llama.cpp ".local/initial/$k/w2" ".local/gguf/$k-bf16.gguf" ".local/gguf/$k-w2.gguf"
```

Run the development check with `python -m runtime.check cpu` after converting all four formats (nv, w4, pair, w2) and the BF16 templates for both small checkpoints. The binary worker takes local arrays of token IDs over pipes. It is for measurement only. Source weights and a BF16 template are needed during export. The resulting GGUF embeds the tokenizer, applicable chat template, projections, scalar gains, tied matrix and norms needed for inference.

## CLI and local HTTP checks

The internal HIP development check ran the following commands with a single RX 7900 XT visible. Set the SDK library path as in the build. Replace the server port if in use.

```bash
export ROCR_VISIBLE_DEVICES=1
bin=.local/build-hip/bin
"$bin/llama-cli" -m .local/gguf/SmolLM2-135M-Instruct-pair.gguf -ngl 99 -ctk bf16 -ctv bf16 -c 512 -t 3 --no-warmup --temp 0 --seed 1729 --simple-io --single-turn --color off --no-display-prompt -n 16 -p 'What is the opposite of cold?'
"$bin/llama-server" -m .local/gguf/SmolLM2-135M-Instruct-pair.gguf -ngl 99 -ctk bf16 -ctv bf16 -c 512 -t 3 --no-warmup --temp 0 --seed 1729 --no-webui --host 127.0.0.1 --port 9931 -np 1
```

With the standalone server closed, run `python -m runtime.smoke hip` to test with a dynamically selected loopback port and the initial models. This sends two chat turns with the first answer included in the second request, then tests Base completion with the w2 file. No external API or judge receives the inputs. The CLI test hashes its whole output including decorations and speed text, which will vary. For exact numerical checks use the worker and the separate validation results.

## Packaged model checks

The larger rehearsal uses the completion binary for Base, the chat CLI for Instruct and a temporary loopback HTTP server with a fresh random API key. Each process must assign all 24 layers to the requested backend. The test hashes the actual CLI answer with leading and trailing whitespace removed, checks the server's template bytes and token IDs against the packaged tokenizer and requests a follow-up that includes the server's first answer. A termination at the token cap is recorded separately from an end-of-turn stop. Run from the project root after preparing the packages.

```bash
export HF_HUB_OFFLINE=1
LLAMA_BUILD=.local/build-cpu python -m runtime.release_smoke cpu --preflight
LLAMA_BUILD=.local/build-hip ROCR_VISIBLE_DEVICES=1 python -m runtime.release_smoke hip --preflight
```

Omit `--preflight` for the six release packages. The alternative experiment build paths are `.local/range-cpu` and `.local/range-hip`. See [the interface records](../results/interfaces) for digests, prompts by hash, token counts, finish reasons and placement. These checks do not rate answer quality.

## Profiling without power changes

Run the following on an otherwise idle workstation with the matching HIP SDK and the pinned extension applied. The microbenchmarks generate their own inputs. The instrumented version counts every packed byte and FP32 input read by every participating lane. It adds device-side counters and checks outputs against the uninstrumented kernels. It runs separately from all timing comparisons. Hardware can combine simultaneous requests or satisfy them in cache. The arrays of counts measure source-level access and reuse.

```bash
export LLAMA_TREE=.local/src/llama.cpp
export ROCR_VISIBLE_DEVICES=1
python -m runtime.probe_build
python -m runtime.probe check
python -m runtime.access build
python -m runtime.access trace
python -m runtime.triton_profile check
python -m runtime.probe profile
python -m runtime.triton_profile profile
```

The optional hardware counter test extracts three AMD packages under the workspace. It uses six copies with 128 MiB of known data per direction and verifies every destination word. It checks read transaction sizes and wave counts before interpreting the measurements. The profiler may warn about the unsupported integrated GPU while profiling a discrete card. See [AMD’s profiling documentation](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/how-to/using-rocprofv3.html) for the limitations of performance monitors on RDNA 3 under automatic power management. Preserve machine settings and report any failed validation.

```bash
python -m scripts.hip_local --profiler
P="$PWD/.local/profiler/staging/opt/rocm-6.4.4"
export PATH="$P/bin:$PATH" LD_LIBRARY_PATH="$P/lib:$ROCM_PATH/lib:${LD_LIBRARY_PATH:-}"
ROCR_VISIBLE_DEVICES=1 python -m runtime.counters idle
```

## Reusing and checking the selected kernels

The checked-in profile inputs were captured before installing the dispatch, on commit 18de41b with the same kernels as 953e57f. For inference keep both input traces, the choice file and generated code together. The HIP build checks them before it modifies the adapted source. Set `LLAMA_TREE` and `LLAMA_BUILD` consistently. The standalone probe also needs the adapted headers. Run these checks with the study Python environment active.

```bash
export LLAMA_TREE=.local/src/llama.cpp LLAMA_BUILD=.local/build-hip
export ROCR_VISIBLE_DEVICES=1
python -m runtime.tuning --verify
python -m scripts.tile_stats --verify
python -m runtime.probe_build
python -m runtime.dispatch_test hip
python -m runtime.dispatch_test triton
python -m runtime.linear_test hip --selected
```

Use a separate checkout with a fresh llama.cpp tree to repeat the randomized profiles. Move the original version of each generated file to a separate directory before replacing it. The generated outputs are `runtime/choices.h`, `walshlm/tiles.py`, `results/kernel-choices.json` and `results/kernel-sensitivity.json`. With new traces in place, run `python -m runtime.tuning` and `python -m scripts.tile_stats`, then build and check again. New timing draws can select different implementations. They are unsuitable for reproducing a specific release's numerical checks.

Both implementations compare 10 formats × 7 matrix shapes × 3 input lengths. Original and matched NVFP4 use the same decoder. The default CLI kernel on ROCm is 3. In a Python program pass `version=3` to `walshlm.loader.load` for that same choice. The older function default is 1. Version 2 is the comparison used for development latency. At unprofiled input lengths below 128 the dispatch uses the previous reference implementation. Lengths 128 and above use the 128-input profile. The GPU measurements apply to the tested gfx1100 hardware. The CPU reference does not use this dispatch.
