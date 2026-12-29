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
