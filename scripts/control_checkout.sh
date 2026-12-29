#!/usr/bin/env bash
# Independent NVFP4 output tree. Share pinned inputs only, never runs or fitted weights.
set -euo pipefail
test -f configs/inputs.json
revision=$(git rev-parse --verify HEAD)
for f in configs/locked.json configs/nvfp4.json results/registry.json; do
    git show "$revision:$f" | cmp - "$f"
done
python3 -m scripts.audit_lock >&2
folder=$(mktemp -d "$PWD/.local/nvfp4.XXXXXXXX")
git clone --quiet --no-hardlinks --no-checkout . "$folder"
git -C "$folder" checkout --quiet --detach "$revision"
mkdir -p "$folder/.local/models" "$folder/.local/logs"
for key in SmolLM2-{135M,1.7B}{,-Instruct}; do
    test -s "$PWD/.local/models/$key/model.safetensors"
    ln -s "$PWD/.local/models/$key" "$folder/.local/models/"
done
for kind in splits clean; do
    test -d "$PWD/.local/$kind"
    ln -s "$PWD/.local/$kind" "$folder/.local/"
done
ln -s "$PWD/.local/STOP" "$folder/.local/STOP"
printf '%s\n' "$folder"
