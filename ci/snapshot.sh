#!/usr/bin/env bash
# Test the immutable integration tree supplied as a commit or tree ID in an isolated directory.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
tree=$(git rev-parse --verify "${1:-HEAD}^{tree}")
mkdir -p .local/ci
testdir=$(mktemp -d "$PWD/.local/ci/check.XXXXXXXX")
trap 'rm -rf -- "$testdir"' EXIT
git archive "$tree" | tar -xf - -C "$testdir"
for model in SmolLM2-135M-Instruct SmolLM2-1.7B-Instruct; do
  src=".local/models/$model"
  if test -f "$src/tokenizer.json"; then
    mkdir -p "$testdir/$src"
    cp "$src"/{config.json,tokenizer.json,tokenizer_config.json,special_tokens_map.json} "$testdir/$src/"
  fi
done
(
  cd "$testdir"
  bash ci/check.sh
)
printf '%s\n' "$tree" > ".local/ci/$tree.ok"
printf 'CPU integration tests passed for tree %s\n' "$tree"
