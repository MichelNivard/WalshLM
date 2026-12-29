#!/usr/bin/env bash
# Test the immutable integration tree supplied as a commit or tree ID in an isolated directory.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
tree=$(git rev-parse --verify "${1:-HEAD}^{tree}")
mkdir -p .local/ci
testdir=$(mktemp -d "$PWD/.local/ci/check.XXXXXXXX")
trap 'rm -rf -- "$testdir"' EXIT
git archive "$tree" | tar -xf - -C "$testdir"
(
  cd "$testdir"
  bash ci/check.sh
)
printf 'CPU integration tests passed for tree %s\n' "$tree"
