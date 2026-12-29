#!/usr/bin/env bash
# Create a second, disposable checkout. All outputs have their own namespace.
set -euo pipefail
test -f configs/inputs.json
revision=$(git rev-parse --verify HEAD)
mkdir -p .local
folder=$(mktemp -d "$PWD/.local/reproduction.XXXXXXXX")
git clone --quiet --no-hardlinks --no-checkout . "$folder"
git -C "$folder" checkout --quiet --detach "$revision"
cd "$folder"
mkdir -p .local/logs .local/panels
printf '{"revision":"%s"}\n' "$revision" >.local/rerun.json
# Keep the expected checksums of the independently pinned prompt implementation.
mv results .local/original-results
mkdir results
cp .local/original-results/prompt-check.json results/
if test -f configs/locked.json; then mv configs/locked.json .local/original-locked.json; fi
printf '%s\n' "$folder"
