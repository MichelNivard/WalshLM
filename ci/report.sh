#!/usr/bin/env bash
# Report the result of ci/snapshot.sh on the matching public main commit.
# This script makes no changes to any branch or workflow.
set -euo pipefail
repo=MichelNivard/WalshLM
commit=$(git rev-parse --verify HEAD)
tree=$(git rev-parse --verify "$commit^{tree}")
test "$(cat ".local/ci/$tree.ok")" = "$tree"
test "$(git remote get-url origin)" = "https://github.com/$repo.git"
test "$(gh api user --jq '.id')" = 11858442
test "$(gh api "repos/$repo" --jq '.owner.id')" = 11858442
test "$(gh api "repos/$repo/commits/main" --jq '.sha')" = "$commit"
test "$(gh api "repos/$repo/git/commits/$commit" --jq '.tree.sha')" = "$tree"
context='WalshLM / local CPU'
prior=$(gh api "repos/$repo/commits/$commit/status" --jq '.statuses[] | select(.context=="WalshLM / local CPU") | .state')
if test "$prior" = success; then
  printf 'Already reported for %s\n' "$commit"
  exit 0
fi
gh api --method POST "repos/$repo/statuses/$commit" -f state=success -f context="$context" \
    -f description='Offline packed model smoke test and CPU unit suite passed on a Git archive' \
    -f target_url="https://github.com/$repo/blob/$commit/ci/snapshot.sh" --jq '[.context,.state,.sha]'

