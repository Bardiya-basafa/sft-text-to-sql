#!/usr/bin/env bash
# First-time setup: create the public GitHub repo the notebooks clone from, then push.
# Later runs commit and push any new changes.
# Usage: bash scripts/publish_github.sh [repo-name]
set -euo pipefail
cd "$(dirname "$0")/.."

REPO_NAME="${1:-sft-text-to-sql}"

if [ ! -d .git ]; then
  git init -b main
fi

git add -A
if ! git diff --cached --quiet; then
  git commit \
    -m "Build text-to-SQL fine-tuning pipeline" \
    -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
fi

if git remote get-url origin >/dev/null 2>&1; then
  git push -u origin main
else
  gh repo create "$REPO_NAME" --public --source=. --remote=origin --push
fi

echo "Done. CI runs the CPU tests on every push. Notebooks clone from this repo."
