#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash project/scripts/publish_github.sh <repo-name> [public|private]
# Example:
#   bash project/scripts/publish_github.sh loan-words-detector public

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <repo-name> [public|private]"
  exit 1
fi

REPO_NAME="$1"
VISIBILITY="${2:-public}"

if [[ "$VISIBILITY" != "public" && "$VISIBILITY" != "private" ]]; then
  echo "Visibility must be 'public' or 'private'"
  exit 1
fi

cd "$(dirname "$0")/.."

if ! gh auth status >/dev/null 2>&1; then
  echo "GitHub CLI is not authenticated. Run: gh auth login"
  exit 1
fi

OWNER="$(gh api user -q .login)"
FULL_REPO="${OWNER}/${REPO_NAME}"

DESC="Production-quality Tamil-Japanese loanword detection engine with phonetic+semantic scoring"

# Create the repo if missing; if it exists, continue.
if ! gh repo view "${FULL_REPO}" >/dev/null 2>&1; then
  gh repo create "${REPO_NAME}" --"${VISIBILITY}" --source=. --remote=origin --description "$DESC"
else
  if ! git remote get-url origin >/dev/null 2>&1; then
    gh repo set-default "${FULL_REPO}" >/dev/null 2>&1 || true
    git remote add origin "https://github.com/${FULL_REPO}.git"
  fi
fi

# Add keywords/topics
TOPICS=(
  nlp
  computational-linguistics
  loanword-detection
  tamil
  japanese
  phonetics
  semantic-similarity
  cross-lingual
  etymology
  language-technology
)
for t in "${TOPICS[@]}"; do
  gh repo edit "${FULL_REPO}" --add-topic "$t" || true
done

# Push current branch
CURRENT_BRANCH="$(git branch --show-current)"
git push -u origin "$CURRENT_BRANCH"

echo "Published to GitHub repo: ${FULL_REPO}"
