#!/usr/bin/env bash
set -euo pipefail

REPO_URL="git@github.com:cheng-cheng-x/3DReconstruction.git"
BRANCH="main"
COMMIT_MSG="${1:-Update 3DReconstruction code}"

cd "$(dirname "$0")"

if [ ! -d .git ]; then
  git init
fi

cat > .gitignore <<'GITIGNORE'
# Python cache/build artifacts
__pycache__/
*.py[cod]
*$py.class
.pytest_cache/
.mypy_cache/
.ruff_cache/
build/
dist/
*.egg-info/

# Notebooks and editor state
.ipynb_checkpoints/
.vscode/
.idea/

# Runtime outputs and experiment artifacts
*.log
wandb/
runs/
outputs/
checkpoints/

# OS files
.DS_Store
Thumbs.db
GITIGNORE

# Be tolerant of a partially-created origin from an earlier failed run.
if git remote | grep -qx origin; then
  git remote set-url origin "$REPO_URL"
else
  git remote add origin "$REPO_URL"
fi

git add .

if git diff --cached --quiet; then
  echo "No changes to commit."
else
  git commit -m "$COMMIT_MSG"
fi

# Rename/switch to main only after the first commit exists.
if git rev-parse --verify HEAD >/dev/null 2>&1; then
  git branch -M "$BRANCH"
else
  echo "No commit exists yet; nothing to push."
  exit 0
fi

git push -u origin "$BRANCH"