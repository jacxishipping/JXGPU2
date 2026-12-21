#!/usr/bin/env sh
# Lint the GitHub Actions workflow with actionlint.
set -eu

ROOT=$(git rev-parse --show-toplevel)
cd "$ROOT"

if ! command -v actionlint >/dev/null 2>&1; then
  echo "actionlint is not installed. Install it from https://github.com/rhysd/actionlint/releases" >&2
  exit 1
fi

actionlint .github/workflows/ci.yml
