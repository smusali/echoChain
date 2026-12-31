#!/usr/bin/env bash
set -euo pipefail

: "${GH_TOKEN:?GH_TOKEN is required}"
: "${EVENT_NAME:?EVENT_NAME is required}"

git config user.name "github-actions[bot]"
git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
git config --global url."https://x-access-token:${GH_TOKEN}@github.com/".insteadOf "https://github.com/"
git fetch origin gh-pages || true

if [ -n "${VERSION:-}" ]; then
  mike deploy --push --update-aliases "${VERSION#v}" latest
  mike set-default --push latest
  exit 0
fi

mike deploy --push dev
if ! mike list latest; then
  mike alias --push dev latest
  mike set-default --push latest
fi
