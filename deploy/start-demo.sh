#!/bin/sh
set -eu

: "${GOOGLE_API_KEY:?Set GOOGLE_API_KEY in the hosting service}"
# Optional override for operators who need authenticated index updates.
: "${DOCQA_API_KEY:=$(python -c 'import secrets; print(secrets.token_urlsafe(32))')}"
export DOCQA_API_KEY

if [ ! -s "${STORAGE_DIR}/CURRENT" ]; then
  docqa rebuild
fi

exec docqa serve --host 0.0.0.0 --port "${PORT:-8080}"
