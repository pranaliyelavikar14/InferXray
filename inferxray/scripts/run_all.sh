#!/usr/bin/env bash
# Thin wrapper: the logic lives in scripts/run_all.py so it works the same on Windows, Linux and macOS.
cd "$(dirname "$0")/.."
exec python -m scripts.run_all "$@"
