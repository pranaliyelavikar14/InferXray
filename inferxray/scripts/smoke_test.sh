#!/usr/bin/env bash
cd "$(dirname "$0")/.."
exec python -m scripts.smoke_test
