#!/usr/bin/env bash
# Deprecated shim. The real launcher is `run_bench.sh`.
#
# This file used to be the entry point when the folder was written for a
# Windows + WSL2 + RTX 4060 machine. It is kept only so an old command still
# does the right thing instead of silently failing; everything it did lives in
# `run_bench.sh`, which also handles NixOS, a missing driver on PATH, the
# Blackwell torch wheels and the laptop power cap.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
printf '\033[33mnote: run_wsl_4060.sh is superseded by run_bench.sh (same modes).\033[0m\n' >&2
exec "$HERE/run_bench.sh" "$@"
