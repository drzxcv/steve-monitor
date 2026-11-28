#!/usr/bin/env bash
# Run a command in the project venv, from the repo root, inside WSL. From the repo root in Windows
# (PowerShell or Git Bash; WSL starts in the same folder under /mnt/c):
#   wsl.exe -d Ubuntu-22.04 --exec bash scripts/wsl_run.sh python -m pytest -q
# --exec passes arguments straight through; `wsl.exe -- bash -lc '...'` hands the string to a
# second shell first, which expands every $variable before your script sees it.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source "$HOME/.venvs/steve-monitor/bin/activate"
exec "$@"
