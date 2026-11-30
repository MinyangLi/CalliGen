#!/usr/bin/env bash
set -euo pipefail
exp_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "$exp_dir/../../.venv/bin/python" "$exp_dir/launch.py" --background "$@"
