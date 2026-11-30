#!/usr/bin/env bash
set -euo pipefail
exp_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd -- "$exp_dir/../.." && pwd)"
exec "$repo_dir/.venv/bin/python" "$exp_dir/launch.py" "$@"
