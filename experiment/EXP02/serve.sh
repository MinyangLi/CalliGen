#!/usr/bin/env bash
set -euo pipefail
exp_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd -- "$exp_dir/../.." && pwd)"
cd "$repo_dir"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 CALLIGEN_DEVICE=cuda:0
export CALLIGEN_ROOT=/data/CalliGen_czy
export CALLIGEN_CHECKPOINT="$("$repo_dir/.venv/bin/python" "$exp_dir/infer.py" --print-checkpoint --arm "${EXP02_ARM:-consistency}" --config "${EXP02_CONFIG:-$exp_dir/resolved_config.json}")"
exec "$repo_dir/.venv/bin/python" -m uvicorn web.server.app:app --host 127.0.0.1 --port "${EXP02_PORT:-8001}" --workers 1
