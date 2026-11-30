#!/usr/bin/env bash
set -euo pipefail
exp_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd -- "$exp_dir/../.." && pwd)"
cd "$repo_dir"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=2
export CALLIGEN_DEVICE=cuda:0
export CALLIGEN_ROOT=/data/CalliGen_czy
export CALLIGEN_CHECKPOINT="$("$repo_dir/.venv/bin/python" -c 'import json,sys; from pathlib import Path; print(Path(json.load(open(sys.argv[1]))["data_root"])/"checkpoints/best.pt")' "$exp_dir/config.json")"
export TORCH_HOME="$(dirname -- "$(dirname -- "$CALLIGEN_CHECKPOINT")")/cache/torch"
exec "$repo_dir/.venv/bin/python" -m uvicorn web.server.app:app --host 127.0.0.1 --port "${EXP01_PORT:-8001}" --workers 1
