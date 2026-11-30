#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
run_root="${CALLIGEN_ROOT:-/data/CalliGen_czy}"
mkdir -p "$run_root/logs"
exec 9>"$run_root/logs/training.lock"
if ! flock -n 9; then
  echo 'A CalliGen training process already holds the training lock' >&2
  exit 1
fi
export CUDA_VISIBLE_DEVICES="${CALLIGEN_GPUS:-4,5}"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export TORCH_HOME="${CALLIGEN_ROOT:-/data/CalliGen_czy}/cache/torch"
export PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
if [[ ! "$CUDA_VISIBLE_DEVICES" =~ ^[0-9]+,[0-9]+$ ]]; then
  echo 'CALLIGEN_GPUS must contain exactly two distinct GPU indices, e.g. 4,5' >&2
  exit 1
fi
.venv/bin/python - <<'PY'
import os, subprocess
indices = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
if len(set(indices)) != 2:
    raise SystemExit('Choose two distinct GPUs')
for index in indices:
    result = subprocess.check_output(['nvidia-smi','-i',index,
        '--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'], text=True)
    used, utilization = [int(v.strip()) for v in result.strip().split(',')]
    print(f'GPU {index}: {used} MiB in use, utilization {utilization}%')
    if used > 1024 or utilization > 5:
        raise SystemExit(f'GPU {index} is busy; training was not started')
import torch
assert torch.cuda.is_available() and torch.cuda.device_count() == 2
print('PyTorch', torch.__version__, 'CUDA', torch.version.cuda, 'GPUs', torch.cuda.device_count())
PY
exec .venv/bin/torchrun --standalone --nproc_per_node=2 train_eval.py \
  --data_dir "${CALLIGEN_ROOT:-/data/CalliGen_czy}/data" \
  --out_dir "${CALLIGEN_ROOT:-/data/CalliGen_czy}" \
  --img_size 512 --batch 8 --num_workers 4 --precision bf16 --no-lpips "$@"
