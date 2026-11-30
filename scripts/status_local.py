"""Inspect live processes and recent local training or demo evidence."""
import json
import os
from pathlib import Path
import subprocess

root = Path(os.environ.get("CALLIGEN_ROOT", "/data/CalliGen_czy"))
for name in ("training_process.json", "server_process.json"):
    path = root / "logs" / name
    if path.is_file():
        state = json.loads(path.read_text())
        pid = state.get("pid")
        proc = Path(f"/proc/{pid}")
        print(name, json.dumps(state, ensure_ascii=False))
        try:
            print("LIVE_PROCESS", (proc / "status").read_text().splitlines()[:3],
                  (proc / "cmdline").read_bytes().replace(b"\0", b" ").decode())
        except FileNotFoundError:
            print("PROCESS_MISSING", pid)
for name in ("training_console.log", "train.jsonl", "training_summary.json", "server.log", "evaluation.json"):
    path = root / "logs" / name
    if path.is_file():
        print("FILE", path, "bytes", path.stat().st_size)
        print("\n".join(path.read_text(errors="replace").splitlines()[-8:]))
print("CHECKPOINT_FILES", [(p.name, p.stat().st_size) for p in (root / "checkpoints").glob("*")])
try:
    result = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
                             "--format=csv,noheader"], capture_output=True, text=True, timeout=15)
    print("GPU", result.stdout, result.stderr)
except subprocess.TimeoutExpired:
    print("GPU_QUERY_TIMEOUT")
