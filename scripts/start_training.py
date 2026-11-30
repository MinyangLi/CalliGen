"""Start the approved two-GPU profile independently of the terminal session."""
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone


def main():
    repo = Path(__file__).resolve().parents[1]
    root = Path(os.environ.get("CALLIGEN_ROOT", "/data/CalliGen_czy"))
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    state_path = logs / "training_process.json"
    if state_path.is_file():
        previous = json.loads(state_path.read_text())
        proc = Path(f"/proc/{previous['pid']}")
        try:
            command_line = (proc / "cmdline").read_bytes().replace(b"\0", b" ").decode()
            owned = proc.stat().st_uid == os.getuid() and (proc / "cwd").resolve() == repo
        except FileNotFoundError:
            command_line, owned = "", False
        if owned and ("train_eval.py" in command_line or "scripts/train_local.sh" in command_line):
            print(json.dumps({"already_running": True, **previous}))
            return
    command = ["bash", "scripts/train_local.sh", *sys.argv[1:]]
    with (logs / "training_console.log").open("a") as output:
        process = subprocess.Popen(command, cwd=repo, stdin=subprocess.DEVNULL,
                                   stdout=output, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    state = {"pid": process.pid, "command": command,
             "started_at": datetime.now(timezone.utc).isoformat(),
             "gpus": os.environ.get("CALLIGEN_GPUS", "4,5")}
    state_path.write_text(json.dumps(state, indent=2))
    print(json.dumps(state))


if __name__ == "__main__":
    main()
