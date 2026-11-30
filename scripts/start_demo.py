"""Start or restart only this project's local demo process."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true", help="Use CPU while the two GPUs are training")
    parser.add_argument("--restart", action="store_true")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    root = Path(os.environ.get("CALLIGEN_ROOT", "/data/CalliGen_czy"))
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    state_path = logs / "server_process.json"
    if state_path.is_file():
        old = json.loads(state_path.read_text())
        proc = Path(f"/proc/{old['pid']}")
        try:
            command = (proc / "cmdline").read_bytes().replace(b"\0", b" ").decode()
            owned = proc.stat().st_uid == os.getuid() and (proc / "cwd").resolve() == repo
        except FileNotFoundError:
            command, owned = "", False
        if command and owned and "uvicorn web.server.app:app" in command:
            if not args.restart:
                print(json.dumps({"already_running": True, **old}))
                return
            os.kill(old["pid"], signal.SIGTERM)
            for _ in range(50):
                if not (proc / "cmdline").exists() or not (proc / "cmdline").read_bytes():
                    break
                time.sleep(.1)
            else:
                raise RuntimeError("Previous server is still stopping; no second server was started")
    port = int(os.environ.get("CALLIGEN_PORT", "8000"))
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", port)) == 0:
            raise RuntimeError(f"Port {port} is already occupied; no process was stopped")
    environment = os.environ.copy()
    environment["CALLIGEN_DEVICE"] = "cpu" if args.cpu else "cuda:0"
    with (logs / "server.log").open("a") as output:
        process = subprocess.Popen(["bash", "scripts/serve_local.sh"], cwd=repo, env=environment,
                                   stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    state = {"pid": process.pid, "started_at": datetime.now(timezone.utc).isoformat(),
             "device": environment["CALLIGEN_DEVICE"], "port": port}
    state_path.write_text(json.dumps(state, indent=2))
    print(json.dumps(state))


if __name__ == "__main__":
    main()
