"""Verify final training, best-only storage, full test evaluation and live demo agree."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess

import httpx
from PIL import Image
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/data/CalliGen_czy"))
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    root, logs = args.root, args.root / "logs"
    state = json.loads((logs / "training_process.json").read_text())
    proc = Path(f"/proc/{state['pid']}/cmdline")
    if proc.exists():
        command = proc.read_bytes().replace(b"\0", b" ").decode()
        assert not ("train_eval.py" in command or "scripts/train_local.sh" in command), "Training is still running"
    events = [json.loads(line) for line in (logs / "train.jsonl").read_text().splitlines() if line.strip()]
    assert events[0]["event"] == "start" and events[-1]["event"] == "finished"
    assert events[0]["world_size"] == 2 and events[0]["visible_devices"] == "4,5"
    assert events[0]["val_pairs"] == 425
    validation = [event for event in events if event["event"] == "validation"]
    assert validation
    best = min(validation, key=lambda event: event["val_l1"])
    initial = next(event for event in events if event["event"] == "initial_validation")
    checkpoint = root / "checkpoints/best.pt"
    assert sorted(path.name for path in checkpoint.parent.iterdir()) == ["best.pt"]
    assert checkpoint.stat().st_dev == Path("/data").stat().st_dev, "Checkpoint is not on the data disk"
    sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert payload["step"] == best["step"]
    assert payload["metric"] == {"name": "val_l1", "value": best["val_l1"]}
    assert not {"D", "opt_G", "opt_D", "optimizer"} & payload.keys()
    summary = json.loads((logs / "training_summary.json").read_text())
    assert summary["best_val_l1"] == best["val_l1"]
    assert best["val_l1"] < min(initial["val_l1"], best["white_l1"], best["skeleton_l1"])
    evaluation = json.loads((logs / "evaluation.json").read_text())
    assert evaluation["checkpoint_sha256"] == sha256
    assert evaluation["checkpoint_step"] == payload["step"]
    assert evaluation["split"] == "test" and evaluation["count"] == 426
    assert evaluation["split_counts"] == {"train": 7651, "val": 425, "test": 426}
    assert all(math.isfinite(value) for value in evaluation["metrics"].values())
    assert evaluation["metrics"]["l1"] < min(evaluation["metrics"]["white_l1"], evaluation["metrics"]["skeleton_l1"])
    for example in evaluation["examples"]:
        path = Path(example["path"])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == example["sha256"]
        assert Image.open(path).size == (512, 512)
    assert {row["name"] for row in evaluation["examples"]} == {"永", "水", "书法"}
    browser = json.loads((logs / "browser_check.json").read_text())
    assert browser["health"]["checkpoint_sha256"] == sha256
    assert browser["examples_generated"] == ["永", "水", "书法"]
    assert browser["drawing_generated"] and browser["download_verified"] and not browser["page_errors"]
    assert (root / "outputs/demo.png").is_file()
    with httpx.Client(base_url=args.url, timeout=30) as client:
        response = client.get("/api/health")
        response.raise_for_status()
        health = response.json()
        assert health["status"] == "ok" and health["checkpoint_sha256"] == sha256
        assert health["step"] == payload["step"]
        assert [style["id"] for style in client.get("/api/styles").json()["styles"]] == ["wenkai"]
        assert client.get("/calligen").status_code == 200
    assert (repo / "web/frontend/dist/index.html").is_file()
    checks = [subprocess.run(["git", "diff", "--check"], cwd=repo, capture_output=True, text=True),
              subprocess.run(["bash", "-n", "scripts/train_local.sh", "scripts/serve_local.sh"], cwd=repo, capture_output=True, text=True)]
    for check in checks:
        assert check.returncode == 0, check.stdout + check.stderr
    report = {"verified_at": datetime.now(timezone.utc).isoformat(), "passed": True,
              "checkpoint": str(checkpoint), "checkpoint_sha256": sha256,
              "checkpoint_step": payload["step"], "checkpoint_bytes": checkpoint.stat().st_size,
              "training_steps": summary["step"], "training_seconds": summary["seconds"],
              "training_gpus": events[0]["visible_devices"], "best_val_l1": best["val_l1"],
              "test_metrics": evaluation["metrics"], "demo_health": health,
              "browser_verified": True}
    (logs / "completion_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
