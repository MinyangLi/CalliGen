#!/usr/bin/env python3
"""Stop only a verified EXP04 process tree and preserve completed best weights."""
import json
import os
from pathlib import Path
import signal
import time
from common import HERE, REPO, load_config, now, process_identity, save_json


def descendants(pid):
    pending, result = [pid], []
    while pending:
        child = pending.pop()
        record = process_identity(child)
        if record is None:
            continue
        result.append(record)
        try:
            pending.extend(map(int, (Path('/proc') / str(child) / 'task' / str(child) / 'children').read_text().split()))
        except FileNotFoundError:
            pass
    return result


def main():
    c = load_config()
    recorded = json.loads((HERE / 'process.json').read_text())
    actual = process_identity(recorded['pid'])
    if actual is None:
        print('EXP04 coordinator is no longer running')
        return
    if (any(actual[k] != recorded[k] for k in actual) or actual['uid'] != os.getuid()
            or actual['cwd'] != str(REPO) or str(HERE / 'launch.py') not in actual['command']):
        raise RuntimeError('Refusing to stop an unverified/reused PID')
    save_json(HERE / 'stop_requested.json', {'run_id': recorded['run_id'], 'requested_at': now()})
    # Children can include torchrun workers and DataLoader children with Python bootstrap commands.
    # Ancestry, exact PID start time, UID and cwd establish ownership, not a broad process-name match.
    owned = descendants(actual['pid'])
    if any(r['uid'] != os.getuid() or r['cwd'] != str(REPO) for r in owned):
        raise RuntimeError('Unexpected process in EXP04 tree')
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline and process_identity(actual['pid']) == actual:
        time.sleep(.5)
    if process_identity(actual['pid']) == actual:
        later = descendants(actual['pid'])
        if any(r['uid'] != os.getuid() or r['cwd'] != str(REPO) for r in later):
            raise RuntimeError('Unexpected process in EXP04 tree')
        owned = list({(r['pid'], r['start_ticks']): r for r in [*owned, *later]}.values())
    for sig, timeout in ((signal.SIGTERM, 8), (signal.SIGKILL, 2)):
        for row in reversed(owned):
            if process_identity(row['pid']) == row:
                os.kill(row['pid'], sig)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and any(process_identity(r['pid']) == r for r in owned):
            time.sleep(.25)
    remaining = [r for r in owned if process_identity(r['pid']) == r]
    save_json(HERE / 'stop_audit.json', {'run_id': recorded['run_id'], 'stopped_at': now(),
        'remaining_owned_processes': remaining, 'automatic_followup_cancelled': True})
    if remaining:
        raise RuntimeError('Owned processes remain; inspect stop audit')
    save_json(HERE / 'pipeline.json', {'run_id': recorded['run_id'], 'status': 'stopped',
                                      'reason': 'user_requested_stop'})
    print('EXP04 stopped; best checkpoints preserved')


if __name__ == '__main__':
    main()
