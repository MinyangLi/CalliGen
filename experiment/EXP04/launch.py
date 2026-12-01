#!/usr/bin/env python3
"""Run the approved EXP04 audit, preflight, shared warmup and three arms."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from common import (ARMS, HERE, PHASES, REPO, checkpoint_path, load_config, now,
                    process_identity, protected_snapshot, save_json, sha256,
                    source_hashes, stop_requested, verify_teachers)

PYTHON = REPO / '.venv/bin/python'


def environment(c, run_id):
    env = os.environ.copy()
    root = Path(c['data_root'])
    env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=','.join(map(str, c['gpus'])),
               EXP04_RUN_ID=run_id, PYTHONUNBUFFERED='1', OMP_NUM_THREADS='4',
               OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='4',
               HF_HOME=str(root / 'cache/huggingface'), TORCH_HOME=str(root / 'cache/torch'),
               XDG_CACHE_HOME=str(root / 'cache'), MPLCONFIGDIR=str(root / 'cache/matplotlib'))
    return env


def gpu_check(c):
    rows = []
    for index in c['gpus']:
        raw = subprocess.check_output(['nvidia-smi', '-i', str(index),
            '--query-gpu=uuid,memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
        uuid, memory, utilization = [s.strip() for s in raw.split(',')]
        if int(memory) > 1024 or int(utilization) > 5:
            raise RuntimeError(f'GPU {index} is occupied; no process was stopped and no GPU was substituted')
        rows.append({'physical_gpu': index, 'uuid': uuid})
    return rows


def check_preflight_failures(c, arm, run_id, since):
    failures = []
    for p in (Path(c['log_dir']) / 'failures').glob('*.json'):
        if p.stat().st_mtime >= since:
            record = json.loads(p.read_text())
            if (record.get('run_id') == run_id and record.get('arm') == arm
                    and record.get('phase') == 'preflight'):
                failures.append(record)
    return any(r.get('kind') == 'cuda_oom' for r in failures)


def pipeline(c, run_id):
    root, log = Path(c['data_root']), Path(c['log_dir'])
    env = environment(c, run_id)
    phase = 'precheck'
    process = process_identity(os.getpid())
    save_json(log / 'process.json', {**process, 'run_id': run_id, 'started_at': now(), 'gpus': c['gpus']})

    def state(status='running', **extra):
        save_json(log / 'pipeline.json', {'run_id': run_id, 'status': status,
                                         'phase': phase, 'updated_at': now(), **extra})

    def stopped():
        if stop_requested(c, run_id):
            state('stopped', reason='user_requested_stop')
            return True
        return False

    def run(command):
        command = [str(x) for x in command]
        print('RUN', ' '.join(command), flush=True)
        with subprocess.Popen(command, cwd=REPO, env=env, stdin=subprocess.DEVNULL) as child:
            save_json(log / 'child_process.json', {'pid': child.pid, 'run_id': run_id,
                'phase': phase, 'command': command, 'started_at': now()})
            return child.wait()

    try:
        state()
        verify_teachers(c)
        for arm in PHASES:
            if checkpoint_path(c, arm).exists():
                raise FileExistsError(f'Existing {arm} best.pt protected; exact resume is unavailable')
        mapping = gpu_check(c)
        before = protected_snapshot(c)
        sources = source_hashes()
        root.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(root).free < 10 * 1024**3:
            raise RuntimeError('EXP04 needs at least 10 GiB free on the data disk')
        save_json(log / 'gpu_mapping.json', mapping)
        save_json(log / 'protected_checkpoints.json', before)
        save_json(log / 'sources.json', sources)
        resolved = log / 'resolved_config.json'
        save_json(resolved, c)
        code = "import torch,subprocess,os; g=list(map(int,os.environ['CUDA_VISIBLE_DEVICES'].split(','))); assert torch.cuda.device_count()==len(g) and torch.cuda.is_bf16_supported();\nfor i,p in enumerate(g):\n expected=subprocess.check_output(['nvidia-smi','-i',str(p),'--query-gpu=uuid','--format=csv,noheader'],text=True).strip(); actual=str(torch.cuda.get_device_properties(i).uuid); assert actual.removeprefix('GPU-').lower()==expected.removeprefix('GPU-').lower()\nprint('GPU mapping and BF16 verified')"
        if run([PYTHON, '-c', code]):
            raise RuntimeError('CUDA mapping verification failed')
        phase = 'teacher_audit'
        state()
        if run([PYTHON, HERE / 'audit.py', '--config', resolved, '--device', 'cuda:0', '--batch-size', '2']):
            raise RuntimeError('Teacher/data audit failed')
        if stopped():
            return
        phase = 'awaiting_teacher_review'
        state()
        from audit import require_teacher_review
        # A visual-review marker is bound to these actual teacher outputs, not a timer.
        while not (log / 'teacher_review.json').exists():
            if stopped():
                return
            time.sleep(2)
        require_teacher_review(c)
        phase = 'preflight'
        state()
        for batch in (2, 1):
            c['training']['batch_per_gpu'] = batch
            c['training']['gradient_accumulation'] = c['training']['per_style_batch'] // (len(c['gpus']) * batch)
            save_json(resolved, c)
            retry = False
            for arm in ('joint', 'offline', 'mopd'):
                since = time.time()
                rc = run([PYTHON, '-m', 'torch.distributed.run', '--standalone', f"--nproc-per-node={len(c['gpus'])}",
                    '--monitor-interval=1', HERE / 'train.py', '--config', resolved,
                    '--arm', arm, '--preflight'])
                if stopped():
                    return
                if rc:
                    if batch == 2 and check_preflight_failures(c, arm, run_id, since):
                        retry = True
                        break
                    raise RuntimeError(f'{arm} preflight failed; inspect failure report')
            if not retry:
                break
        estimates = {}
        for arm in ARMS:
            path = log / arm / 'preflight_summary.json'
            if path.exists():
                r = json.loads(path.read_text())
                seconds = r['train_seconds'] / r['steps']
                estimates[arm] = {'seconds_per_update': seconds,
                    'estimated_training_seconds': seconds * c['training']['arm_steps']}
        if 'joint' in estimates:
            seconds = estimates['joint']['seconds_per_update']
            estimates['warmup'] = {'seconds_per_update': seconds,
                'estimated_training_seconds': seconds * c['training']['warmup_steps'],
                'estimate_source': 'joint preflight, identical FM update shape'}
        save_json(log / 'cost_estimate.json', {'run_id': run_id, 'arms': estimates,
            'estimated_total_training_seconds': sum(e['estimated_training_seconds'] for e in estimates.values()),
            'note': 'Training only; full validation/evaluation adds time. Equal updates do not mean equal compute.'})
        for arm in PHASES:
            if stopped():
                return
            if source_hashes() != sources or protected_snapshot(c) != before:
                raise RuntimeError('Code or protected input changed during the pipeline')
            phase = arm
            state()
            if run([PYTHON, '-m', 'torch.distributed.run', '--standalone', f"--nproc-per-node={len(c['gpus'])}",
                '--monitor-interval=1', HERE / 'train.py', '--config', resolved, '--arm', arm]):
                if stopped():
                    return
                raise RuntimeError(f'{arm} training failed; existing best weights preserved')
        for arm in ARMS:
            if stopped():
                return
            phase = f'evaluate_{arm}'
            state()
            if run([PYTHON, HERE / 'evaluate.py', '--config', resolved, '--arm', arm,
                    '--device', 'cuda:0', '--batch-size', '2']):
                raise RuntimeError(f'{arm} final evaluation failed')
        phase = 'completion_audit'
        state()
        if run([PYTHON, HERE / 'finalize.py', '--config', resolved]):
            raise RuntimeError('Final integrity/comparison audit failed')
        phase = 'browser_audit'
        state()
        if run([PYTHON, HERE / 'audit_demo.py', '--config', resolved, '--arm', 'mopd']):
            raise RuntimeError('Browser/API audit failed')
        if protected_snapshot(c) != before or source_hashes() != sources:
            raise RuntimeError('Protected teachers or source code changed')
        state('complete', visual_review_pending=True,
              note='Training, held-out evaluation and browser checks complete; inspect final images before promotion.')
    except BaseException as error:
        state('stopped' if stop_requested(c, run_id) else 'failed',
              error=str(error), exception=type(error).__name__)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=HERE / 'config.json')
    parser.add_argument('--background', action='store_true')
    parser.add_argument('--run-id')
    parser.add_argument('--lock-fd', type=int)
    args = parser.parse_args()
    c = load_config(args.config)
    run_id = args.run_id or time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()) + f'_{os.getpid()}'
    lock = None
    if args.lock_fd is None:
        lock = (HERE / 'run.lock').open('a')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('EXP04 is already running')
        fd = lock.fileno()
    else:
        fd = args.lock_fd
    try:
        if args.background:
            # Check these before detaching, so launch failures are visible immediately.
            verify_teachers(c)
            gpu_check(c)
            if any(checkpoint_path(c, arm).exists() for arm in PHASES):
                raise FileExistsError('Existing EXP04 weights are protected')
            command = [str(PYTHON), str(HERE / 'launch.py'), '--config', str(args.config.resolve()),
                       '--run-id', run_id, '--lock-fd', str(fd)]
            with (HERE / 'console.log').open('a') as stream:
                p = subprocess.Popen(command, cwd=REPO, env=environment(c, run_id),
                    stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                    start_new_session=True, pass_fds=(fd,))
            record = {**process_identity(p.pid), 'run_id': run_id, 'started_at': now(), 'gpus': c['gpus']}
            save_json(HERE / 'process.json', record)
            print(json.dumps(record, ensure_ascii=False, indent=2))
        else:
            pipeline(c, run_id)
    finally:
        if lock:
            lock.close()
        else:
            os.close(fd)


if __name__ == '__main__':
    main()
