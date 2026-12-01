#!/usr/bin/env python3
"""Verify completed EXP04 budgets, best-only weights and report three-arm results."""
import argparse
import json
import os
from pathlib import Path
import torch

from common import (ARMS, HERE, PHASES, STYLES, checkpoint_path, load_config, now,
                    protected_snapshot, save_json, sha256, source_hashes)
from experiment.EXP04.data import validate_sources
from experiment.EXP04.training import selection_key


def read(path):
    return json.loads(Path(path).read_text())


def audit_arm(c, arm, teacher_l1, manifests):
    log = Path(c['log_dir']) / arm
    summary = read(log / 'train_summary.json')
    budget = c['training']['warmup_steps' if arm == 'warmup' else 'arm_steps']
    if summary['reason'] != 'fixed_budget' or summary['steps'] != budget:
        raise AssertionError(f'{arm}: full fixed budget was not completed')
    records = [json.loads(line) for line in (log / 'train.jsonl').read_text().splitlines() if line.strip()]
    validations = [r for r in records if r['event'] == 'validation' and r['run_id'] == summary['run_id']]
    expected = [0, *range(c['training']['validation_interval'], budget + 1, c['training']['validation_interval'])]
    if expected[-1] != budget:
        expected.append(budget)
    if [r['step'] for r in validations] != expected or summary['validation_steps'] != expected:
        raise AssertionError(f'{arm}: validation coverage differs')
    for record in validations:
        if any(record['metrics'][s]['count'] != 425 for s in STYLES):
            raise AssertionError(f'{arm}: incomplete per-font validation')
        key = selection_key({s: record['metrics'][s]['metrics']['l1'] for s in STYLES}, teacher_l1)
        if list(key) != record['selection_key']:
            raise AssertionError(f'{arm}: inconsistent selection score')
    best = min(validations, key=lambda r: tuple(r['selection_key']))
    path = checkpoint_path(c, arm)
    if sorted(p.name for p in path.parent.iterdir()) != ['best.pt']:
        raise AssertionError(f'{arm}: extra checkpoint files')
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if (payload['model_type'] != 'cfm_pixel_unet_multistyle' or not payload['ema']
            or payload['step'] != best['step'] or payload['run_id'] != summary['run_id']
            or payload['model_config'] != c['model'] or payload['sampling'] != c['sampling']
            or payload['style_to_index'] != dict(zip(STYLES, range(3)))
            or payload['metric']['value'] != best['selection_key'][0]
            or payload['metric']['mean_ratio'] != best['selection_key'][1]
            or payload['initial_parameter_sha256'] != summary['initial_parameter_sha256']
            or {'optimizer', 'raw_model', 'teachers', 'ema_model'} & payload.keys()):
        raise AssertionError(f'{arm}: checkpoint contents differ from selected model')
    if payload['manifest_sha256'] != manifests:
        raise AssertionError(f'{arm}: training dataset changed')
    if payload['teacher_sha256'] != {s: c['styles'][s]['checkpoint_sha256'] for s in STYLES}:
        raise AssertionError(f'{arm}: teacher provenance differs')
    if payload['teacher_baseline_sha256'] != sha256(Path(c['log_dir']) / 'teacher_baseline.json'):
        raise AssertionError(f'{arm}: baseline changed')
    if not all(torch.isfinite(value).all().item() for value in payload['model'].values()):
        raise AssertionError(f'{arm}: non-finite model parameters')
    if not summary['teachers_unchanged_all_ranks']:
        raise AssertionError(f'{arm}: frozen teachers changed')
    digest = sha256(path)
    result = {'checkpoint': str(path), 'checkpoint_sha256': digest, 'best_step': payload['step'],
              'steps': budget, 'best_selection_key': best['selection_key'],
              'initial_parameter_sha256': summary['initial_parameter_sha256'],
              'train_seconds': summary['train_seconds'], 'validation_seconds': summary['validation_seconds'],
              'training_gpu_hours': summary['training_gpu_hours'],
              'image_model_evaluations': summary['image_model_evaluations']}
    if arm != 'warmup':
        evaluation = read(log / 'evaluation.json')
        if evaluation['checkpoint_sha256'] != digest or evaluation['step'] != payload['step']:
            raise AssertionError(f'{arm}: evaluation used a different checkpoint')
        for style in STYLES:
            metrics = evaluation['styles'][style]
            if metrics['val']['count'] != 425 or metrics['test']['count'] != 426:
                raise AssertionError(f'{arm}: incomplete final held-out evaluation')
            if abs(metrics['val']['metrics']['l1'] - best['metrics'][style]['metrics']['l1']) > 1e-4:
                raise AssertionError(f'{arm}/{style}: selected and re-evaluated validation disagree')
        result.update(retention_pass=evaluation['retention_pass'],
                      absolute_quality_pass=evaluation['absolute_quality_pass'],
                      styles=evaluation['styles'],
                      latency_seconds=evaluation['latency_seconds'],
                      checkpoint_bytes=evaluation['checkpoint_bytes'],
                      parameter_count=evaluation['parameter_count'])
    return result


def plots(c):
    os.environ.setdefault('MPLCONFIGDIR', str(Path(c['data_root']) / 'cache/matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    for arm in ARMS:
        rows = [json.loads(line) for line in (Path(c['log_dir']) / arm / 'train.jsonl').read_text().splitlines() if line.strip()]
        run_id = read(Path(c['log_dir']) / arm / 'train_summary.json')['run_id']
        rows = [r for r in rows if r['run_id'] == run_id]
        validation = [r for r in rows if r['event'] == 'validation']
        training = [r for r in rows if r['event'] == 'step']
        for i, style in enumerate(STYLES):
            axes[0, i].plot([r['step'] for r in validation], [r['metrics'][style]['metrics']['l1'] for r in validation], marker='o', label=arm)
            axes[1, i].plot([r['step'] for r in training], [r['losses'][style]['fm'] for r in training], label=f'{arm} FM')
            if arm != 'joint':
                axes[1, i].plot([r['step'] for r in training], [r['losses'][style]['kd'] for r in training], linestyle='--', label=f'{arm} KD')
    for i, style in enumerate(STYLES):
        axes[0, i].set_title(f'{style}: validation L1')
        axes[1, i].set_title(f'{style}: training losses')
    for ax in axes.flat:
        ax.set_xlabel('Optimizer update')
        ax.grid(alpha=.25)
        ax.legend()
    for suffix in ('png', 'svg'):
        fig.savefig(Path(c['log_dir']) / f'comparison_curves.{suffix}', dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config')
    args = parser.parse_args()
    c = load_config(args.config)
    torch.set_num_threads(4)
    log = Path(c['log_dir'])
    if source_hashes() != read(log / 'sources.json'):
        raise AssertionError('Experiment source code changed during the run')
    if protected_snapshot(c) != read(log / 'protected_checkpoints.json'):
        raise AssertionError('An earlier experiment checkpoint changed')
    sources = validate_sources(c, full=True)
    manifests = {s: sources['styles'][s]['manifest_sha256'] for s in STYLES}
    baseline = read(log / 'teacher_baseline.json')
    if manifests != baseline['identity']['manifests']:
        raise AssertionError('Data differs from the teacher validation baseline')
    teacher_l1 = {s: baseline['teachers'][s]['val']['metrics']['l1'] for s in STYLES}
    arms = {arm: audit_arm(c, arm, teacher_l1, manifests) for arm in PHASES}
    if len({arms[arm]['initial_parameter_sha256'] for arm in ARMS}) != 1:
        raise AssertionError('Experimental arms did not share identical initialization')
    comparison = {}
    for style in STYLES:
        comparison[style] = {metric: arms['mopd']['styles'][style]['test']['metrics'][metric]
            - arms['offline']['styles'][style]['test']['metrics'][metric]
            for metric in ('l1', 'ssim', 'ink_iou', 'geometry_f1')}
    report = {'completed_at': now(), 'automatic_integrity_pass': True,
        'protected_checkpoints_unchanged': True, 'source_images_rechecked': sources,
        'arms': arms, 'mopd_minus_offline_test': comparison,
        'mopd_better_worst_validation_ratio_than_offline':
            arms['mopd']['best_selection_key'][0] < arms['offline']['best_selection_key'][0],
        'visual_review_pending': True, 'production_promotion': False,
        'interpretation': 'Single seed42. Compare offline vs MOPD to isolate visited-state distribution; equal updates are not equal GPU-hours.'}
    save_json(log / 'completion_audit.json', report)
    plots(c)
    print(json.dumps({'automatic_integrity_pass': True,
        'mopd_retention_pass': arms['mopd']['retention_pass'],
        'mopd_absolute_quality_pass': arms['mopd']['absolute_quality_pass'],
        'visual_review_pending': True}, ensure_ascii=False))


if __name__ == '__main__':
    main()
