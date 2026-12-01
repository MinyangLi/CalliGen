"""EXP04 configuration, immutable inputs and atomic experiment artifacts."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
STYLES = ('wenkai', 'xingshu', 'caoshu')
ARMS = ('joint', 'offline', 'mopd')
PHASES = ('warmup', *ARMS)
OUTPUT_ROOT = Path('/data/CalliGen_czy/experiments/exp04_mopd_s42_v1')


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False, encoding='utf-8') as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


write_json = save_json


def load_config(path=None):
    path = Path(path or HERE / 'config.json').resolve()
    incoming = json.loads(path.read_text())
    if 'base_config' in incoming:
        base = json.loads((path.parent / incoming['base_config']).read_text())
        c = {**base, **incoming}
        c['model'] = {**base['model'], **incoming['model']}
        # EXP01's warmup/max_steps fields describe a different schedule.
        c['training'] = incoming['training']
        c.pop('base_config')
    else:
        c = incoming
    c.setdefault('log_dir', str(HERE))
    if Path(c['data_root']).resolve() != OUTPUT_ROOT or Path(c['log_dir']).resolve() != HERE:
        raise ValueError('EXP04 outputs must remain in its separate configured directories')
    if c['gpus'] != [0, 1, 2, 3] or c['seed'] != 42:
        raise ValueError('EXP04 is configured for physical GPUs 0,1,2,3 and seed42')
    if tuple(c['styles']) != STYLES or any(c['styles'][s]['id'] != s for s in STYLES):
        raise ValueError('Style order must be wenkai=0,xingshu=1,caoshu=2')
    for s in STYLES:
        for key in ('dataset_root', 'checkpoint'):
            source = Path(c['styles'][s][key]).resolve()
            if source.is_relative_to(OUTPUT_ROOT) or OUTPUT_ROOT.is_relative_to(source):
                raise ValueError('Source and output paths overlap')
    t = c['training']
    if (t['global_batch'] != 24 or t['per_style_batch'] != 8
            or t['batch_per_gpu'] not in (1, 2)
            or len(c['gpus']) * t['batch_per_gpu'] * t['gradient_accumulation'] != 8):
        raise ValueError('Each full update requires eight samples per style across the configured GPUs')
    if t['precision'] != 'bf16' or t['distill_states'] != 4:
        raise ValueError('Expected BF16 and four stratified distillation states')
    if any(t[k] < 1 for k in ('warmup_steps', 'arm_steps', 'validation_interval', 'log_interval', 'lr_warmup_steps', 'kd_ramp_steps')):
        raise ValueError('Training intervals must be positive')
    if (c['sampling']['method'] != 'euler' or c['sampling']['steps'] != 32
            or c['sampling']['time_scale'] != 1000.0):
        raise ValueError('EXP04 uses the existing Euler32 time convention')
    if (c['model']['num_class_embeds'] != 3 or c['model']['in_channels'] != 2
            or c['model']['out_channels'] != 1 or c['model']['sample_size'] != 512):
        raise ValueError('Invalid conditional student architecture')
    return c


def checkpoint_path(c, arm):
    if arm not in PHASES:
        raise ValueError(f'Unknown experiment phase: {arm}')
    return Path(c['data_root']) / arm / 'checkpoints/best.pt'


def protected_snapshot(c):
    roots = Path('/data/CalliGen_czy/experiments')
    paths = [Path(c['styles'][s]['checkpoint']) for s in STYLES]
    paths += [roots / 'wenkai_cfm_pixel_unet_s42_v1/checkpoints/best.pt',
              roots / 'wenkai_cfm_consistency_s42_v1/control/checkpoints/best.pt']
    return {str(p): sha256(p) for p in paths}


def verify_teachers(c):
    for s in STYLES:
        if sha256(c['styles'][s]['checkpoint']) != c['styles'][s]['checkpoint_sha256']:
            raise ValueError(f'{s} teacher checkpoint changed')
    if sha256(c['character_file']) != c['character_sha256']:
        raise ValueError('Common character set changed')


def source_hashes():
    paths = [*HERE.glob('*.py'), *HERE.glob('*.sh'), HERE / 'config.json',
             REPO / 'calligen/multistyle.py', REPO / 'calligen/inference.py',
             REPO / 'web/server/app.py', REPO / 'experiment/EXP01/fm.py',
             REPO / 'experiment/EXP02/common.py']
    frontend = REPO / 'web/frontend'
    paths.extend(p for p in (frontend / 'src').rglob('*') if p.suffix in ('.tsx', '.ts', '.css'))
    paths.extend((frontend / 'package.json', frontend / 'package-lock.json'))
    return {str(p.relative_to(REPO)): sha256(p) for p in sorted(paths) if p.exists()}


def process_identity(pid):
    root = Path('/proc') / str(pid)
    try:
        fields = (root / 'stat').read_text().rsplit(') ', 1)[1].split()
        if fields[0] in ('Z', 'X'):
            return None
        return {'pid': pid, 'start_ticks': fields[19], 'uid': root.stat().st_uid,
                'cwd': str((root / 'cwd').resolve()),
                'command': (root / 'cmdline').read_bytes().replace(b'\0', b' ').decode()}
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return None


def stop_requested(c, run_id):
    path = Path(c['log_dir']) / 'stop_requested.json'
    return path.exists() and json.loads(path.read_text()).get('run_id') == run_id
