"""Bindings for the prospective normalization density supplement."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
FROZEN = C / 'priority-code-v1'
sys.path.insert(0, '/home/enjalot/code/latent-basemap')
sys.path.insert(0, str(FROZEN))
from common import ROOT, sha256, write_json, disk_guard
from campaign_density import PANEL, load_panel, check_time

STUDY = C / 'normalization-density-v1'
NORMAL = C / 'normalization-v1'
ARMS = ['plain_bce', 'fixed_logit', 'learned_logit']


def read(path):
    return json.loads(path.read_text())


def checked(path, expected):
    if sha256(path) != expected:
        raise ValueError('Changed input: '+str(path))


def now():
    return datetime.now(timezone.utc).isoformat()


def qualify_code():
    plan, execution = read(STUDY / 'contract.json'), read(STUDY / 'execution.json')
    checked(STUDY / 'contract.json', execution['contract_sha256'])
    manifest = Path(__file__).with_name('manifest.json')
    checked(manifest, execution['manifest_sha256'])
    for name, digest in read(manifest).items():
        checked(Path(__file__).with_name(name), digest)
    for name, digest in plan['input_sha256'].items():
        checked(Path(name), digest)
    for name, digest in read(FROZEN / 'manifest.json').items():
        checked(FROZEN / name, digest)
    return plan


def guard(started=None, cap=None):
    check_time()
    disk_guard(ROOT, 2**30)
    if started is not None and time.monotonic()-started >= cap:
        raise TimeoutError('Density supplement stage cap')


def fit_path(arm, dimension):
    return NORMAL / f'fits/{arm}-{dimension}d/u0300000'


def qualify_models():
    """Bind all final outputs before a supplemental projection or comparison."""
    if read(NORMAL / 'comparison.json')['status'] != 'complete':
        raise ValueError('Original comparison is incomplete')
    expected = sha256(NORMAL / 'contract.json')
    original = read(NORMAL / 'contract.json')
    bindings = {str(NORMAL / 'comparison.json'): sha256(NORMAL / 'comparison.json')}
    for dimension in [2, 3]:
        parent = C / f'dose/constant-{dimension}d/u0300000'
        control = NORMAL / f'controls/constant-{dimension}d-300k'
        parent_receipt = read(parent / 'complete.json')
        checked(parent / 'evaluation.f32.npy', parent_receipt['files']['evaluation.f32.npy'])
        control_score, control_cont = read(control / 'score.json'), read(control / 'continuity.json')
        if (control_cont['binding']['parent_receipt_sha256'] != sha256(parent / 'complete.json')
            or control_cont['binding']['parent_score_sha256'] != sha256(parent / 'score.json')
            or control_score != read(parent / 'score.json')):
            raise ValueError('Original control changed')
        checked(control / 'recall.f64.npy', control_score['recall_sha256'])
        checked(control / 'continuity.f64.npy', control_cont['values_sha256'])
        for name in ['complete.json', 'score.json', 'continuity.json', 'recall.f64.npy', 'continuity.f64.npy']:
            bindings[str(control / name)] = sha256(control / name)
        bindings[str(parent / 'evaluation.f32.npy')] = sha256(parent / 'evaluation.f32.npy')
        for arm in ARMS:
            path = fit_path(arm, dimension)
            receipt = read(path / 'complete.json')
            if (receipt['status'] != 'complete' or receipt['completed_total'] != 300000
                or receipt['dimension'] != dimension or receipt['arm'] != arm
                or receipt['campaign_contract_sha256'] != expected
                or receipt['parent_checkpoint_sha256'] != original['parents'][str(dimension)]['checkpoint_sha256']
                or receipt['final_test_queries_used']):
                raise ValueError('Unqualified final normalization head')
            checked(FROZEN / 'campaign_normalization.py', receipt['worker_sha256'])
            checked(FROZEN / 'normalization_objective.py', receipt['objective_sha256'])
            for name, digest in receipt['files'].items():
                checked(path / name, digest)
                bindings[str(path / name)] = digest
            scoring = read(path / 'scoring-complete.json')
            for name, key in [('score.json', 'score_sha256'), ('continuity.json', 'continuity_sha256')]:
                checked(path / name, scoring[key])
            score, cont = read(path / 'score.json'), read(path / 'continuity.json')
            if (score['final_test_queries_used'] or cont['final_test_queries_used']
                or score['binding'] != cont['binding']
                or score['binding']['fit_receipt_sha256'] != sha256(path / 'complete.json')):
                raise ValueError('Mismatched final score binding')
            checked(path / 'recall.f64.npy', score['recall_sha256'])
            checked(path / 'continuity.f64.npy', cont['values_sha256'])
            for name in ['complete.json', 'score.json', 'continuity.json', 'scoring-complete.json',
                         'recall.f64.npy', 'continuity.f64.npy']:
                bindings[str(path / name)] = sha256(path / name)
    return bindings


def original_paths(arm, dimension):
    if arm == 'original_constant_300k':
        return (C / f'dose/constant-{dimension}d/u0300000/evaluation.f32.npy',
                NORMAL / f'controls/constant-{dimension}d-300k')
    path = fit_path(arm, dimension)
    return path / 'evaluation.f32.npy', path


def dense_paths(arm, dimension):
    if arm == 'original_constant_300k':
        source = C / f'density-300k-v1/maps/2m-constant-{dimension}d-300000'
        return source / 'coordinates.f32.npy', source / 'complete.json'
    source = STUDY / f'maps/{arm}-{dimension}d'
    return source / 'coordinates.f32.npy', source / 'complete.json'
