"""Prospective normal-phase refinement with native-map displacement transfer."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time
import numpy as np

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
STUDY, CODE = C/'native-refinement-3d-v2', C/'native-refinement-3d-code-v2'
PARENT = C/'large-tsne-2m-v1/fits/p100-2d-s0'
PRIOR = C/'native-refinement-transport-v1'
CALIBRATION = C/'large-tsne-3d-completion-v1/fit/anchors.f32.npy'
BEST = C/'normalization-local-cap-v1/3d-learned-cap2'
DEPENDENCIES = [C/name for name in ['priority-code-v1', 'native-local-cap-code-v1',
    'native-init-tsne-code-v2', 'native-init-tsne-audit-code-v1',
    'native-refinement-transport-math-code-v1', 'compact-tsne-state-code-v2']]
for folder in DEPENDENCIES:
    sys.path.insert(0, str(folder))
from common import ROOT, sha256, write_json, disk_guard
from campaign_priority import identity, alive

MILESTONES = [10, 50, 200]
METRICS = ['original_B15', 'original_B250', 'original_B2000', 'original_continuity',
           'dense_B15', 'dense_B250', 'dense_B2000', 'dense_B16000', 'dense_continuity']
DIRECT = C/'density-300k-v1/maps/2m-constant-3d-300000/coordinates.f32.npy'
NATIVE = C/'training-generalization-v1/native-3d-training.f32.npy'
SEARCH = C/'large-tsne-2m-v1/placement-search'
RADIUS = C/'native-local-cap-v1/radius-3d.f64.npy'


def read(path):
    return json.loads(Path(path).read_text())


def now():
    return datetime.now(timezone.utc).isoformat()


def checked(path, expected):
    if sha256(Path(path)) != expected:
        raise ValueError('Changed refinement input: '+str(path))


def guard(deadline=1792283127, rss_gib=48):
    disk_guard(ROOT, 3*2**30)
    available = int(next(s.split()[1] for s in Path('/proc/meminfo').read_text().splitlines()
                         if s.startswith('MemAvailable:')))*1024
    if available < 16*2**30 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 > rss_gib*2**30:
        raise MemoryError('Refinement host limit')
    if time.time() >= min(deadline, 1792283127):
        raise TimeoutError('Refinement or campaign deadline')


def qualify(inputs=True):
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    plan, execution = read(STUDY/'contract.json'), read(STUDY/'execution.json')
    checked(STUDY/'contract.json', execution['contract_sha256'])
    for folder, digest in {str(CODE): execution['manifest_sha256'], **plan['dependencies']}.items():
        directory = Path(folder); checked(directory/'manifest.json', digest)
        for name, expected in read(directory/'manifest.json').items():
            checked(directory/name, expected)
    if inputs:
        for path, digest in plan['input_sha256'].items():
            guard(); checked(path, digest)
    assert plan['milestones'] == MILESTONES and plan['family_size'] == 135
    checked(STUDY/'initialization.f64.npy', plan['initialization_sha256'])
    return plan


def require_decision():
    decision = read(STUDY/'decision.json')
    checked(STUDY/'contract.json', decision['contract_sha256'])
    checked(CODE/'manifest.json', decision['manifest_sha256'])
    assert decision['decision'] == 'run_3d_short_refinement_with_transport'
    assert decision['review_summary'] and not decision['automatic_further_extension']
    assert str(PRIOR/'terminal.json') in decision['evidence_sha256']
    for path, digest in decision['evidence_sha256'].items():
        checked(path, digest)
    failure = C/'native-refinement-3d-v1'
    assert decision['timing_refusal_reviewed']
    assert str(failure/'timing-refusal-review.json') in decision['evidence_sha256']
    assert str(failure/'terminal.json') in decision['evidence_sha256']
    assert read(failure/'terminal.json')['all_started_children_exited']
    assert not (failure/'fit/contract.json').exists() and not (failure/'summary.json').exists()
    terminal = read(PRIOR/'terminal.json')
    if terminal['status'].startswith('complete'):
        assert terminal['all_children_exited']
        assert str(PRIOR/'result-audit.json') in decision['evidence_sha256']
        assert read(PRIOR/'result-audit.json')['status'] == 'passed'
    else:
        assert decision['prior_failure_reviewed']
    for process in read(STUDY/'contract.json')['wait_for_actual_exit']:
        if alive(process):
            raise RuntimeError('Previous CPU study remains live')
    return decision


def window():
    w = read(STUDY/'window.json')
    checked(STUDY/'contract.json', w['contract_sha256'])
    checked(STUDY/'decision.json', w['decision_sha256'])
    return w


def array_sha(array):
    h = hashlib.sha256(); data = memoryview(np.ascontiguousarray(array)).cast('B')
    for start in range(0, len(data), 8*2**20):
        h.update(data[start:start+8*2**20])
    return h.hexdigest()


def case_name(iteration, capped):
    return f'i{iteration:05d}-'+('cap2' if capped else 'uncapped')


def cases():
    return [(i, cap) for i in MILESTONES for cap in [False, True]]
