"""Bindings and resource limits for the prospective matched-update size study.

This module is safe to import in GPU workers: CPU scoring/audit modules are
deliberately imported only by the separate scoring process.
"""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import resource
import sys
import time
import numpy as np

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
ORIGINAL = C/'matched-size-dose-v1'
STUDY = C/'matched-size-dose-recovery-v2'
CODE = C/'matched-size-dose-recovery-code-v2'
FROZEN = C/'priority-code-v1'
sys.path.insert(0, '/home/enjalot/code/latent-basemap')
sys.path.insert(0, str(FROZEN))
from common import ROOT, sha256, write_json, disk_guard
from campaign_priority import identity, alive

GRAPH = ROOT/'training/uniform-12000000/graph'
SOURCE = ROOT/'candidate-pool/embeddings.f16.npy'
METRICS = ['original_B15', 'original_B250', 'original_B2000', 'original_continuity',
           'dense_B15', 'dense_B250', 'dense_B2000', 'dense_B16000', 'dense_continuity']
DOSES = [100000, 200000, 300000]


def read(path):
    return json.loads(Path(path).read_text())


def now():
    return datetime.now(timezone.utc).isoformat()


def checked(path, expected):
    if sha256(Path(path)) != expected:
        raise ValueError('Changed matched-size input: '+str(path))


def guard(deadline=1792283127, rss_gib=None):
    disk_guard(ROOT, 6*2**30)
    available = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                         if line.startswith('MemAvailable:')))*1024
    if available < 16*2**30:
        raise MemoryError('Available host memory floor')
    if rss_gib and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 > rss_gib*2**30:
        raise MemoryError('Matched-size process RSS limit')
    if time.time() >= min(deadline, 1792283127):
        raise TimeoutError('Matched-size or campaign deadline')


def qualify(inputs=False, deadline=1792283127):
    plan, execution = read(STUDY/'contract.json'), read(STUDY/'execution.json')
    checked(STUDY/'contract.json', execution['contract_sha256'])
    for folder, expected in {str(CODE): execution['manifest_sha256'], **plan['dependencies']}.items():
        directory = Path(folder)
        checked(directory/'manifest.json', expected)
        for name, digest in read(directory/'manifest.json').items():
            checked(directory/name, digest)
    if inputs:
        for path, digest in plan['input_sha256'].items():
            guard(deadline); checked(path, digest)
    assert plan['doses'] == DOSES and plan['family_size'] == 90
    assert plan['dimensions'] == [2, 3] and plan['training_rows'] == 12000000
    return plan


def parent(dimension):
    return ROOT/f'training/uniform-12000000/native-{dimension}d'


def key(size, dimension, dose):
    return f'{size}m-{dimension}d-u{dose:07d}'


def branch(dimension):
    return STUDY/'fits'/f'{dimension}d'


def snapshot(dimension, dose):
    root = STUDY if (dimension,dose)==(3,300000) else ORIGINAL
    return root/'fits'/f'{dimension}d'/f'u{dose:07d}'


def endpoint_paths(size, dimension, dose):
    if size == 12 and dose == 90000:
        return parent(dimension), C/f'density-2m-v1/maps/uniform-12000000-{dimension}d/coordinates.f32.npy'
    if size == 12:
        return snapshot(dimension, dose), snapshot(dimension, dose)/'coordinates.f32.npy'
    assert size == 2 and dose in DOSES
    fit = C/f'dose/constant-{dimension}d/u{dose:07d}'
    points = (C/f'density-300k-v1/maps/2m-constant-{dimension}d-300000/coordinates.f32.npy'
              if dose == 300000 else ORIGINAL/'control-maps'/key(size, dimension, dose)/'coordinates.f32.npy')
    return fit, points


def endpoint_keys():
    return [(size, d, dose) for d in [2, 3]
            for size, doses in [(2, DOSES), (12, [90000, *DOSES])] for dose in doses]


def row_roles():
    ids = np.load(GRAPH/'store_rows.u32.npy')
    refs = np.load(C/'density-2m-v1/reference_store_rows.u32.npy')
    queries = np.load(C/'density-2m-v1/query_store_rows.u32.npy')
    assert ids.shape == (12000000,) and refs.shape == (2000000,)
    np.testing.assert_array_equal(refs[:250000], np.arange(250000))
    np.testing.assert_array_equal(queries, np.arange(250000, 255000))
    assert ids.min() >= 260000 and ids.max() < 24260000
    seen = np.zeros(24260000, dtype=bool); seen[ids] = True
    assert seen.sum() == len(ids)
    rows = np.concatenate([refs, queries])
    assert not seen[rows].any() and not np.any((rows >= 255000) & (rows < 260000))
    for count in [2000000, 4000000]:
        np.testing.assert_array_equal(ids[:count], np.load(ROOT/f'training/uniform-{count}/graph/store_rows.u32.npy'))
    return ids, rows


def admitted(require_cuda=False):
    window, admission = read(STUDY/'window.json'), read(STUDY/'admission.json')
    checked(STUDY/'contract.json', window['contract_sha256'])
    checked(STUDY/'admission.json', window['admission_sha256'])
    checked(STUDY/'decision.json', admission['decision_sha256'])
    assert admission['status'] == 'admitted'
    if require_cuda:
        assert read(STUDY/'cuda-qualification.json')['status'] == 'passed'
        checked(STUDY/'cuda-qualification.json', read(STUDY/'fit-admission.json')['cuda_qualification_sha256'])
        assert read(STUDY/'fit-admission.json')['status'] == 'admitted'
    guard(window['deadline_timestamp'])
    return window


def require_decision():
    decision = read(STUDY/'decision.json')
    checked(STUDY/'contract.json', decision['contract_sha256'])
    checked(CODE/'manifest.json', decision['manifest_sha256'])
    assert decision['decision'] == 'finish_matched_12m_3d300k_and_original90_contrasts'
    assert decision['review_summary'].strip() and decision['no_automatic_further_extension']
    for path, digest in decision['evidence_sha256'].items():
        checked(path, digest)
    for name in ['affinity-training-v1', 'dose-extension-400k-v1']:
        folder = C/name
        assert str(folder/'terminal.json') in decision['evidence_sha256']
        terminal = read(folder/'terminal.json')
        if terminal['status'] in ['complete', 'complete_and_audited']:
            for filename in [('comparison.json' if name.startswith('affinity') else 'summary.json'), 'result-audit.json']:
                assert str(folder/filename) in decision['evidence_sha256']
            assert read(folder/'result-audit.json')['status'] == 'passed'
        else:
            assert name in decision['reviewed_failures']
        window = read(folder/'window.json')
        process = window.get('controller') or window.get('controller_identity')
        if process and alive(process):
            raise RuntimeError('Prior controller remains alive')
    for process in read(STUDY/'contract.json')['wait_for_actual_process_exit']:
        if alive(process):
            raise RuntimeError('Prior attraction/audit process remains alive')
    return decision


def exact_parent_state(saved, new_binding):
    from size_dose_state import TrainingState,digest
    before=digest(saved)
    state=TrainingState(saved,saved['binding'],own=True)
    assert state.completed==200000 and digest(state.snapshot())==before
    state.binding=new_binding
    assert digest(saved)==before
    return state
