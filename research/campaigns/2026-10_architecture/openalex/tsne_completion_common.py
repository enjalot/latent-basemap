"""Bindings and resource limits for completion of the existing3D trajectory."""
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
BASELINE, INIT = C/'large-tsne-2m-v1', C/'native-init-tsne-2m-v1'
PARENT = BASELINE/'fits/p100-3d-s0'
STUDY, CODE = C/'large-tsne-3d-completion-v1', C/'large-tsne-3d-completion-code-v1'
DEPENDENCIES = [C/name for name in ['priority-code-v1', 'tsne-terminal-accounting-code-v1',
    'native-local-cap-code-v1', 'native-init-tsne-code-v2', 'native-init-tsne-audit-code-v1']]
for folder in DEPENDENCIES:
    sys.path.insert(0, str(folder))
from common import ROOT, sha256, write_json, disk_guard
from tsne_terminal_accounting import decode_saved_count

DEADLINE = 1792283127
METRICS = ['original_B15', 'original_B250', 'original_B2000', 'original_continuity',
           'dense_B15', 'dense_B250', 'dense_B2000', 'dense_B16000', 'dense_continuity']
CONTROLS = ['previous1250', 'native300K', 'learned_cap2']
SEED, DRAWS, FAMILY = 2026101747, 50000, 27


def read(path):
    return json.loads(Path(path).read_text())


def now():
    return datetime.now(timezone.utc).isoformat()


def checked(path, digest):
    if sha256(path) != digest:
        raise ValueError('Changed continuation input: '+str(path))


def process_token(pid):
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return None if fields[0] == 'Z' else {'pid': int(pid), 'start_ticks': int(fields[19])}
    except FileNotFoundError:
        return None


def still_live(token):
    return process_token(token['pid']) == token


def available_host():
    return int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                    if line.startswith('MemAvailable:')))*1024


def resource_reason(deadline, rss_gib=48):
    if time.time() >= min(deadline, DEADLINE):
        return 'elapsed_time_cap'
    if available_host() < 16*2**30:
        return 'host_available_floor'
    if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 > rss_gib*2**30:
        return 'rss_cap'
    try:
        disk_guard(ROOT)
    except RuntimeError:
        return 'disk_floor'
    return None


class Guard:
    def __init__(self, stage, deadline, rss_gib=48):
        self.stage, self.deadline, self.rss_gib, self.last = stage, deadline, rss_gib, 0.

    def __call__(self, **details):
        reason = resource_reason(self.deadline, self.rss_gib)
        if reason:
            raise RuntimeError(reason)
        if time.monotonic()-self.last > 5:
            write_json(STUDY/f'{self.stage}-progress.json', {'status': 'working', 'pid': os.getpid(),
                'updated_utc': now(), 'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024, **details})
            self.last = time.monotonic()


def qualified(inputs=True):
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    plan, execution = read(STUDY/'contract.json'), read(STUDY/'execution.json')
    checked(STUDY/'contract.json', execution['contract_sha256'])
    for name, digest in {str(CODE): execution['manifest_sha256'], **plan['dependency_manifests']}.items():
        folder = Path(name); checked(folder/'manifest.json', digest)
        for filename, expected in read(folder/'manifest.json').items():
            checked(folder/filename, expected)
    if inputs:
        for path, digest in plan['input_sha256'].items():
            checked(path, digest)
    assert plan['target_total_actual_updates'] == 2250 and plan['family_size'] == FAMILY
    return plan


def reviewed_parent(plan):
    decision = read(STUDY/'decision.json')
    checked(STUDY/'contract.json', decision['contract_sha256'])
    checked(CODE/'manifest.json', decision['manifest_sha256'])
    assert decision['decision'] == 'complete_existing_3d_to_2250'
    assert decision['original_window_respected'] and decision['review_summary']
    assert not any(still_live(token) for token in plan['baseline_processes'])
    required = [BASELINE/'fit-queue-terminal.json', BASELINE/'progress.json',
                BASELINE/'fit-3d.log', PARENT/'progress.json', PARENT/'state.pkl']
    for path in required:
        checked(path, decision['evidence_sha256'][str(path)])
    assert read(BASELINE/'progress.json')['status'] in ['complete', 'incomplete']
    assert not (PARENT/'complete.json').exists(), 'Original2250 already completed'
    assert (BASELINE/'fit-3d.log').read_text().startswith((STUDY/'parent-log-prefix.txt').read_text())
    return decision


def array_sha(array):
    view = memoryview(np.ascontiguousarray(array)).cast('B')
    digest = hashlib.sha256()
    for begin in range(0, len(view), 8*2**20):
        digest.update(view[begin:begin+8*2**20])
    return digest.hexdigest()


def control_coordinates():
    return {'previous1250': PARENT/'i01250/placed/evaluation-density.f32.npy',
        'native300K': C/'density-300k-v1/maps/2m-constant-3d-300000/coordinates.f32.npy',
        'learned_cap2': C/'normalization-local-cap-v1/3d-learned-cap2/coordinates.f32.npy'}
