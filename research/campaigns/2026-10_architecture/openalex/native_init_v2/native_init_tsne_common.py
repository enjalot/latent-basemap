"""Bindings and shared checks for the native-initialized 2M t-SNE study."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import resource
import sys
import time
import numpy as np

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
STUDY = C / 'native-init-tsne-2m-v1'
FROZEN = C / 'priority-code-v1'
CAP_CODE = C / 'native-local-cap-code-v1'
BASELINE = C / 'large-tsne-2m-v1'
PARENT = BASELINE / 'fits/p100-2d-s0'
sys.path.insert(0, str(FROZEN))
from common import ROOT, sha256, write_json, disk_guard


def read(path):
    return json.loads(path.read_text())


def now():
    return datetime.now(timezone.utc).isoformat()


def available_host():
    return int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                    if line.startswith('MemAvailable:')))*1024


def live(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().split(') ', 1)[1].split()[0] != 'Z'
    except FileNotFoundError:
        return False


def checked(path, expected):
    if sha256(path) != expected:
        raise ValueError('Changed input: '+str(path))


def qualified(verify_inputs=True):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('CPU-only environment required')
    plan, execution = read(STUDY/'contract.json'), read(STUDY/'execution-v2.json')
    checked(STUDY/'contract.json', execution['contract_sha256'])
    directory = Path(__file__).parent
    checked(directory/'manifest.json', execution['manifest_sha256'])
    for folder, expected in [(FROZEN, plan['priority_manifest_sha256']),
                             (CAP_CODE, plan['cap_manifest_sha256']),
                             (directory, execution['manifest_sha256'])]:
        checked(folder/'manifest.json', expected)
        for name, digest in read(folder/'manifest.json').items():
            checked(folder/name, digest)
    checked(STUDY/'initialization.f32.npy', plan['initialization_sha256'])
    if verify_inputs:
        for name, expected in plan['input_sha256'].items():
            checked(Path(name), expected)
    return plan


def resource_reason(deadline, rss_gib=48):
    if time.time() >= deadline:
        return 'registered_time_cap'
    if available_host() < 16*2**30:
        return 'host_memory_floor'
    if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 > rss_gib*2**30:
        return 'process_rss_cap'
    try:
        disk_guard(ROOT)
    except RuntimeError:
        return 'disk_floor'
    return None


def native_initialization(points):
    """Center learned coordinates, then use the baseline rescale/jitter convention."""
    from openTSNE import initialization
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError('Invalid native initialization')
    centered = (points.astype(np.float64)-points.mean(axis=0, dtype=np.float64)).astype(np.float32)
    if np.std(centered[:, 0]) <= 0:
        raise ValueError('Collapsed native initialization')
    initialization.rescale(centered, inplace=True, target_std=1e-4)
    initialization.jitter(centered, inplace=True, scale=.01, random_state=0)
    return np.ascontiguousarray(centered)


def make_embedding(affinities, initial, jobs=16, verbose=True):
    from openTSNE import TSNE
    model = TSNE(n_components=2, perplexity=100, initialization='pca',
                 learning_rate='auto', early_exaggeration=12,
                 initial_momentum=.8, final_momentum=.8,
                 negative_gradient_method='fft', n_jobs=jobs, random_state=0, verbose=verbose)
    return model.prepare_initial(affinities=affinities, initialization=initial)


def save_state(path, value):
    import pickle
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
