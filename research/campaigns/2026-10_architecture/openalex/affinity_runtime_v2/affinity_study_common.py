"""Bindings for a prospective attraction breadth/weight training study.

This runtime cannot launch a fit without a separately frozen scientific
contract, successful CUDA qualification and an explicit runtime admission.
"""
from datetime import datetime, timezone
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
STUDY = C / 'affinity-training-v1'
CUDA_CODE = C / 'affinity-sampler-gpu-code-v2'
CUDA_STUDY = C / 'affinity-sampler-gpu-v2'
CAP_CODE = C / 'native-local-cap-code-v1'
FROZEN = C / 'priority-code-v1'
sys.path.insert(0, '/home/enjalot/code/latent-basemap')
sys.path.insert(0, str(CUDA_CODE))
sys.path.insert(0, str(FROZEN))
from common import ROOT, sha256, write_json, disk_guard
from campaign_density import load_panel


def read(path):
    return json.loads(path.read_text())


def now():
    return datetime.now(timezone.utc).isoformat()


def checked(path, expected):
    if sha256(path) != expected:
        raise ValueError('Changed attraction-study input: '+str(path))


def case_name(dimension, width, weighted):
    return f'{dimension}d-k{width}-' + ('weighted' if weighted else 'uniform')


def cases():
    return [(d, k, weighted) for k, weighted in [(15, False), (15, True), (300, False), (300, True)]
            for d in [2, 3]]


def resource_check(deadline=None, cpu_rss_gib=None):
    disk_guard(ROOT, 8*2**30)
    available = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                         if line.startswith('MemAvailable:')))*1024
    if available < 16*2**30:
        raise MemoryError('Attraction study requires16GiB available host memory')
    if cpu_rss_gib is not None and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 > cpu_rss_gib*2**30:
        raise MemoryError('Attraction study CPU RSS cap')
    if time.time() >= min(deadline if deadline is not None else 1792283127, 1792283127):
        raise TimeoutError('Attraction study or original campaign deadline')


def qualified_code():
    plan, execution = read(STUDY/'contract.json'), read(STUDY/'execution.json')
    checked(STUDY/'contract.json', execution['contract_sha256'])
    manifest = Path(__file__).with_name('manifest.json')
    checked(manifest, execution['manifest_sha256'])
    for folder, digest in {str(Path(__file__).parent): execution['manifest_sha256'],
                           **plan['dependency_manifests_sha256']}.items():
        directory = Path(folder)
        checked(directory/'manifest.json', digest)
        for name, expected in read(directory/'manifest.json').items():
            checked(directory/name, expected)
    if (plan['dimensions'] != [2, 3] or plan['widths'] != [15, 300]
        or plan['weighted'] != [False, True] or plan['parent_total_updates'] != 200000
        or plan['milestones_total_updates'] != [250000, 300000]
        or plan['recipe'] not in ['native', 'learned_logit']):
        raise ValueError('Unsupported attraction-study design')
    return plan


def qualified_inputs(plan, check=lambda: None):
    for name, expected in plan['input_sha256'].items():
        check()
        checked(Path(name), expected)


def qualified_cuda(plan):
    complete = read(CUDA_STUDY/'complete.json')
    execution = read(CUDA_STUDY/'execution.json')
    checked(CUDA_STUDY/'contract.json', complete['contract_sha256'])
    checked(CUDA_STUDY/'execution.json', complete['execution_sha256'])
    checked(CUDA_CODE/'manifest.json', execution['manifest_sha256'])
    if (complete['status'] != 'passed' or len(complete['restart_cases']) != 16
        or len(complete['timing_cases']) != 4 or not complete['training_rows_only']
        or complete['evaluation_coordinates_produced'] or complete['final_test_queries_used']):
        raise ValueError('Full CUDA qualification did not pass')
    checked(CUDA_STUDY/'sampler-complete.json', complete['sampler_receipt_sha256'])
    for d, k, weighted in cases():
        name = f"{plan['recipe']}-{case_name(d, k, weighted)}"
        row = complete['restart_cases'][name]
        if (row['status'] != 'passed' or row['successful_updates'] != 128
            or not row.get('caller_parent_state_preserved')
            or not row.get('caller_resume_state_preserved')
            or row['full_state_sha256'] != row['resumed_state_sha256']
            or row['binding']['contract_sha256'] != complete['contract_sha256']):
            raise ValueError('Selected CUDA training case did not pass')
        if read(CUDA_STUDY/'cases'/name/'restart-audit.json') != row:
            raise ValueError('Changed CUDA restart audit')
    return complete


def qualified_admission(plan):
    admission = read(STUDY/'admission.json')
    if admission['status'] != 'passed' or admission['contract_sha256'] != sha256(STUDY/'contract.json'):
        raise ValueError('Attraction training has not been admitted')
    checked(CUDA_STUDY/'complete.json', admission['cuda_complete_sha256'])
    qualified_cuda(plan)
    window = read(STUDY/'window.json')
    if window['admission_sha256'] != sha256(STUDY/'admission.json'):
        raise ValueError('Changed execution window')
    return window


def row_roles():
    _, references, queries = load_panel()
    training = np.load(ROOT/'training/uniform-2000000/graph/store_rows.u32.npy')
    if training.shape != (2000000,) or np.any(training < 260000):
        raise ValueError('Training population includes reserved evaluation rows')
    np.testing.assert_array_equal(queries, np.arange(250000, 255000))
    np.testing.assert_array_equal(references[:250000], np.arange(250000))
    if len(references) != 2000000 or np.intersect1d(training, references).size or np.intersect1d(references, queries).size:
        raise ValueError('Changed or overlapping evaluation roles')
    if np.any((references >= 255000) & (references < 260000)):
        raise ValueError('Final-test rows are present in the reference panel')
    return training, np.concatenate([references, queries])


def original_projection(dense):
    if dense.shape[0] != 2005000:
        raise ValueError('Expected2M references followed by5K development queries')
    return np.concatenate([dense[:250000], dense[2000000:]])
