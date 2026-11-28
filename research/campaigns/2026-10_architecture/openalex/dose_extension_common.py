"""Prospective 300K->400K continuation using the unchanged native dose worker."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import resource
import sys
import time
import numpy as np
import torch

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
STUDY = C/'dose-extension-400k-v1'
CODE = C/'dose-extension-400k-code-v1'
FROZEN = C/'priority-code-v1'
PRIOR = C/'affinity-training-v1'
DEPENDENCIES = [FROZEN, C/'native-local-cap-code-v1',
                C/'native-init-tsne-code-v2', C/'native-init-tsne-audit-code-v1']
sys.path.insert(0, '/home/enjalot/code/latent-basemap')
for folder in DEPENDENCIES:
    sys.path.insert(0, str(folder))
from common import ROOT, sha256, write_json, disk_guard
from native import make_model
from train import normalized
from campaign_native_local_cap import score, BUDGETS
from local_cap_geometry import paired_bootstrap
from audit_native_init_result import verify_metrics, explicit_bootstrap
from campaign_density_score import truth_arrays
from campaign_priority import identity, alive

METRICS = ['original_B15', 'original_B250', 'original_B2000', 'original_continuity',
           'dense_B15', 'dense_B250', 'dense_B2000', 'dense_B16000', 'dense_continuity']


def read(path):
    return json.loads(Path(path).read_text())


def now():
    return datetime.now(timezone.utc).isoformat()


def checked(path, expected):
    if sha256(path) != expected:
        raise ValueError('Changed continuation input: '+str(path))


def branch(dimension):
    return C/'dose'/f'continued-{dimension}d-400k-v1'


def parent(dimension):
    return C/f'dose/constant-{dimension}d/u0300000'


def resource_check(deadline=None, rss_gib=None):
    disk_guard(ROOT, 3*2**30)
    available = int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines()
                         if x.startswith('MemAvailable:')))*1024
    if available < 16*2**30:
        raise MemoryError('Host memory floor')
    if rss_gib and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 > rss_gib*2**30:
        raise MemoryError('Continuation process RSS cap')
    if time.time() >= min(deadline or 1792283127, 1792283127):
        raise TimeoutError('Continuation or campaign deadline')


def qualify(verify_inputs=True):
    plan, execution = read(STUDY/'contract.json'), read(STUDY/'execution.json')
    checked(STUDY/'contract.json', execution['contract_sha256'])
    for folder, digest in {str(CODE): execution['manifest_sha256'], **plan['dependency_manifests']}.items():
        directory = Path(folder); checked(directory/'manifest.json', digest)
        for name, expected in read(directory/'manifest.json').items():
            checked(directory/name, expected)
    assert plan['parent_total_updates'] == 300000 and plan['target_total_updates'] == 400000
    if verify_inputs:
        for path, digest in plan['input_sha256'].items():
            resource_check(); checked(path, digest)
    return plan


def row_roles():
    anchors = np.load(ROOT/'training/uniform-2000000/graph/store_rows.u32.npy')
    refs = np.load(C/'density-2m-v1/reference_store_rows.u32.npy')
    queries = np.load(C/'density-2m-v1/query_store_rows.u32.npy')
    np.testing.assert_array_equal(refs[:250000], np.arange(250000))
    np.testing.assert_array_equal(queries, np.arange(250000, 255000))
    assert len(anchors) == len(refs) == 2000000
    evaluation = np.concatenate([refs, queries])
    assert not np.intersect1d(anchors, evaluation).size
    assert not np.any((np.concatenate([anchors, evaluation]) >= 255000) &
                      (np.concatenate([anchors, evaluation]) < 260000))
    return anchors, evaluation


def audit_state(snapshot, points, evaluation, source):
    receipt = read(snapshot/'complete.json')
    for name in ['checkpoint.pt', 'model.pt', 'evaluation.f32.npy']:
        checked(snapshot/name, receipt['files'][name])
    saved = torch.load(snapshot/'checkpoint.pt', map_location='cpu', weights_only=False)
    exported = torch.load(snapshot/'model.pt', map_location='cpu', weights_only=False)
    binding = read(snapshot.parent/'contract.json')
    assert saved['binding'] == exported['binding'] == binding
    assert all(receipt[k] == v for k, v in binding.items())
    assert saved['completed_total'] == exported['completed_total'] == receipt['completed_total']
    steps = sorted(set(float(s['step']) for s in saved['optimizer']['state'].values()))
    assert steps == [float(receipt['completed_total'])]
    assert saved['model'].keys() == exported['model'].keys()
    for key, value in saved['model'].items():
        assert torch.equal(value, exported['model'][key]) and torch.isfinite(value).all()
    for state in saved['optimizer']['state'].values():
        assert all(torch.isfinite(v).all() for v in state.values() if isinstance(v, torch.Tensor))
    assert saved['scaler']['scale'] > 0
    assert all(key in saved for key in ['generator', 'cpu_rng', 'cuda_rng', 'overflow_retries'])
    net = make_model(receipt['dimension'], device='cpu').eval(); net.load_state_dict(exported['model'])
    indices = np.array([0, 271, 249999, 250000, 1000000, 1999999, 2000000, 2004999])
    with torch.inference_mode():
        expected = net(torch.from_numpy(normalized(source[evaluation[indices]]).astype(np.float32))).numpy()
    np.testing.assert_allclose(expected, points[indices], atol=1e-5, rtol=1e-5)
    return {'status': 'passed', 'completed_total': receipt['completed_total'], 'optimizer_steps': steps,
        'checkpoint_matches_export': True, 'finite_optimizer_and_model': True,
        'serialized_rng_state_present': True, 'inference_rows': indices.tolist(),
        'maximum_CPU_GPU_absolute_difference': float(np.max(abs(expected-points[indices])))}


def require_decision(plan):
    decision = read(STUDY/'decision.json')
    checked(STUDY/'contract.json', decision['contract_sha256'])
    checked(CODE/'manifest.json', decision['manifest_sha256'])
    assert decision['decision'] == 'run_both_to_400k' and decision['review_summary'].strip()
    assert decision['target_total_updates'] == 400000 and not decision['automatic_further_extension']
    assert decision['prior_final_or_failure_reviewed']
    assert str(PRIOR/'terminal.json') in decision['evidence_sha256']
    for path, digest in decision['evidence_sha256'].items():
        checked(path, digest)
    terminal = read(PRIOR/'terminal.json')
    if terminal['status'] == 'complete':
        assert terminal['all_children_exited']
        for path in [PRIOR/'comparison.json', PRIOR/'result-audit.json']:
            assert str(path) in decision['evidence_sha256']
        assert read(PRIOR/'result-audit.json')['status'] == 'passed'
    for process in plan['wait_for_actual_process_exit']:
        if alive(process):
            raise RuntimeError('Prior queue process remains live; do not acquire GPU')
    return decision
