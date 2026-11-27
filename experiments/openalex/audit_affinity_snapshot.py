"""Read-only audit of an immutable interim attraction checkpoint and both panels."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import argparse
from pathlib import Path
import sys
import time
import numpy as np
import torch
from threadpoolctl import threadpool_limits

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
sys.path.insert(0, str(C/'affinity-result-audit-code-v1'))
from audit_affinity_result import (ROOT, STUDY, read, now, checked, sha256, write_json,
    qualified_code, qualified_inputs, row_roles, resource_check, qualify_auditor,
    truth_arrays, audit_state, verify_metrics)


def run(dimension, width, weighted, updates):
    start = time.monotonic()
    deadline = min(time.time()+120, read(STUDY/'window.json')['deadline_timestamp'])
    check = lambda: resource_check(deadline, cpu_rss_gib=4)
    execution = read(STUDY/'snapshot-audit-execution.json')
    folder = Path(__file__).parent
    checked(folder/'manifest.json', execution['manifest_sha256'])
    for name, digest in read(folder/'manifest.json').items():
        checked(folder/name, digest)
    checked(STUDY/'audit-execution.json', execution['parent_audit_execution_sha256'])
    qualify_auditor()
    plan = qualified_code()
    qualified_inputs(plan, check)
    _, evaluation = row_roles()
    name = f'{dimension}d-k{width}-'+('weighted' if weighted else 'uniform')
    target = STUDY/'snapshot-audits'/f'{name}-u{updates:07d}.json'
    if target.exists():
        raise FileExistsError('Snapshot audit already exists')
    snapshot = STUDY/'fits'/name/f'u{updates:07d}'
    receipt = read(snapshot/'complete.json')
    assert receipt['status'] == 'complete' and not receipt['final_test_queries_used']
    assert receipt['dimension'] == dimension and receipt['width'] == width
    assert receipt['weighted'] == weighted and receipt['completed_total'] == updates
    checked(STUDY/'contract.json', receipt['study_contract_sha256'])
    checked(STUDY/'execution.json', receipt['execution_sha256'])
    checked(STUDY/'window.json', receipt['window_sha256'])
    checked(C/'affinity-training-code-v1/train_affinity_study.py', receipt['worker_sha256'])
    for filename, digest in receipt['files'].items():
        check()
        checked(snapshot/filename, digest)
    points = np.load(snapshot/'evaluation-density.f32.npy', mmap_mode='r')
    assert points.shape == (2005000, dimension) and np.isfinite(points).all()
    np.testing.assert_array_equal(np.concatenate([points[:250000], points[2000000:]]),
                                  np.load(snapshot/'evaluation.f32.npy'))
    scored = STUDY/'scores'/f'{name}-u{updates:07d}'
    complete = read(scored/'complete.json')
    assert complete['status'] == 'complete' and not complete['final_test_queries_used']
    checked(snapshot/'complete.json', complete['binding']['fit_receipt_sha256'])
    checked(snapshot/'evaluation-density.f32.npy', complete['binding']['coordinate_sha256'])
    for panel, digest in complete['score_sha256'].items():
        checked(scored/panel/'score.json', digest)
        assert read(scored/panel/'score.json')['binding'] == complete['binding']
    metadata = read(ROOT/'validation/query-metadata.json')
    np.testing.assert_array_equal([r['store_row'] for r in metadata], evaluation[2000000:])
    np.testing.assert_array_equal([r['row'] for r in metadata], np.load(C/'density-2m-v1/query_source_rows.u32.npy'))
    truths = {'original250k': truth_arrays(ROOT/'validation/source-truth'),
              'density2m': truth_arrays(C/'density-2m-v1/source-truth', nested=True)}
    values, records, witnesses = verify_metrics(scored, points, metadata, truths, check)
    checked(scored/'metrics.f64.npy', complete['metrics_sha256'])
    np.testing.assert_array_equal(values, np.load(scored/'metrics.f64.npy'))
    source = np.load(ROOT/'candidate-pool/embeddings.f16.npy', mmap_mode='r')
    torch.set_num_threads(4)
    state = audit_state(snapshot, receipt, evaluation, source, points)
    check()
    assert not torch.cuda.is_initialized()
    target.parent.mkdir(exist_ok=True)
    write_json(target, {'status': 'passed', 'completed_utc': now(),
        'snapshot': str(snapshot), 'fit_receipt_sha256': sha256(snapshot/'complete.json'),
        'score_complete_sha256': sha256(scored/'complete.json'), 'state': state,
        'metric_witnesses': witnesses, 'means': values.mean(axis=0).tolist(),
        'recall': {panel: record['recall'] for panel, record in records.items()},
        'continuity': {panel: record['continuity'] for panel, record in records.items()},
        'seconds': time.monotonic()-start, 'worker_sha256': sha256(Path(__file__)),
        'scope': 'Interim numerical and checkpoint audit; no final-family comparison or promotion.',
        'final_test_queries_used': False})
    print({'audit': str(target), 'means': values.mean(axis=0).tolist(),
           'seconds': time.monotonic()-start}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dimension', type=int, choices=[2, 3], required=True)
    parser.add_argument('--width', type=int, choices=[15, 300], required=True)
    parser.add_argument('--weighted', action='store_true')
    parser.add_argument('--updates', type=int, choices=[250000, 300000], required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        run(args.dimension, args.width, args.weighted, args.updates)
