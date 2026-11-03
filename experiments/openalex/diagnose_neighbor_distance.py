"""Distance-aware diagnostic of the existing maps; no training or final-test use."""
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import numpy as np
from scipy.spatial import cKDTree

from common import ROOT, sha256, write_json
from score_validation import load_endpoint


def run(root=ROOT):
    out = root / 'validation/neighbor-distance-4m'
    out.mkdir(exist_ok=False)
    endpoints = ['provider', 'uniform-2000000-2d', 'uniform-2000000-3d',
                 'uniform-4000000-2d', 'uniform-4000000-3d']
    truth = root / 'validation/source-truth'
    receipt = json.loads((truth / 'complete.json').read_text())
    for name, value in receipt['files'].items():
        if sha256(truth / name) != value['sha256']:
            raise ValueError('Changed source truth')
    contract = {'status': 'registered', 'created_utc': datetime.now(timezone.utc).isoformat(),
                'endpoints': endpoints, 'queries': 5000, 'references': 250000, 'map_k': 15,
                'distance': '1 - float64 dot of the same fp32-normalized source vectors as truth',
                'epsilon': .1, 'final_test_queries_used': False,
                'boundary_ties': 'source-distance diagnostic uses deterministic distance/ID ordering at map ties; reports affected queries',
                'truth_sha256': sha256(truth / 'complete.json'),
                'code_sha256': sha256(Path(__file__)),
                'scope': 'post-result diagnostic; distances are not semantic judgments and do not replace exact-ID recall'}
    write_json(out / 'contract.json', contract)
    started = time.monotonic()
    x = np.array(np.load(root / 'candidate-pool/embeddings.f16.npy', mmap_mode='r')[:255000], dtype=np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    offsets = np.load(truth / 'offsets.u64.npy')
    ids = np.load(truth / 'reference_indices.u32.npy')
    mass = np.load(truth / 'mass.f64.npy')
    if np.any(np.diff(offsets) != 15):
        raise ValueError('Expanded source ties require a separate distance aggregation')
    true_ids = ids.reshape(5000, 15)
    def source_distance(found):
        answer = np.empty(found.shape, dtype=np.float64)
        for begin in range(0, len(found), 128):
            end = min(begin + 128, len(found))
            answer[begin:end] = 1 - np.einsum('qkd,qd->qk', x[found[begin:end]],
                x[250000+begin:250000+end], dtype=np.float64)
        if np.any(answer < -1e-6):
            raise ValueError('Invalid source distance')
        return np.maximum(answer, 0)
    true_distance = source_distance(true_ids)
    denominator = (true_distance * mass.reshape(5000, 15)).sum(axis=1)
    boundary = 1 - np.load(truth / 'boundary.f64.npy')
    np.testing.assert_allclose(true_distance.max(axis=1), boundary, atol=1e-12, rtol=0)
    result = {}
    for endpoint in endpoints + ['random']:
        if endpoint == 'random':
            found = np.stack([np.random.default_rng(2026101600+i).choice(250000, 15, replace=False) for i in range(5000)])
            binding, ties = {'seed_rule': '2026101600 + query index'}, 0
        else:
            points, binding = load_endpoint(root, endpoint)
            reference = points[:250000].astype(np.float64)
            query = points[250000:].astype(np.float64)
            tree = cKDTree(reference)
            distances, found = tree.query(query, k=16, workers=4)
            tied = np.abs(distances[:, 14] - distances[:, 15]) <= 8*np.finfo(float).eps*np.maximum(1, distances[:, 14])
            found = found[:, :15].copy()
            for i in np.flatnonzero(tied):
                radius = distances[i, 14]
                candidates = np.array(tree.query_ball_point(query[i], radius + 8*np.finfo(float).eps*max(1, radius)))
                ds = np.linalg.norm(reference[candidates] - query[i], axis=1)
                found[i] = candidates[np.lexsort((candidates, ds))[:15]]
            ties = int(tied.sum())
        distance = source_distance(found)
        total = distance.sum(axis=1)
        valid = denominator > 1e-12
        ratio = np.divide(total, denominator, out=np.full(5000, np.nan), where=valid)
        excess = (total - denominator) / 15
        epsilon = (distance <= boundary[:, None] * 1.1 + 1e-12).mean(axis=1)
        np.savez(out / f'{endpoint}.npz', reference_ids=found.astype(np.uint32), source_distance=distance,
                 ratio=ratio, absolute_excess=excess, epsilon_coverage=epsilon)
        result[endpoint] = {'binding': binding, 'pooled_distance_ratio': float(total.sum()/denominator.sum()),
            'mean_absolute_cosine_distance_excess': float(excess.mean()),
            'median_query_distance_ratio': float(np.nanmedian(ratio)),
            'p95_query_distance_ratio': float(np.nanquantile(ratio, .95)),
            'within_10pct_of_true_k15_boundary': float(epsilon.mean()),
            'undefined_ratio_queries': int((~valid).sum()), 'map_boundary_tie_queries': ties,
            'arrays_sha256': sha256(out / f'{endpoint}.npz')}
        print(json.dumps({'endpoint':endpoint, **result[endpoint]}), flush=True)
    write_json(out / 'complete.json', {**contract, 'status':'complete', 'results':result,
                                      'wall_seconds':time.monotonic()-started})


if __name__ == '__main__':
    run()
