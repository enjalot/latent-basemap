"""Check encoder-distance quality of early campaign maps with fractional map ties."""
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import numpy as np
from scipy.spatial import cKDTree
from common import ROOT, sha256, write_json
from score_validation import load_endpoint

CAMPAIGN = ROOT / 'research/fidelity-20261017'


def run():
    out = CAMPAIGN / 'distance-initial-2d'
    out.mkdir(exist_ok=False)
    endpoint_paths = {
        **{f'2m-{d}d-50k': CAMPAIGN / f'dose/constant-{d}d/u0050000/evaluation.f32.npy' for d in [2, 3]},
        **{f'tsne-p30-2d-{n}-mode': CAMPAIGN / f'tsne/p30-2d-s0/i{n:05d}/mode30_tau005_nojitter/evaluation.f32.npy'
           for n in [750, 1250, 2250]}}
    endpoints = ['provider', 'uniform-4000000-2d', 'uniform-4000000-3d', *endpoint_paths]
    contract = {'status': 'registered', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'endpoints': endpoints, 'map_k': 15, 'queries': 5000, 'references': 250000,
        'metric': 'expected sum of source cosine distances among15 nearest map points / true15 sum',
        'map_ties': 'Complete boundary shell; fractional expected inclusion under uniform tie-breaking',
        'source_metric': 'float64 dot of fp32-renormalized original fp16; negative rounding clamped to0',
        'secondary': 'expected fraction within1.1 times true source rank15 distance',
        'scope': 'post-result distance diagnostic; not semantic relevance or full125M retrieval',
        'code_sha256': sha256(Path(__file__)), 'final_test_queries_used': False}
    write_json(out / 'contract.json', contract)
    started = time.monotonic()
    truth = ROOT / 'validation/source-truth'
    tr = json.loads((truth / 'complete.json').read_text())
    if tr['status'] != 'complete' or tr['final_test_queries_used']:
        raise ValueError('Invalid truth scope')
    for name, info in tr['files'].items():
        if sha256(truth / name) != info['sha256']:
            raise ValueError('Changed truth')
    gather = json.loads((ROOT / 'candidate-pool/complete.json').read_text())
    if sha256(ROOT / 'candidate-pool/embeddings.f16.npy') != gather['files']['embeddings.f16.npy']['sha256']:
        raise ValueError('Changed source vectors')
    x = np.array(np.load(ROOT / 'candidate-pool/embeddings.f16.npy', mmap_mode='r')[:255000], dtype=np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    offsets = np.load(truth / 'offsets.u64.npy')
    ids = np.load(truth / 'reference_indices.u32.npy')
    mass = np.load(truth / 'mass.f64.npy')
    boundary = np.maximum(0, 1 - np.load(truth / 'boundary.f64.npy'))
    def source_distance(q, found):
        return np.maximum(0, 1 - np.einsum('nd,d->n', x[found], x[250000 + q], dtype=np.float64))
    denominator = np.empty(5000)
    for qi in range(5000):
        a, b = int(offsets[qi]), int(offsets[qi + 1])
        distances = source_distance(qi, ids[a:b])
        np.testing.assert_allclose(distances.max(), boundary[qi], rtol=0, atol=1e-12)
        denominator[qi] = distances @ mass[a:b]
    results = {}
    for name in endpoints:
        if name in endpoint_paths:
            path = endpoint_paths[name]
            sr = json.loads((path.parent / 'score.json').read_text())
            if sr['status'] != 'complete' or sr['final_test_queries_used']:
                raise ValueError('Invalid campaign score')
            if name.startswith('2m'):
                fit = json.loads((path.parent / 'complete.json').read_text())
                expected = fit['files']['evaluation.f32.npy']
            else:
                expected = sr['binding']['coordinates_sha256']
            if sha256(path) != expected:
                raise ValueError('Changed campaign coordinates')
            points = np.load(path)
            binding = {'coordinate_sha256': expected, 'score_sha256': sha256(path.parent / 'score.json')}
        else:
            points, binding = load_endpoint(ROOT, name)
        reference = points[:250000].astype(np.float64)
        query = points[250000:].astype(np.float64)
        tree = cKDTree(reference)
        radius = tree.query(query, k=15, workers=4)[0][:, -1]
        eps = 8 * np.finfo(float).eps * np.maximum(1, radius)
        balls = tree.query_ball_point(query, radius + eps, workers=4)
        all_ids, all_weights, all_distances = [], [], []
        returned_offsets = [0]
        totals, epsilon_coverage = np.empty(5000), np.empty(5000)
        tie_indices, checked_ties = [], []
        for qi, candidates in enumerate(balls):
            candidates = np.sort(np.asarray(candidates, dtype=np.uint32))
            d = np.linalg.norm(reference[candidates] - query[qi], axis=1)
            inside = d <= radius[qi] - eps[qi]
            shell = (d > radius[qi] - eps[qi]) & (d <= radius[qi] + eps[qi])
            if inside.sum() > 15 or inside.sum() + shell.sum() < 15 or not shell.any():
                raise ValueError('Invalid map boundary')
            weights = inside.astype(float) + shell * ((15 - inside.sum()) / shell.sum())
            np.testing.assert_allclose(weights.sum(), 15, atol=1e-12, rtol=0)
            if shell.sum() > 1:
                tie_indices.append(qi)
            if qi in [0, 1, 271, 4999] or (shell.sum() > 1 and len(checked_ties) < 4):
                full = np.linalg.norm(reference - query[qi], axis=1)
                independent_radius = np.partition(full, 14)[14]
                tolerance = 8 * np.finfo(float).eps * max(1, independent_radius)
                strict = full <= independent_radius - tolerance
                tied = (full > independent_radius - tolerance) & (full <= independent_radius + tolerance)
                expected_ids = np.flatnonzero(strict | tied)
                expected_weights = strict[expected_ids].astype(float) + tied[expected_ids] * ((15 - strict.sum()) / tied.sum())
                np.testing.assert_array_equal(candidates, expected_ids)
                np.testing.assert_allclose(weights, expected_weights, atol=1e-14, rtol=0)
                if shell.sum() > 1:
                    checked_ties.append(qi)
            distances = source_distance(qi, candidates)
            totals[qi] = distances @ weights
            epsilon_coverage[qi] = weights @ (distances <= 1.1 * boundary[qi] + 1e-12) / 15
            all_ids.append(candidates); all_weights.append(weights); all_distances.append(distances)
            returned_offsets.append(returned_offsets[-1] + len(candidates))
        if np.any(totals < denominator - 1e-10):
            raise ValueError('Map distance sum beats exhaustive source optimum')
        valid = denominator > 1e-12
        ratio = np.divide(totals, denominator, out=np.full(5000, np.nan), where=valid)
        excess = (totals - denominator) / 15
        path = out / f'{name}.npz'
        np.savez(path, offsets=np.array(returned_offsets, dtype=np.uint64), reference_ids=np.concatenate(all_ids),
            inclusion_mass=np.concatenate(all_weights), source_distance=np.concatenate(all_distances),
            ratio=ratio, absolute_excess=excess, epsilon_coverage=epsilon_coverage)
        result = {'binding': binding, 'pooled_distance_ratio': float(totals.sum() / denominator.sum()),
            'mean_absolute_cosine_distance_excess': float(excess.mean()),
            'median_query_distance_ratio': float(np.nanmedian(ratio)),
            'p95_query_distance_ratio': float(np.nanquantile(ratio, .95)),
            'within_10pct_of_true_k15_boundary': float(epsilon_coverage.mean()),
            'undefined_ratio_queries': int((~valid).sum()), 'map_boundary_tie_queries': len(tie_indices),
            'independent_map_witnesses': {'fixed': [0, 1, 271, 4999], 'tied': checked_ties, 'status': 'passed'},
            'arrays_sha256': sha256(path)}
        if not name.startswith(('2m', 'tsne')):
            old = np.load(ROOT / 'validation/neighbor-distance-4m' / f'{name}.npz')
            np.testing.assert_allclose(ratio, old['ratio'], atol=1e-14, rtol=0)
            np.testing.assert_allclose(epsilon_coverage, old['epsilon_coverage'], atol=1e-14, rtol=0)
            result['old_no_tie_diagnostic_reproduced'] = True
        results[name] = result
        print(json.dumps({'endpoint': name, **result}), flush=True)
    write_json(out / 'complete.json', {**contract, 'status': 'complete', 'results': results,
        'truth_sha256': sha256(truth / 'complete.json'), 'seconds': time.monotonic() - started})


if __name__ == '__main__':
    run()
