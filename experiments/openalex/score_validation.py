"""CPU map scoring on common source truth, with complete map-boundary tie credit."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import re
import time

import numpy as np
from scipy.spatial import cKDTree

from common import ROOT, sha256, write_json

BUDGETS = [250, 2000]


def map_recall(reference, queries, offsets, source_ids, source_mass, k, budgets=BUDGETS):
    reference, queries = np.asarray(reference, dtype=np.float64), np.asarray(queries, dtype=np.float64)
    tree = cKDTree(reference)
    distance, _ = tree.query(queries, k=budgets, workers=4)
    result = np.empty((len(queries), len(budgets)), dtype=np.float64)
    diagnostics = []
    for bi, budget in enumerate(budgets):
        boundary = distance[:, bi]
        tolerance = 8 * np.finfo(np.float64).eps * np.maximum(1, boundary)
        inner, outer = boundary - tolerance, boundary + tolerance
        inside = tree.query_ball_point(queries, np.maximum(inner, 0), return_length=True, workers=4)
        inside[inner < 0] = 0
        total = tree.query_ball_point(queries, outer, return_length=True, workers=4)
        tied = total - inside
        if np.any(inside > budget) or np.any(total < budget) or np.any(tied <= 0):
            raise ValueError('Map boundary count is inconsistent with requested budget')
        inclusion_at_boundary = (budget - inside) / tied
        for qi in range(len(queries)):
            a, b = int(offsets[qi]), int(offsets[qi + 1])
            d = np.linalg.norm(reference[source_ids[a:b]] - queries[qi], axis=1)
            inclusion = np.where(d <= inner[qi], 1., np.where(d <= outer[qi], inclusion_at_boundary[qi], 0.))
            result[qi, bi] = np.dot(source_mass[a:b], inclusion) / k
        diagnostics.append({'budget': budget, 'queries_with_boundary_ties': int(np.count_nonzero(tied > 1)),
                            'largest_boundary_tie': int(tied.max()), 'mean_boundary_distance': float(boundary.mean())})
    if np.any(result < -1e-12) or np.any(result > 1 + 1e-12):
        raise ValueError('Invalid map recall')
    return result, diagnostics


def query_metadata(root):
    out = root / 'validation/query-metadata.json'
    if out.exists():
        return json.loads(out.read_text())
    import pyarrow.dataset as ds
    metadata = ds.dataset(root / 'candidate-pool/metadata', format='parquet')
    table = metadata.to_table(columns=['store_row', 'row', 'field', 'year', 'type'],
                              filter=(ds.field('store_row') >= 250000) & (ds.field('store_row') < 255000))
    items = sorted(table.to_pylist(), key=lambda x: x['store_row'])
    if [x['store_row'] for x in items] != list(range(250000, 255000)):
        raise ValueError('Incomplete or duplicate validation metadata')
    source_ids = np.load(root / 'candidate-pool/source_rows.u32.npy', mmap_mode='r')
    if not np.array_equal([x['row'] for x in items], source_ids[250000:255000]):
        raise ValueError('Metadata source identities do not match validation rows')
    for item in items:
        item['decade'] = f"{(item['year'] // 10) * 10}s" if item['year'] and item['year'] > 0 else 'unknown'
    write_json(out, items)
    return items


def load_endpoint(root, endpoint):
    if endpoint == 'provider':
        atlas = root / 'supplied-atlas'
        receipt = json.loads((atlas / 'complete.json').read_text())
        # The baseline was independently copied and checked over all125M rows.
        coords = np.load(atlas / 'coordinates.f32.npy', mmap_mode='r')
        source_ids = np.load(root / 'candidate-pool/source_rows.u32.npy', mmap_mode='r')[:255000]
        binding = {'atlas_complete_sha256': sha256(atlas / 'complete.json'),
                   'coordinate_sha256': sha256(atlas / 'coordinates.f32.npy'),
                   'fit_membership': 'unknown; descriptive external comparison, not a controlled holdout'}
        return coords[source_ids], binding
    match = re.fullmatch(r'(uniform|cluster)-(\d+)-(2|3)d', endpoint)
    if not match:
        raise ValueError('Unknown endpoint')
    arm, rows, dimension = match.groups()
    folder = root / 'training' / f'{arm}-{rows}' / f'native-{dimension}d-fp32-projection'
    receipt = json.loads((folder / 'complete.json').read_text())
    if receipt['status'] != 'complete' or sha256(folder / 'evaluation.f32.npy') != receipt['sha256']:
        raise ValueError('Unqualified float32 endpoint projection')
    return np.load(folder / 'evaluation.f32.npy', mmap_mode='r')[:255000], {
        'projection_complete_sha256': sha256(folder / 'complete.json'),
        'coordinate_sha256': receipt['sha256'], 'parent_fit_sha256': receipt['parent_fit_sha256']}


def score(root, endpoint):
    truth = root / 'validation/source-truth'
    receipt = json.loads((truth / 'complete.json').read_text())
    if receipt['status'] != 'complete' or receipt['final_test_queries_used']:
        raise ValueError('Invalid validation truth')
    arrays = {}
    for name in ['offsets.u64.npy', 'reference_indices.u32.npy', 'mass.f64.npy']:
        if sha256(truth / name) != receipt['files'][name]['sha256']:
            raise ValueError('Changed source truth')
        arrays[name] = np.load(truth / name)
    points, binding = load_endpoint(root, endpoint)
    out = root / 'validation/scores' / endpoint
    if (out / 'complete.json').exists():
        saved = json.loads((out / 'complete.json').read_text())
        if saved['binding'] != binding or saved['truth_sha256'] != sha256(truth / 'complete.json') or sha256(out / 'recall.f64.npy') != saved['recall_sha256']:
            raise ValueError('Changed completed score inputs or results')
        return saved
    out.mkdir(parents=True, exist_ok=False)
    if len(points) != 255000 or not np.isfinite(points).all():
        raise ValueError('Incomplete or nonfinite evaluation map')
    started = time.monotonic()
    per_query, ties = map_recall(points[:250000], points[250000:255000], arrays['offsets.u64.npy'],
                                 arrays['reference_indices.u32.npy'], arrays['mass.f64.npy'], receipt['k'])
    np.save(out / 'recall.f64.npy', per_query)
    metadata = query_metadata(root)
    groups, macros = {}, {}
    for field in ['field', 'decade', 'type']:
        labels = np.array([item[field] or 'unknown' for item in metadata])
        groups[field] = {}
        means = []
        for label in sorted(set(labels)):
            mask = labels == label
            mean = per_query[mask].mean(axis=0)
            groups[field][label] = {'rows': int(mask.sum()), 'recall': mean.tolist()}
            if int(mask.sum()) >= 20:
                means.append(mean)
        macros[field] = {'minimum_group_rows': 20, 'groups': len(means), 'mean_recall': np.mean(means, axis=0).tolist()}
    result = {'schema': 'openalex-validation-score-v1', 'status': 'complete', 'endpoint': endpoint, 'binding': binding,
              'truth_sha256': sha256(truth / 'complete.json'), 'query_metadata_sha256': sha256(root / 'validation/query-metadata.json'),
              'reference_rows': 250000, 'query_rows': 5000, 'source_k': receipt['k'], 'map_budgets': BUDGETS,
              'map_metric': 'Euclidean in original saved coordinates, float64 distance; no axis rescaling',
              'map_tie_policy': 'Complete boundary ties, expected inclusion under uniform tie-breaking; tolerance8*eps64*max(1,radius)',
              'recall': per_query.mean(axis=0).tolist(), 'boundary_ties': ties, 'cohort_groups': groups, 'cohort_macro': macros,
              'finite_rows': len(points), 'unique_reference_coordinates': len(np.unique(points[:250000], axis=0)),
              'wall_seconds': time.monotonic() - started, 'code_sha256': sha256(Path(__file__)),
              'recall_sha256': sha256(out / 'recall.f64.npy'), 'final_test_queries_used': False,
              'limitation': 'Validation on 250K references, not full125M retrieval; one fitted seed per arm'}
    write_json(out / 'complete.json', result)
    print(json.dumps({k: result[k] for k in ['endpoint', 'recall', 'cohort_macro', 'boundary_ties', 'wall_seconds']}), flush=True)
    return result


def compare(root, endpoints, name):
    if len(endpoints) < 2 or len(set(endpoints)) != len(endpoints):
        raise ValueError('Provide at least two distinct endpoints')
    folder = root / 'validation/comparisons'
    folder.mkdir(exist_ok=True)
    output = folder / f'{name}.json'
    if output.exists():
        raise ValueError('Comparison exists; preserve original result')
    receipts = [score(root, endpoint) for endpoint in endpoints]
    data = np.stack([np.load(root / 'validation/scores' / endpoint / 'recall.f64.npy') for endpoint in endpoints], axis=1)
    rng = np.random.default_rng(2026101501)
    boot = np.empty((10000, len(endpoints), len(BUDGETS)))
    for start in range(0, len(boot), 100):
        draw = rng.integers(0, len(data), size=(100, len(data)))
        boot[start:start + 100] = data[draw].mean(axis=1)
    pairs = list(combinations(range(len(endpoints)), 2))
    contrasts = len(pairs) * len(BUDGETS)
    intervals = []
    for i, j in pairs:
        delta = data[:, j] - data[:, i]
        sampled = boot[:, j] - boot[:, i]
        for b, budget in enumerate(BUDGETS):
            intervals.append({'from': endpoints[i], 'to': endpoints[j], 'budget': budget,
                              'delta': float(delta[:, b].mean()),
                              'paired_ci95': np.quantile(sampled[:, b], [.025, .975]).tolist(),
                              'bonferroni_family95_ci': np.quantile(sampled[:, b], [.025 / contrasts, 1 - .025 / contrasts]).tolist()})
    result = {'schema': 'openalex-validation-comparison-v1', 'status': 'complete', 'endpoints': endpoints,
              'budgets': BUDGETS, 'scores': {r['endpoint']: r['recall'] for r in receipts},
              'cohort_macro': {r['endpoint']: r['cohort_macro'] for r in receipts},
              'source_k': 15, 'reference_rows': 250000, 'validation_queries': 5000, 'final_test_queries_used': False,
              'uncertainty': '10000 paired query bootstrap replicates, seed2026101501; conditional on fitted weights, not training-seed uncertainty',
              'family_contrasts': contrasts, 'contrasts': intervals,
              'input_score_sha256': {e: sha256(root / 'validation/scores' / e / 'complete.json') for e in endpoints},
              'limitations': ['Provider fit membership unknown', '2D/3D navigation comparison does not isolate algorithm change',
                              'Reference set250K, not full125M; validation is reused for sampling selection']}
    write_json(output, result)
    print(json.dumps(result), flush=True)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--endpoints', nargs='+', required=True)
    p.add_argument('--compare-name')
    a = p.parse_args()
    if a.compare_name:
        compare(a.root, a.endpoints, a.compare_name)
    else:
        for endpoint in a.endpoints:
            score(a.root, endpoint)
