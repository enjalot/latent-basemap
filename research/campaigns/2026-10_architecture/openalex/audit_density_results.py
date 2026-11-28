"""Read-only replay of completed dense-panel scores; write a separate audit."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np

from common import ROOT, sha256, write_json
from campaign_density_current import old_state as native_old_state
from campaign_density_score import old_state as tsne_old_state


C = ROOT / 'research/fidelity-20261017'
PANEL = C / 'density-2m-v1'


def read(path):
    return json.loads(path.read_text())


def require_hash(path, expected):
    observed = sha256(path)
    if observed != expected:
        raise ValueError(f'Changed input: {path}')
    return observed


def run(destination):
    started = time.monotonic()
    if destination.exists():
        raise FileExistsError(destination)
    contract = read(PANEL / 'contract.json')
    panel_sha = sha256(PANEL / 'contract.json')
    for name, digest in contract['prepared_files'].items():
        require_hash(PANEL / name, digest)
    queries = np.load(PANEL / 'query_store_rows.u32.npy')
    np.testing.assert_array_equal(queries, np.arange(250000, 255000))
    metadata_path = ROOT / 'validation/query-metadata.json'
    metadata_sha = require_hash(metadata_path, 'b6ddeafa525fbe8cedd64165d572d11f4ed606dd2de56147383d94d64cf030a4')
    metadata = read(metadata_path)
    np.testing.assert_array_equal([x['store_row'] for x in metadata], queries)
    np.testing.assert_array_equal([x['row'] for x in metadata], np.load(PANEL / 'query_source_rows.u32.npy'))
    truth_path = PANEL / 'source-truth/complete.json'
    truth = read(truth_path)
    if truth['status'] != 'complete' or truth['final_test_queries_used'] or truth['panel_contract_sha256'] != panel_sha:
        raise ValueError('Unqualified truth')
    for name, digest in truth['files'].items():
        require_hash(truth_path.parent / name, digest)
    offsets = np.load(truth_path.parent / 'offsets.u64.npy')
    ids = np.load(truth_path.parent / 'reference_indices.u32.npy')
    mass = np.load(truth_path.parent / 'mass.f64.npy')
    np.testing.assert_allclose(np.add.reduceat(mass, offsets[:-1].astype(int)), 15, rtol=0, atol=1e-12)
    expected_native = ['provider', '2m-constant-2d-300000', '2m-constant-3d-300000']
    expected_tsne = [x for x in contract['endpoints'] if x.startswith('tsne-')]
    if len(expected_tsne) != 12:
        raise ValueError('Changed expected t-SNE set')
    inputs = [(C / 'density-300k-v1/maps' / name, native_old_state) for name in expected_native]
    inputs += [(PANEL / 'maps' / name, tsne_old_state) for name in expected_tsne]
    for directory, _ in inputs:
        if not (directory / 'score.json').exists():
            raise FileNotFoundError(directory / 'score.json')
    results = {}
    for directory, old_state in inputs:
        score = read(directory / 'score.json')
        receipt = read(directory / 'complete.json')
        if score['status'] != 'complete' or receipt['status'] != 'complete' or score['final_test_queries_used'] or receipt['final_test_queries_used']:
            raise ValueError('Unqualified score')
        if receipt['panel_contract_sha256'] != panel_sha or score['truth_sha256'] != sha256(truth_path):
            raise ValueError('Mismatched panel/truth')
        require_hash(directory / 'complete.json', score['map_receipt_sha256'])
        require_hash(directory / 'coordinates.f32.npy', receipt['coordinate_sha256'])
        require_hash(directory / 'recall.f64.npy', score['recall_sha256'])
        points = np.load(directory / 'coordinates.f32.npy', mmap_mode='r')
        values = np.load(directory / 'recall.f64.npy')
        if points.shape != (2005000, score['dimension']) or values.shape != (5000, 4):
            raise ValueError('Unexpected shapes')
        if not np.isfinite(points).all() or not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1):
            raise ValueError('Invalid values')
        if score['budgets'] != [15, 250, 2000, 16000] or np.any(np.diff(values, axis=1) < -1e-14):
            raise ValueError('Changed budget / nonmonotonic recall')
        np.testing.assert_allclose(values.mean(axis=0), score['recall'], rtol=0, atol=1e-14)
        for field in ['field', 'decade', 'type']:
            labels = np.array([x[field] or 'unknown' for x in metadata])
            groups = [values[labels == label].mean(axis=0) for label in np.unique(labels) if np.count_nonzero(labels == label) >= 20]
            np.testing.assert_allclose(np.mean(groups, axis=0), score['cohort_macro'][field], rtol=0, atol=1e-14)
        old_points, old_values, old_budgets, _ = old_state(directory.name)
        np.testing.assert_array_equal(points[:250000], old_points[:250000])
        np.testing.assert_array_equal(points[2000000:], old_points[250000:])
        columns = [old_budgets.index(k) for k in [15, 250, 2000]]
        np.testing.assert_allclose(old_values[:, columns].mean(axis=0), score['original_250k_prefix']['recall'], rtol=0, atol=1e-14)
        if not score['original_250k_prefix']['all_per_query_scores_reproduced_exactly']:
            raise ValueError('Original prefix replay failed')
        witnesses = score['exhaustive_witnesses']
        if witnesses['status'] != 'passed' or not set([0, 1, 271, 4999]).issubset(witnesses['query_indices']):
            raise ValueError('Missing exhaustive witnesses')
        reference = np.asarray(points[:2000000], dtype=np.float64)
        for qi in witnesses['query_indices']:
            distance = np.linalg.norm(reference - points[2000000 + qi].astype(np.float64), axis=1)
            ordered = np.sort(distance)
            a, b = int(offsets[qi]), int(offsets[qi + 1])
            for j, budget in enumerate(score['budgets']):
                radius = ordered[budget - 1]
                tolerance = 8 * np.finfo(np.float64).eps * max(1, radius)
                inside = distance <= radius - tolerance
                boundary = (distance > radius - tolerance) & (distance <= radius + tolerance)
                fraction = (budget - int(inside.sum())) / int(boundary.sum())
                credits = inside[ids[a:b]].astype(float) + boundary[ids[a:b]] * fraction
                np.testing.assert_allclose(np.dot(credits, mass[a:b]) / 15, values[qi, j], rtol=0, atol=1e-14)
        results[directory.name] = {
            'status': 'passed', 'score_path': str(directory / 'score.json'),
            'score_sha256': sha256(directory / 'score.json'),
            'map_receipt_sha256': score['map_receipt_sha256'],
            'coordinates_sha256': receipt['coordinate_sha256'], 'recall_sha256': score['recall_sha256'],
            'recall': score['recall'], 'original_250k_recall': score['original_250k_prefix']['recall'],
            'cohort_macros_recomputed': True, 'original_coordinates_identical': True,
            'exhaustive_witnesses_replayed': witnesses['query_indices'],
            'fractional_credit_witnesses_replayed': witnesses['fractional_credit_query_indices'],
        }
        print(json.dumps({'audited': directory.name, 'recall': score['recall']}), flush=True)
    write_json(destination, {
        'status': 'passed', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'seconds': time.monotonic() - started, 'worker_sha256': sha256(Path(__file__)),
        'source_truth_sha256': sha256(truth_path), 'panel_contract_sha256': panel_sha,
        'metadata_sha256': metadata_sha, 'endpoints': results,
        'scope': '15 completed maps; original19-endpoint density plan remains incomplete because other projections are deferred',
        'interpretation': 'Descriptive stress test on reused development queries; no newly added inferential or promotion claim',
        'final_test_queries_used': False,
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)
