"""Audit one completed large-anchor snapshot without altering its outputs."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
FROZEN = C / 'priority-code-v1'
sys.path.insert(0, str(FROZEN))
from common import ROOT, sha256, write_json
from campaign_density_score import truth_arrays, exhaustive_witnesses


def read(path):
    return json.loads(path.read_text())


def require_hash(path, expected):
    if sha256(path) != expected:
        raise ValueError('Changed input: ' + str(path))


def scalar_mode(similarity, nearest, anchors, bandwidth):
    positions = anchors[nearest].astype(np.float64)
    weight = np.exp((similarity.astype(np.float64) - float(similarity[0])) / .05)
    weight /= weight.sum()
    density = np.array([sum(weight[i] * np.exp(-np.dot(positions[i]-point, positions[i]-point)
                         / (2*bandwidth*bandwidth)) for i in range(len(weight))) for point in positions])
    center = positions[density.argmax()].copy()
    for _ in range(3):
        local = np.array([weight[i] * np.exp(-np.dot(point-center, point-center)
                          / (2*bandwidth*bandwidth)) for i, point in enumerate(positions)])
        center = sum(local[i] * point for i, point in enumerate(positions)) / local.sum()
    return center.astype(np.float32)


def run(dimension, iterations):
    started = time.monotonic()
    study = C / 'large-tsne-2m-v1'
    snapshot = study / f'fits/p100-{dimension}d-s0/i{iterations:05d}'
    output = study / f'audits/p100-{dimension}d-s0-i{iterations:05d}.json'
    if output.exists():
        raise FileExistsError(output)
    if iterations not in [750, 1250, 2250] or dimension not in [2, 3]:
        raise ValueError('Unregistered snapshot')
    fit = read(snapshot / 'complete.json')
    placed = read(snapshot / 'placed/complete.json')
    complete = read(snapshot / 'scoring-complete.json')
    if any(x['status'] != 'complete' or x['final_test_queries_used'] for x in [fit, placed, complete]):
        raise ValueError('Unqualified endpoint')
    require_hash(study / 'contract.json', fit['large_contract_sha256'])
    require_hash(study / 'graph/complete.json', fit['graph_sha256'])
    require_hash(study / 'fit-window.json', fit['window_sha256'])
    require_hash(FROZEN / 'campaign_large_tsne.py', fit['worker_sha256'])
    require_hash(snapshot / 'complete.json', placed['fit_receipt_sha256'])
    require_hash(study / 'placement-search/complete.json', placed['search_receipt_sha256'])
    require_hash(snapshot / 'anchors.f32.npy', fit['coordinate_sha256'])
    require_hash(snapshot / 'placed/evaluation-density.f32.npy', placed['coordinate_sha256'])
    metadata_path = ROOT / 'validation/query-metadata.json'
    require_hash(metadata_path, 'b6ddeafa525fbe8cedd64165d572d11f4ed606dd2de56147383d94d64cf030a4')
    metadata = read(metadata_path)
    np.testing.assert_array_equal([r['store_row'] for r in metadata], np.arange(250000, 255000))
    np.testing.assert_array_equal([r['row'] for r in metadata], np.load(C / 'density-2m-v1/query_source_rows.u32.npy'))
    anchors = np.load(snapshot / 'anchors.f32.npy')
    points = np.load(snapshot / 'placed/evaluation-density.f32.npy', mmap_mode='r')
    if anchors.shape != (2000000, dimension) or points.shape != (2005000, dimension):
        raise ValueError('Unexpected anchor/evaluation roles')
    if not np.isfinite(anchors).all() or not np.isfinite(points).all():
        raise ValueError('Nonfinite coordinates')
    positions = anchors.astype(np.float64)
    spacing = cKDTree(positions).query(positions, k=2, workers=4)[0][:, 1]
    np.testing.assert_equal(2 * float(np.median(spacing)), placed['bandwidth'])
    nearest = np.load(study / 'placement-search/nearest.u32.npy', mmap_mode='r')
    similarity = np.load(study / 'placement-search/cosine.f32.npy', mmap_mode='r')
    witness_rows = [0, 1, 271, 1999999, 2000000, 2004999]
    for row in witness_rows:
        np.testing.assert_allclose(points[row], scalar_mode(similarity[row], nearest[row], anchors, placed['bandwidth']),
                                   rtol=1e-7, atol=1e-7)
    panels = {}
    for panel in ['original250k', 'density2m']:
        directory = snapshot / panel
        score = read(directory / 'score.json')
        require_hash(directory / 'score.json', complete[f'{panel}_score_sha256'])
        require_hash(directory / 'recall.f64.npy', score['recall_sha256'])
        if score['binding']['placement_receipt_sha256'] != sha256(snapshot / 'placed/complete.json'):
            raise ValueError('Score belongs to a different placement')
        values = np.load(directory / 'recall.f64.npy')
        np.testing.assert_allclose(values.mean(axis=0), score['recall'], rtol=0, atol=1e-14)
        n = score['references']
        if panel == 'original250k':
            stored = np.load(directory / 'evaluation.f32.npy')
            require_hash(directory / 'evaluation.f32.npy', score['binding']['coordinates_sha256'])
            np.testing.assert_array_equal(stored[:250000], points[:250000])
            np.testing.assert_array_equal(stored[250000:], points[2000000:])
            truth_path = ROOT / 'validation/source-truth'
            small = C / f'tsne/p100-{dimension}d-s0/i{iterations:05d}/mode30_tau005_nojitter'
        else:
            truth_path = C / 'density-2m-v1/source-truth'
            small = C / f'density-2m-v1/maps/tsne-p100-{dimension}d-s0-i{iterations}-mode'
        truth = truth_arrays(truth_path, nested=panel == 'density2m')
        require_hash(truth_path / 'complete.json', score['truth_sha256'])
        witnesses = exhaustive_witnesses(points[:n], points[2000000:], *truth, values, score['budgets'])
        if witnesses['query_indices'] != score['exhaustive_witnesses']['query_indices']:
            raise ValueError('Witness query set changed')
        for field in ['field', 'decade', 'type']:
            labels = np.array([row[field] or 'unknown' for row in metadata])
            groups = [values[labels == label].mean(axis=0) for label in np.unique(labels)
                      if np.count_nonzero(labels == label) >= 20]
            np.testing.assert_allclose(np.mean(groups, axis=0), score['cohort_macro'][field], rtol=0, atol=1e-14)
        control = read(small / 'score.json')
        if control['truth_sha256'] != score['truth_sha256'] or control['budgets'] != score['budgets']:
            raise ValueError('Unmatched smaller-support control')
        require_hash(small / 'recall.f64.npy', control['recall_sha256'])
        baseline = np.load(small / 'recall.f64.npy')
        panels[panel] = {'status': 'passed', 'score_sha256': sha256(directory / 'score.json'),
            'recall_sha256': score['recall_sha256'], 'budgets': score['budgets'], 'recall': score['recall'],
            'matched_small_support_score_sha256': sha256(small / 'score.json'),
            'small_support_recall': baseline.mean(axis=0).tolist(),
            'difference_from_small_support': (values-baseline).mean(axis=0).tolist(),
            'exhaustive_witnesses_replayed': witnesses, 'cohort_macros_recomputed': True,
            'unique_reference_positions': score['unique_reference_positions']}
    write_json(output, {'status': 'passed', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'dimension': dimension, 'iterations': iterations, 'panels': panels,
        'fit_receipt_sha256': sha256(snapshot / 'complete.json'),
        'placement_receipt_sha256': sha256(snapshot / 'placed/complete.json'),
        'scoring_complete_sha256': sha256(snapshot / 'scoring-complete.json'),
        'worker_sha256': sha256(Path(__file__)), 'scalar_placement_witness_rows': witness_rows,
        'full_anchor_median_spacing_replayed': True, 'original_query_offset_identity': 'passed',
        'seconds': time.monotonic()-started, 'final_test_queries_used': False,
        'interpretation': 'Descriptive support-size comparison; fixed perplexity changes physical neighborhood scale; one fitted seed'})
    print(json.dumps({'audit': str(output), 'seconds': time.monotonic()-started, 'panels': panels}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dimension', type=int, required=True)
    parser.add_argument('--iterations', type=int, required=True)
    args = parser.parse_args()
    run(args.dimension, args.iterations)
