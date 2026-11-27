"""Score2M-anchor layouts on the two registered development reference panels."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import time
import numpy as np
from scipy.spatial import cKDTree
from common import ROOT, disk_guard, sha256, write_json
from prepare_large_tsne import CAMPAIGN, STUDY
from campaign_score import evaluate as original_evaluate
from campaign_density_score import exhaustive_witnesses, truth_arrays
from local_placement_probe import mode_place
from score_validation import map_recall, query_metadata

PANEL = CAMPAIGN / 'density-2m-v1'


def original_panel_points(points, reference_rows=2000000, prefix_rows=250000):
    if prefix_rows > reference_rows or len(points) <= reference_rows:
        raise ValueError('Invalid nested panel split')
    return np.concatenate([points[:prefix_rows], points[reference_rows:]])


def check_time():
    disk_guard(ROOT)
    if time.time() >= datetime(2026, 10, 18, 0, 25, 27, tzinfo=timezone.utc).timestamp():
        raise TimeoutError('Campaign deadline')


def load_search():
    plan = json.loads((STUDY / 'contract.json').read_text())
    search = STUDY / 'placement-search'
    receipt = json.loads((search / 'complete.json').read_text())
    if (receipt['status'] != 'complete' or receipt['large_contract_sha256'] != sha256(STUDY / 'contract.json')
        or receipt['panel_contract_sha256'] != sha256(PANEL / 'contract.json')
        or plan['density_panel_contract_sha256'] != sha256(PANEL / 'contract.json')):
        raise ValueError('Changed placement population')
    for name, digest in receipt['files'].items():
        if sha256(search / name) != digest:
            raise ValueError('Changed placement search')
    nearest = np.load(search / 'nearest.u32.npy', mmap_mode='r')
    similarity = np.load(search / 'cosine.f32.npy', mmap_mode='r')
    if nearest.shape != (2005000, 30) or similarity.shape != nearest.shape:
        raise ValueError('Unexpected placement population shape')
    return nearest, similarity, sha256(search / 'complete.json')


def place(snapshot, nearest, similarity, search_hash):
    receipt = json.loads((snapshot / 'complete.json').read_text())
    path = snapshot / 'anchors.f32.npy'
    if (receipt['status'] != 'complete' or sha256(path) != receipt['coordinate_sha256']
        or receipt['large_contract_sha256'] != sha256(STUDY / 'contract.json')):
        raise ValueError('Unqualified large layout')
    anchors = np.load(path)
    if anchors.shape != (2000000, receipt['dimension']) or not np.isfinite(anchors).all():
        raise ValueError('Invalid anchor shape or positions')
    started = time.monotonic()
    out = snapshot / 'placed'
    out.mkdir(exist_ok=False)
    spacing = cKDTree(anchors.astype(np.float64)).query(anchors.astype(np.float64), k=2, workers=4)[0][:, 1]
    bandwidth = 2 * float(np.median(spacing))
    if not np.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError('Collapsed anchor spacing')
    points = np.lib.format.open_memmap(out / 'evaluation-density.f32.npy', mode='w+', dtype='<f4',
        shape=(len(nearest), anchors.shape[1]))
    points[:] = np.nan
    for begin in range(0, len(points), 512):
        check_time(); end = min(begin + 512, len(points))
        points[begin:end] = mode_place(similarity[begin:end], nearest[begin:end], anchors, bandwidth)
        if begin % 32768 < 512:
            write_json(out / 'progress.json', {'status': 'placing', 'rows': end, 'total': len(points),
                'seconds': time.monotonic() - started})
    if not np.isfinite(points).all():
        raise ValueError('Incomplete placed map')
    points.flush()
    write_json(out / 'complete.json', {'status': 'complete', 'dimension': receipt['dimension'],
        'iterations': receipt['completed_iterations'], 'anchor_rows': len(anchors),
        'references': 2000000, 'queries': 5000, 'rule': 'mode30_tau005_nojitter', 'bandwidth': bandwidth,
        'fit_receipt_sha256': sha256(snapshot / 'complete.json'), 'search_receipt_sha256': search_hash,
        'coordinate_sha256': sha256(out / 'evaluation-density.f32.npy'),
        'panel_contract_sha256': sha256(PANEL / 'contract.json'), 'seconds': time.monotonic() - started,
        'code_sha256': sha256(Path(__file__)), 'final_test_queries_used': False})


def score(snapshot, truth):
    placed = snapshot / 'placed'
    receipt = json.loads((placed / 'complete.json').read_text())
    path = placed / 'evaluation-density.f32.npy'
    if receipt['status'] != 'complete' or sha256(path) != receipt['coordinate_sha256']:
        raise ValueError('Changed placed map')
    points = np.load(path, mmap_mode='r')
    if points.shape != (2005000, receipt['dimension']) or not np.isfinite(points).all():
        raise ValueError('Invalid evaluation coordinates')
    binding = {'type': 'large-anchor-tsne', 'dimension': receipt['dimension'], 'perplexity': 100,
        'seed': 0, 'iterations': receipt['iterations'], 'anchor_rows': 2000000,
        'placement_receipt_sha256': sha256(placed / 'complete.json')}
    original = snapshot / 'original250k'
    if not (original / 'score.json').exists():
        original.mkdir(exist_ok=True)
        # The placement file stores2M references, then5K queries. Never use rows250K:255K as queries.
        old_points = original_panel_points(points)
        np.save(original / 'evaluation.f32.npy', old_points)
        original_evaluate(old_points, original, {**binding,
            'coordinates_sha256': sha256(original / 'evaluation.f32.npy')})
    density = snapshot / 'density2m'
    if not (density / 'score.json').exists():
        density.mkdir(exist_ok=True)
        started = time.monotonic()
        budgets = [15, 250, 2000, 16000]
        values, ties = map_recall(points[:2000000], points[2000000:], *truth, 15, budgets)
        witnesses = exhaustive_witnesses(points[:2000000], points[2000000:], *truth, values, budgets)
        macros = {}
        metadata = query_metadata(ROOT)
        for field in ['field', 'decade', 'type']:
            labels = np.array([row[field] or 'unknown' for row in metadata])
            groups = [values[labels == label].mean(axis=0) for label in np.unique(labels)
                      if np.count_nonzero(labels == label) >= 20]
            macros[field] = np.mean(groups, axis=0).tolist()
        np.save(density / 'recall.f64.npy', values)
        write_json(density / 'score.json', {'status': 'complete', 'binding': binding,
            'budgets': budgets, 'source_k': 15, 'references': 2000000, 'queries': 5000,
            'recall': values.mean(axis=0).tolist(), 'cohort_macro': macros,
            'boundary_ties': ties, 'exhaustive_witnesses': witnesses,
            'unique_reference_positions': len(np.unique(points[:2000000], axis=0)),
            'truth_sha256': sha256(PANEL / 'source-truth/complete.json'),
            'recall_sha256': sha256(density / 'recall.f64.npy'),
            'seconds': time.monotonic() - started, 'scored_utc': datetime.now(timezone.utc).isoformat(),
            'final_test_queries_used': False,
            'interpretation': 'Same development queries; source neighbors recomputed on2M references; not full125M recall'})
    write_json(snapshot / 'scoring-complete.json', {'status': 'complete',
        'original250k_score_sha256': sha256(original / 'score.json'),
        'density2m_score_sha256': sha256(density / 'score.json'), 'final_test_queries_used': False})


def summary(failures, terminal=False):
    results = {}
    for path in sorted((STUDY / 'fits').glob('*/i*/scoring-complete.json')):
        snapshot = path.parent
        row = {}
        for panel_name in ['original250k', 'density2m']:
            result = json.loads((snapshot / panel_name / 'score.json').read_text())
            dimension, iteration = result['binding']['dimension'], result['binding']['iterations']
            control = (CAMPAIGN / f'tsne/p100-{dimension}d-s0/i{iteration:05d}/mode30_tau005_nojitter'
                if panel_name == 'original250k' else PANEL / f'maps/tsne-p100-{dimension}d-s0-i{iteration}-mode')
            compared = None
            if (control / 'score.json').exists():
                small = json.loads((control / 'score.json').read_text())
                if small['truth_sha256'] != result['truth_sha256'] or small['budgets'] != result['budgets']:
                    raise ValueError('Mismatched control measurement')
                compared = {'control_anchors': 291556, 'control_score_sha256': sha256(control / 'score.json'),
                    'control_recall': small['recall'],
                    'difference': (np.array(result['recall']) - small['recall']).tolist()}
            row[panel_name] = {'budgets': result['budgets'], 'recall': result['recall'],
                'cohort_macro': result['cohort_macro'], 'same_iterations_control': compared,
                'score': str(snapshot / panel_name / 'score.json')}
        results[f'{snapshot.parent.name}/{snapshot.name}'] = row
    state = 'complete' if len(results) == 6 and not failures else ('complete_available_snapshots' if terminal and not failures else 'incomplete' if terminal else 'running')
    write_json(STUDY / 'summary.json', {'status': state, 'results': results, 'failures': failures,
        'expected_snapshots': 6, 'available_scored_snapshots': len(results),
        'updated_utc': datetime.now(timezone.utc).isoformat(), 'final_test_queries_used': False,
        'interpretation': 'Descriptive fixed-seed support-size comparison; same reused development queries; physical neighborhood scale changes with support'})


def run():
    nearest, similarity, search_hash = load_search()
    truth = truth_arrays(PANEL / 'source-truth', nested=True)
    failures = {}
    while True:
        check_time()
        # Read terminal first so a newly written final snapshot cannot be missed on exit.
        terminal = (STUDY / 'fit-queue-terminal.json').exists()
        jobs = sorted((STUDY / 'fits').glob('*/i*/complete.json'))
        for path in jobs:
            snapshot = path.parent
            if (snapshot / 'scoring-complete.json').exists() or str(snapshot) in failures:
                continue
            try:
                if not (snapshot / 'placed/complete.json').exists():
                    place(snapshot, nearest, similarity, search_hash)
                score(snapshot, truth)
            except Exception as exc:
                failures[str(snapshot)] = repr(exc)
                write_json(snapshot / 'scoring-error.json', {'status': 'failed', 'error': repr(exc)})
        summary(failures, terminal)
        write_json(STUDY / 'scoring-progress.json', {'status': 'finished' if terminal else 'watching',
            'pid': os.getpid(), 'failures': failures, 'updated_utc': datetime.now(timezone.utc).isoformat()})
        if terminal:
            return
        time.sleep(5)


if __name__ == '__main__':
    def interrupt(*args):
        raise InterruptedError('Scoring interrupted; partial artifacts retained')
    signal.signal(signal.SIGTERM, interrupt); signal.signal(signal.SIGINT, interrupt)
    run()
