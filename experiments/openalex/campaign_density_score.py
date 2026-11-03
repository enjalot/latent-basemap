"""Score the nested2M reference panel, preserving the original query placements."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import signal
import time
import numpy as np

from common import ROOT, disk_guard, sha256, write_json
from campaign_density import CAMPAIGN, PANEL, check_time, interrupt, load_panel
from local_placement_probe import BUDGETS as OLD_BUDGETS, mode_place
from score_validation import load_endpoint, map_recall, query_metadata


def exhaustive_witnesses(reference, queries, offsets, ids, mass, values, budgets, k=15):
    """Independently sort every reference distance for fixed and fractional cases."""
    reference = np.asarray(reference, dtype=np.float64)
    fractional = np.flatnonzero(np.any(abs(values * k - np.rint(values * k)) > 1e-10, axis=1))
    chosen = sorted(set([q for q in [0, 1, 271, 4999] if q < len(queries)] + fractional[:4].tolist()))
    for qi in chosen:
        distance = np.linalg.norm(reference - np.asarray(queries[qi], dtype=np.float64), axis=1)
        ordered = np.sort(distance)
        a, b = int(offsets[qi]), int(offsets[qi + 1])
        for j, budget in enumerate(budgets):
            radius = ordered[budget - 1]
            eps = 8 * np.finfo(np.float64).eps * max(1, radius)
            inside = distance <= radius - eps
            boundary = (distance > radius - eps) & (distance <= radius + eps)
            credit = (budget - inside.sum()) / boundary.sum()
            inclusion = inside[ids[a:b]].astype(float) + boundary[ids[a:b]] * credit
            np.testing.assert_allclose(values[qi, j], np.dot(mass[a:b], inclusion) / k, atol=1e-14, rtol=0)
    return {'status': 'passed', 'references': len(reference), 'query_indices': chosen,
            'budgets': budgets, 'fractional_credit_query_indices': fractional[:4].tolist()}


def tsne_parent(endpoint):
    match = re.fullmatch(r'tsne-p(30|100)-(2|3)d-s0-i(750|1250|2250)-mode', endpoint)
    if not match:
        raise ValueError('Unregistered t-SNE endpoint')
    perplexity, dimension, iteration = map(int, match.groups())
    return CAMPAIGN / f'tsne/p{perplexity}-{dimension}d-s0/i{iteration:05d}'


def old_state(endpoint):
    """Verified coordinates and previously recorded per-query development scores."""
    if endpoint.startswith('tsne-') or endpoint.startswith('2m-'):
        if endpoint.startswith('tsne-'):
            directory = tsne_parent(endpoint) / 'mode30_tau005_nojitter'
        else:
            dimension = int(re.fullmatch(r'2m-constant-(2|3)d-1000000', endpoint).group(1))
            directory = CAMPAIGN / f'dose/constant-{dimension}d/u1000000'
        score = json.loads((directory / 'score.json').read_text())
        if score['status'] != 'complete' or score['final_test_queries_used']:
            raise ValueError('Unqualified original-panel score')
        path = directory / 'evaluation.f32.npy'
        if endpoint.startswith('tsne-'):
            expected = score['binding']['coordinates_sha256']
        else:
            expected = json.loads((directory / 'complete.json').read_text())['files']['evaluation.f32.npy']
        if sha256(path) != expected or sha256(directory / 'recall.f64.npy') != score['recall_sha256']:
            raise ValueError('Changed original projection or recall')
        return np.load(path), np.load(directory / 'recall.f64.npy'), score['budgets'], score
    points, binding = load_endpoint(ROOT, endpoint)
    if endpoint.startswith('uniform-12000000'):
        directory = ROOT / 'validation/local-fidelity-closeout-20261017'
        key = endpoint
    else:
        directory = ROOT / 'research/local-fidelity-v1/placement'
        key = endpoint + '-direct'
    receipt = json.loads((directory / 'complete.json').read_text())
    result = receipt['results'][key]
    path = directory / f'{key}-recall.f64.npy'
    if sha256(path) != result['recall_sha256']:
        raise ValueError('Changed original-panel per-query recall')
    return points, np.load(path), OLD_BUDGETS, {'binding': binding, 'receipt_sha256': sha256(directory / 'complete.json')}


def place(endpoint):
    snapshot = tsne_parent(endpoint)
    parent = json.loads((snapshot / 'complete.json').read_text())
    path = snapshot / 'anchors.f32.npy'
    if parent['status'] != 'complete' or sha256(path) != parent['coordinate_sha256']:
        raise ValueError('Unqualified t-SNE layout')
    search = PANEL / 'anchor-search'
    receipt = json.loads((search / 'complete.json').read_text())
    if receipt['status'] != 'complete' or receipt['panel_contract_sha256'] != sha256(PANEL / 'contract.json'):
        raise ValueError('Unqualified density-panel search')
    for name, digest in receipt['files'].items():
        if sha256(search / name) != digest:
            raise ValueError('Changed density-panel search')
    anchors = np.load(path)
    old, _, _, old_score = old_state(endpoint)
    bandwidth = old_score['binding']['bandwidth']
    nearest = np.load(search / 'nearest.u32.npy', mmap_mode='r')
    similarity = np.load(search / 'cosine.f32.npy', mmap_mode='r')
    out = PANEL / 'maps' / endpoint
    out.mkdir(parents=True, exist_ok=False)
    n = 2000000
    points = np.lib.format.open_memmap(out / 'coordinates.f32.npy', mode='w+', dtype='<f4', shape=(n + 5000, anchors.shape[1]))
    points[:] = np.nan
    points[:250000], points[n:] = old[:250000], old[250000:]
    started = time.monotonic()
    for begin in range(250000, n, 512):
        check_time()
        end = min(begin + 512, n)
        points[begin:end] = mode_place(similarity[begin:end], nearest[begin:end], anchors, bandwidth)
        if begin % 32768 < 512:
            disk_guard(ROOT)
            write_json(out / 'placement-progress.json', {'status': 'placing', 'completed_added_rows': end - 250000,
                'total_added_rows': n - 250000, 'seconds': time.monotonic() - started})
    if not np.isfinite(points).all():
        raise ValueError('Incomplete placed points')
    np.testing.assert_array_equal(points[:250000], old[:250000])
    np.testing.assert_array_equal(points[n:], old[250000:])
    points.flush()
    write_json(out / 'complete.json', {'status': 'complete', 'endpoint': endpoint,
        'dimension': anchors.shape[1], 'references': n, 'queries': 5000,
        'panel_contract_sha256': sha256(PANEL / 'contract.json'),
        'coordinate_sha256': sha256(out / 'coordinates.f32.npy'),
        'binding': {'fit_receipt_sha256': sha256(snapshot / 'complete.json'),
            'search_receipt_sha256': sha256(search / 'complete.json'), 'bandwidth': bandwidth,
            'parent_score_sha256': sha256(snapshot / 'mode30_tau005_nojitter/score.json'),
            'rule': 'mode30_tau005_nojitter'},
        'seconds': time.monotonic() - started, 'code_sha256': sha256(Path(__file__)),
        'original_reference_and_query_coordinates_reproduced_exactly': True, 'final_test_queries_used': False})


def truth_arrays(directory, nested=False):
    receipt = json.loads((directory / 'complete.json').read_text())
    if receipt['status'] != 'complete' or receipt['final_test_queries_used']:
        raise ValueError('Unqualified development truth')
    if nested and receipt['panel_contract_sha256'] != sha256(PANEL / 'contract.json'):
        raise ValueError('Mismatched density panel')
    arrays = []
    for name in ['offsets.u64.npy', 'reference_indices.u32.npy', 'mass.f64.npy']:
        digest = receipt['files'][name] if nested else receipt['files'][name]['sha256']
        if sha256(directory / name) != digest:
            raise ValueError('Changed source truth')
        arrays.append(np.load(directory / name))
    return arrays


def evaluate(endpoint, contract, truth, old_truth):
    directory = PANEL / 'maps' / endpoint
    receipt = json.loads((directory / 'complete.json').read_text())
    if receipt['status'] != 'complete' or receipt['final_test_queries_used']:
        raise ValueError('Unqualified density coordinates')
    if receipt['panel_contract_sha256'] != sha256(PANEL / 'contract.json'):
        raise ValueError('Mismatched coordinate population')
    path = directory / 'coordinates.f32.npy'
    if sha256(path) != receipt['coordinate_sha256']:
        raise ValueError('Changed density coordinates')
    points = np.load(path, mmap_mode='r')
    n = contract['references']
    if points.shape != (n + contract['queries'], receipt['dimension']) or not np.isfinite(points).all():
        raise ValueError('Invalid density map shape/values')
    old, old_values, old_budgets, old_receipt = old_state(endpoint)
    np.testing.assert_array_equal(points[:250000], old[:250000])
    np.testing.assert_array_equal(points[n:], old[250000:])
    started = time.monotonic()
    prefix_values, _ = map_recall(points[:250000], points[n:], *old_truth, 15, [15, 250, 2000])
    np.testing.assert_array_equal(prefix_values, old_values[:, [old_budgets.index(k) for k in [15, 250, 2000]]])
    budgets = contract['map_budgets']
    values, ties = map_recall(points[:n], points[n:], *truth, 15, budgets)
    witnesses = exhaustive_witnesses(points[:n], points[n:], *truth, values, budgets)
    metadata = query_metadata(ROOT)
    macros = {}
    for field in ['field', 'decade', 'type']:
        labels = np.array([item[field] or 'unknown' for item in metadata])
        groups = [values[labels == label].mean(axis=0) for label in np.unique(labels)
                  if np.count_nonzero(labels == label) >= 20]
        macros[field] = np.mean(groups, axis=0).tolist()
    np.save(directory / 'recall.f64.npy', values)
    write_json(directory / 'score.json', {'status': 'complete', 'endpoint': endpoint,
        'dimension': receipt['dimension'], 'budgets': budgets, 'source_k': 15,
        'references': n, 'queries': len(values), 'recall': values.mean(axis=0).tolist(),
        'cohort_macro': macros, 'boundary_ties': ties, 'exhaustive_witnesses': witnesses,
        'unique_reference_positions': len(np.unique(points[:n], axis=0)),
        'original_250k_prefix': {'budgets': [15, 250, 2000], 'recall': prefix_values.mean(axis=0).tolist(),
            'all_per_query_scores_reproduced_exactly': True},
        'truth_sha256': sha256(PANEL / 'source-truth/complete.json'),
        'map_receipt_sha256': sha256(directory / 'complete.json'),
        'recall_sha256': sha256(directory / 'recall.f64.npy'),
        'code_sha256': sha256(Path(__file__)), 'seconds': time.monotonic() - started,
        'scored_utc': datetime.now(timezone.utc).isoformat(), 'final_test_queries_used': False,
        'interpretation': 'Reference-density stress on the same development queries; not a new independent test or full125M recall'})
    print(json.dumps({'scored': endpoint, 'recall': values.mean(axis=0).tolist()}), flush=True)


def summary(contract, failures):
    results = {}
    for endpoint in contract['endpoints']:
        path = PANEL / 'maps' / endpoint / 'score.json'
        if path.exists():
            result = json.loads(path.read_text())
            results[endpoint] = {'recall': result['recall'], 'original_250k_prefix': result['original_250k_prefix'],
                'cohort_macro': result['cohort_macro'], 'score_sha256': sha256(path), 'score': str(path)}
    write_json(PANEL / 'summary.json', {'status': 'complete' if len(results) == len(contract['endpoints']) else 'running',
        'updated_utc': datetime.now(timezone.utc).isoformat(), 'results': results, 'failures': failures,
        'budgets': contract['map_budgets'], 'source_k': 15, 'references': 2000000, 'queries': 5000,
        'absolute_comparisons': [15, 250, 2000],
        'same_reference_fraction': [{'old_budget': 250, 'new_budget': 2000}, {'old_budget': 2000, 'new_budget': 16000}],
        'note': 'Source top15 is recomputed on all2M references; these are the same reused development queries',
        'final_test_queries_used': False})
    return len(results)


def run():
    contract, _, _ = load_panel()
    deadline = datetime.fromisoformat(contract['deadline_utc'].replace('Z', '+00:00')).timestamp()
    failures = {}
    def progress(state, **kw):
        write_json(PANEL / 'scoring-progress.json', {'status': state, 'pid': os.getpid(),
            'updated_utc': datetime.now(timezone.utc).isoformat(), 'failures': failures, **kw})
    while not (PANEL / 'source-truth/complete.json').exists():
        if time.time() >= deadline:
            progress('deadline_reached'); return
        progress('waiting_for_source_truth'); time.sleep(15)
    truth = truth_arrays(PANEL / 'source-truth', nested=True)
    old_truth = truth_arrays(ROOT / 'validation/source-truth')
    while time.time() < deadline:
        disk_guard(ROOT)
        for endpoint in contract['endpoints']:
            if endpoint in failures:
                continue
            folder = PANEL / 'maps' / endpoint
            if (folder / 'score.json').exists():
                continue
            try:
                if endpoint.startswith('tsne-') and not (folder / 'complete.json').exists():
                    if not (PANEL / 'anchor-search/complete.json').exists():
                        continue
                    if not (tsne_parent(endpoint) / 'mode30_tau005_nojitter/score.json').exists():
                        continue
                    progress('placing', endpoint=endpoint)
                    place(endpoint)
                if (folder / 'complete.json').exists():
                    if endpoint.startswith('2m-'):
                        dimension = endpoint.split('-')[2]
                        if not (CAMPAIGN / f'dose/constant-{dimension}/u1000000/score.json').exists():
                            continue
                    progress('scoring', endpoint=endpoint)
                    evaluate(endpoint, contract, truth, old_truth)
            except Exception as exc:
                failures[endpoint] = repr(exc)
                progress('endpoint_failed', endpoint=endpoint)
                print(json.dumps({'failed': endpoint, 'error': repr(exc)}), flush=True)
        completed = summary(contract, failures)
        if completed == len(contract['endpoints']):
            progress('complete', scored_endpoints=completed); return
        if completed + len(failures) == len(contract['endpoints']):
            progress('incomplete', scored_endpoints=completed); return
        progress('watching', scored_endpoints=completed)
        time.sleep(10)
    progress('deadline_reached', scored_endpoints=summary(contract, failures))


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, interrupt); signal.signal(signal.SIGINT, interrupt)
    run()
