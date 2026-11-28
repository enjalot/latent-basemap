"""CPU control: native300K anchor geometry with the shared2M-anchor mode lookup."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import resource
import signal
import time
import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from common import ROOT, disk_guard, sha256, write_json
from local_placement_probe import mode_place
from score_validation import map_recall, query_metadata
from campaign_density_score import exhaustive_witnesses, truth_arrays
from training_generalization_checks import qualifications

CAMPAIGN = ROOT / 'research/fidelity-20261017'
STUDY = CAMPAIGN / 'native-anchor-placement-2m-v1'
LARGE = CAMPAIGN / 'large-tsne-2m-v1'
PANEL = CAMPAIGN / 'density-2m-v1'
GENERALIZATION = CAMPAIGN / 'training-generalization-v1'
BUDGETS = {'original250k': [15, 30, 50, 100, 250, 500, 1000, 2000],
           'density2m': [15, 250, 2000, 16000]}


def read(path):
    return json.loads(path.read_text())


def now():
    return datetime.now(timezone.utc).isoformat()


def guard(stage, started=None, **detail):
    disk_guard(ROOT, additional=.5 * 2**30)
    available = int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines()
                         if x.startswith('MemAvailable:'))) * 1024
    if available < 16 * 2**30 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 > 8 * 2**30:
        raise MemoryError('Host admission limit')
    if time.time() >= datetime(2026, 10, 18, 0, 25, 27, tzinfo=timezone.utc).timestamp():
        raise TimeoutError('Campaign deadline')
    elapsed = None if started is None else time.monotonic() - started
    if elapsed is not None and elapsed > 1800:
        raise TimeoutError('CPU program elapsed cap')
    write_json(STUDY / 'progress.json', {'status': stage, 'pid': os.getpid(),
        'updated_utc': now(), 'active_seconds': elapsed, **detail})


def qualify():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('CPU-only environment required')
    plan = read(STUDY / 'contract.json')
    execution = read(STUDY / 'execution.json')
    if sha256(Path(__file__).with_name('manifest.json')) != execution['manifest_sha256']:
        raise ValueError('Changed execution manifest')
    for name, digest in read(Path(__file__).with_name('manifest.json')).items():
        if sha256(Path(__file__).with_name(name)) != digest:
            raise ValueError('Changed frozen code: ' + name)
    for path, digest in plan['input_sha256'].items():
        if sha256(Path(path)) != digest:
            raise ValueError('Changed bound input: ' + path)
    anchors = np.load(LARGE / 'anchor_store_rows.u32.npy')
    native_ids = np.load(ROOT / 'training/uniform-2000000/graph/store_rows.u32.npy')
    np.testing.assert_array_equal(anchors, native_ids)
    np.testing.assert_array_equal(anchors[:291556], np.load(ROOT / 'research/local-fidelity-v1/placement/anchor_store_rows.u32.npy'))
    refs = np.load(PANEL / 'reference_store_rows.u32.npy')
    queries = np.load(PANEL / 'query_store_rows.u32.npy')
    if len(anchors) != 2000000 or len(refs) != 2000000:
        raise ValueError('Unexpected support size')
    np.testing.assert_array_equal(refs[:250000], np.arange(250000))
    np.testing.assert_array_equal(queries, np.arange(250000, 255000))
    if np.intersect1d(anchors, refs).size or np.intersect1d(anchors, queries).size:
        raise ValueError('Evaluation/anchor overlap')
    metadata = query_metadata(ROOT)
    np.testing.assert_array_equal([x['store_row'] for x in metadata], queries)
    np.testing.assert_array_equal([x['row'] for x in metadata], np.load(PANEL / 'query_source_rows.u32.npy'))
    if read(GENERALIZATION / 'result-audit.json')['status'] != 'passed':
        raise ValueError('Unqualified native anchor projection')
    for dimension in [2, 3]:
        endpoint = read(GENERALIZATION / f'native-{dimension}d-complete.json')
        if endpoint['model_sha256'] != plan['models'][str(dimension)]['model_sha256']:
            raise ValueError('Wrong native anchor model')
        values = np.load(GENERALIZATION / f'native-{dimension}d-training.f32.npy', mmap_mode='r')
        if values.shape != (2000000, dimension) or not np.isfinite(values).all():
            raise ValueError('Invalid anchor coordinates')
    return plan, metadata


def scalar_mode(similarity, nearest, coordinates, h):
    y = coordinates[nearest].astype(np.float64)
    w = np.exp((similarity.astype(np.float64) - float(similarity[0])) / .05)
    w /= w.sum()
    density = np.array([sum(w[i] * np.exp(-np.dot(y[i]-z, y[i]-z)/(2*h*h))
                            for i in range(len(y))) for z in y])
    center = y[density.argmax()].copy()
    for _ in range(3):
        weights = np.array([w[i] * np.exp(-np.dot(z-center, z-center)/(2*h*h))
                            for i, z in enumerate(y)])
        center = sum(weights[i] * z for i, z in enumerate(y)) / weights.sum()
    return center.astype(np.float32)


def preflight():
    started = time.monotonic()
    guard('qualifying_preflight', started)
    plan, _ = qualify()
    old = ROOT / 'research/local-fidelity-v1/placement'
    receipt = read(old / 'search-complete.json')
    for name in ['nearest.u32.npy', 'cosine.f32.npy']:
        if sha256(old / name) != receipt['files'][name]:
            raise ValueError('Changed pilot search')
    nearest = np.load(old / 'nearest.u32.npy', mmap_mode='r')[:2048]
    similarity = np.load(old / 'cosine.f32.npy', mmap_mode='r')[:2048]
    results = {}
    for dimension in [2, 3]:
        anchors = np.load(GENERALIZATION / f'native-{dimension}d-training.f32.npy')
        positions = anchors.astype(np.float64)
        t = time.monotonic()
        spacing = cKDTree(positions).query(positions, k=2, workers=4)[0][:, 1]
        bandwidth = 2 * float(np.median(spacing))
        spacing_seconds = time.monotonic() - t
        if not np.isfinite(bandwidth) or bandwidth <= 0:
            raise ValueError('Collapsed native anchor spacing')
        t = time.monotonic()
        batch = mode_place(similarity, nearest, anchors, bandwidth)
        mode_seconds = time.monotonic() - t
        for i in [0, 1, 271, 2047]:
            np.testing.assert_allclose(batch[i], scalar_mode(similarity[i], nearest[i], anchors, bandwidth),
                                       atol=1e-7, rtol=1e-7)
        reverse = mode_place(similarity[::-1], nearest[::-1], anchors, bandwidth)[::-1]
        np.testing.assert_array_equal(reverse, batch)
        split = np.concatenate([mode_place(similarity[a:b], nearest[a:b], anchors, bandwidth)
                                for a, b in [(0, 511), (511, 1025), (1025, 2048)]])
        np.testing.assert_array_equal(split, batch)
        results[str(dimension)] = {'bandwidth': bandwidth, 'spacing_seconds': spacing_seconds,
            'pilot_rows': len(batch), 'mode_seconds': mode_seconds,
            'forecast_placement_seconds': mode_seconds * 2005000 / len(batch),
            'scalar_witnesses': 'passed', 'reverse_order_and_chunk_invariance': 'exact',
            'coordinate_sha256': plan['models'][str(dimension)]['anchor_coordinate_sha256']}
        guard('preflight_complete_dimension', started, dimension=dimension)
    forecast = sum(row['forecast_placement_seconds'] for row in results.values()) * 1.5 + 300
    if forecast > 1800:
        raise TimeoutError('Placement forecast exceeds admitted CPU cap')
    write_json(STUDY / 'preflight.json', {'status': 'passed', 'results': results,
        'contract_sha256': sha256(STUDY / 'contract.json'), 'mode_pilot_lookup': 'existing291556-anchor lookup; timing/algorithm only',
        'qualification': qualifications(), 'forecast_with_headroom_seconds': forecast,
        'seconds': time.monotonic()-started, 'no_quality_scores_computed': True, 'final_test_queries_used': False})


def score(points, dimension, panel, truth, metadata, binding):
    destination = STUDY / f'{dimension}d' / panel
    destination.mkdir(exist_ok=False)
    reference_count = 250000 if panel == 'original250k' else 2000000
    reference, queries = points[:reference_count], points[2000000:]
    budgets = BUDGETS[panel]
    values, ties = map_recall(reference, queries, *truth, 15, budgets)
    witnesses = exhaustive_witnesses(reference, queries, *truth, values, budgets)
    macros = {}
    for field in ['field', 'decade', 'type']:
        labels = np.array([row[field] or 'unknown' for row in metadata])
        groups = [values[labels == label].mean(axis=0) for label in np.unique(labels)
                  if np.count_nonzero(labels == label) >= 20]
        macros[field] = np.mean(groups, axis=0).tolist()
    np.save(destination / 'recall.f64.npy', values)
    truth_path = ROOT / 'validation/source-truth/complete.json' if panel == 'original250k' else PANEL / 'source-truth/complete.json'
    receipt = {'status': 'complete', 'dimension': dimension, 'binding': binding, 'budgets': budgets,
        'recall': values.mean(axis=0).tolist(), 'references': reference_count, 'queries': 5000,
        'truth_sha256': sha256(truth_path), 'cohort_macro': macros, 'boundary_ties': ties,
        'exhaustive_witnesses': witnesses, 'recall_sha256': sha256(destination / 'recall.f64.npy'),
        'scored_utc': now(), 'final_test_queries_used': False}
    write_json(destination / 'score.json', receipt)
    return receipt, values


def compare(results, plan):
    differences, descriptors = [], []
    for dimension in [2, 3]:
        for panel in ['original250k', 'density2m']:
            candidate, values = results[dimension, panel]
            control = (CAMPAIGN / f'dose/constant-{dimension}d/u0300000' if panel == 'original250k'
                       else CAMPAIGN / f'density-300k-v1/maps/2m-constant-{dimension}d-300000')
            baseline = read(control / 'score.json')
            if baseline['status'] != 'complete' or baseline['truth_sha256'] != candidate['truth_sha256'] or baseline['final_test_queries_used']:
                raise ValueError('Unqualified direct control')
            if sha256(control / 'recall.f64.npy') != baseline['recall_sha256']:
                raise ValueError('Changed direct recall')
            if panel == 'original250k':
                if baseline['binding']['fit_receipt_sha256'] != plan['models'][str(dimension)]['fit_receipt_sha256']:
                    raise ValueError('Wrong original model')
            else:
                mapping = read(control / 'complete.json')
                if (baseline['map_receipt_sha256'] != sha256(control / 'complete.json')
                    or mapping['panel_contract_sha256'] != sha256(PANEL / 'contract.json')
                    or mapping['binding']['model_sha256'] != plan['models'][str(dimension)]['model_sha256']):
                    raise ValueError('Wrong dense model')
            old = np.load(control / 'recall.f64.npy')
            budgets = [15, 250, 2000] if panel == 'original250k' else [15, 250, 2000, 16000]
            for budget in budgets:
                ci, bi = candidate['budgets'].index(budget), baseline['budgets'].index(budget)
                differences.append(values[:, ci] - old[:, bi])
                descriptors.append({'dimension': dimension, 'panel': panel, 'budget': budget,
                    'direct_recall': float(old[:, bi].mean()), 'placed_recall': float(values[:, ci].mean()),
                    'cohort_macro_differences': {field: candidate['cohort_macro'][field][ci] - baseline['cohort_macro'][field][bi]
                                               for field in candidate['cohort_macro']},
                    'direct_score_sha256': sha256(control / 'score.json')})
    delta = np.stack(differences, axis=1)
    if delta.shape != (5000, 14):
        raise ValueError('Unexpected contrast family')
    rng = np.random.default_rng(2026101720)
    boot = np.empty((10000, 14))
    for begin in range(0, 10000, 25):
        selected = rng.integers(0, 5000, size=(25, 5000))
        boot[begin:begin+25] = delta[selected].mean(axis=1)
    intervals = np.quantile(boot, [.025/14, 1-.025/14], axis=0)
    for column, record in enumerate(descriptors):
        record['placed_minus_direct'] = float(delta[:, column].mean())
        record['family95_interval'] = intervals[:, column].tolist()
    np.save(STUDY / 'paired-query-differences.f64.npy', delta)
    return descriptors


def run():
    plan, metadata = qualify()
    pf = read(STUDY / 'preflight.json')
    if pf['status'] != 'passed' or pf['contract_sha256'] != sha256(STUDY / 'contract.json'):
        raise ValueError('Missing qualified preflight')
    dependencies = [LARGE / 'preparation-complete.json', PANEL / 'source-truth/complete.json']
    dependencies += [CAMPAIGN / f'density-300k-v1/maps/2m-constant-{d}d-300000/score.json' for d in [2, 3]]
    while not all(path.exists() for path in dependencies):
        guard('waiting_for_2m_lookup_and_direct_controls', missing=[str(path) for path in dependencies if not path.exists()])
        time.sleep(5)
    started = time.monotonic()
    guard('binding_prepared_search', started)
    plan, metadata = qualify()
    prepared = read(LARGE / 'preparation-complete.json')
    search = LARGE / 'placement-search'
    receipt = read(search / 'complete.json')
    if prepared['status'] != 'complete' or prepared['placement_receipt_sha256'] != sha256(search / 'complete.json'):
        raise ValueError('Unqualified2M search')
    if (receipt['status'] != 'complete' or receipt['large_contract_sha256'] != sha256(LARGE / 'contract.json')
        or receipt['panel_contract_sha256'] != sha256(PANEL / 'contract.json')
        or receipt['anchor_ids_sha256'] != sha256(LARGE / 'anchor_store_rows.u32.npy')):
        raise ValueError('Changed placement population')
    for name, digest in receipt['files'].items():
        if sha256(search / name) != digest:
            raise ValueError('Changed lookup file')
    nearest = np.load(search / 'nearest.u32.npy', mmap_mode='r')
    similarity = np.load(search / 'cosine.f32.npy', mmap_mode='r')
    if nearest.shape != (2005000, 30) or similarity.shape != nearest.shape:
        raise ValueError('Wrong placement query shape')
    truths = {'original250k': truth_arrays(ROOT / 'validation/source-truth'),
              'density2m': truth_arrays(PANEL / 'source-truth', nested=True)}
    results, placements = {}, {}
    for dimension in [2, 3]:
        anchors = np.load(GENERALIZATION / f'native-{dimension}d-training.f32.npy')
        bandwidth = pf['results'][str(dimension)]['bandwidth']
        out = STUDY / f'{dimension}d'
        out.mkdir(exist_ok=False)
        points = np.lib.format.open_memmap(out / 'coordinates.f32.npy', mode='w+', dtype=np.float32,
                                          shape=(2005000, dimension))
        placement_started = time.monotonic()
        for begin in range(0, len(points), 512):
            end = min(begin+512, len(points))
            points[begin:end] = mode_place(similarity[begin:end], nearest[begin:end], anchors, bandwidth)
            if begin % 32768 == 0:
                guard('placing', started, dimension=dimension, rows=end)
        if not np.isfinite(points).all():
            raise ValueError('Incomplete placement')
        points.flush()
        binding = {'type': 'native_anchor_mode_placement', 'dimension': dimension, 'anchors': 2000000,
            'native_updates': 300000, 'bandwidth': bandwidth, 'rule': 'mode30_tau005_nojitter',
            'model_sha256': plan['models'][str(dimension)]['model_sha256'],
            'anchor_coordinate_sha256': plan['models'][str(dimension)]['anchor_coordinate_sha256'],
            'search_receipt_sha256': sha256(search / 'complete.json'),
            'coordinate_sha256': sha256(out / 'coordinates.f32.npy'),
            'contract_sha256': sha256(STUDY / 'contract.json')}
        placements[str(dimension)] = {'seconds': time.monotonic()-placement_started, 'binding': binding}
        write_json(out / 'placement-complete.json', {'status': 'complete', **placements[str(dimension)], 'final_test_queries_used': False})
        for panel in ['original250k', 'density2m']:
            guard('scoring', started, dimension=dimension, panel=panel)
            results[dimension, panel] = score(points, dimension, panel, truths[panel], metadata, binding)
        del points, anchors
    guard('paired_comparison', started)
    contrasts = compare(results, plan)
    guard('finishing', started)
    stored = sum(path.stat().st_size for path in STUDY.rglob('*') if path.is_file())
    if stored > .5 * 2**30:
        raise RuntimeError('Storage cap')
    write_json(STUDY / 'summary.json', {'status': 'complete', 'completed_utc': now(),
        'contract_sha256': sha256(STUDY / 'contract.json'), 'preflight_sha256': sha256(STUDY / 'preflight.json'),
        'score_sha256': {f'{d}d/{p}': sha256(STUDY / f'{d}d/{p}/score.json') for d,p in results},
        'paired_query_differences_sha256': sha256(STUDY / 'paired-query-differences.f64.npy'),
        'placements': placements, 'contrasts': contrasts, 'bootstrap_family_size': 14,
        'uncertainty': '10K paired query resamples shared across panels/dimensions; seed2026101720; conditional on fixed models',
        'seconds_after_dependencies_ready': time.monotonic()-started, 'stored_bytes_before_summary': stored,
        'peak_process_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'interpretation': 'fixed native geometry with larger offline lookup; not neural training, full125M evidence or a promotion test',
        'final_test_queries_used': False, 'gpu_used': False})
    guard('complete', started)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    def interrupted(*unused):
        raise InterruptedError('CPU control interrupted; partial artifacts retained')
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        with threadpool_limits(limits=4):
            preflight() if args.preflight else run()
    except Exception as exc:
        write_json(STUDY / ('preflight-error.json' if args.preflight else 'error.json'),
                   {'status': 'failed', 'updated_utc': now(), 'error': repr(exc), 'final_test_queries_used': False})
        raise
