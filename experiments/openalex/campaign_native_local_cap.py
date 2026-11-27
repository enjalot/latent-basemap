"""Bounded CPU placement correction using fixed training-anchor map spacing."""
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import resource
import signal
import sys
import time
import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
FROZEN = C / 'priority-code-v1'
STUDY = C / 'native-local-cap-v1'
sys.path.insert(0, str(FROZEN))
from common import ROOT, sha256, write_json, disk_guard
from campaign_density_score import truth_arrays, exhaustive_witnesses
from continuity_validation import continuity, exhaustive_witnesses as continuity_witnesses
from score_validation import map_recall
from local_cap_geometry import capped_coordinates, paired_bootstrap

BUDGETS = {'original250k': [15, 30, 50, 100, 250, 500, 1000, 2000],
           'density2m': [15, 250, 2000, 16000]}


def read(path):
    return json.loads(path.read_text())


def now():
    return datetime.now(timezone.utc).isoformat()


def guard(started, stage, **details):
    disk_guard(ROOT, .35*2**30)
    available = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                         if line.startswith('MemAvailable:')))*1024
    if available < 16*2**30 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 > 4*2**30:
        raise MemoryError('Local-cap CPU resource limit')
    if time.monotonic()-started > 900 or time.time() >= 1792283127:
        raise TimeoutError('Local-cap CPU or campaign deadline')
    write_json(STUDY / 'progress.json', {'status': stage, 'pid': os.getpid(), 'updated_utc': now(),
                                       'seconds': time.monotonic()-started, **details})


def macros(values, metadata):
    result = {}
    for field in ['field', 'decade', 'type']:
        labels = np.array([row[field] or 'unknown' for row in metadata])
        groups = [values[labels == value].mean(axis=0) for value in np.unique(labels)
                  if np.count_nonzero(labels == value) >= 20]
        result[field] = np.mean(groups, axis=0).tolist()
    return result


def qualify():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('CPU-only environment required')
    plan, execution = read(STUDY / 'contract.json'), read(STUDY / 'execution.json')
    if sha256(STUDY / 'contract.json') != execution['contract_sha256']:
        raise ValueError('Changed contract')
    manifest = Path(__file__).with_name('manifest.json')
    if sha256(manifest) != execution['manifest_sha256']:
        raise ValueError('Changed local worker manifest')
    for directory in [Path(__file__).parent, FROZEN]:
        for name, expected in read(directory / 'manifest.json').items():
            if sha256(directory / name) != expected:
                raise ValueError('Changed frozen worker')
    if sha256(FROZEN / 'manifest.json') != plan['frozen_scoring_manifest_sha256']:
        raise ValueError('Changed scoring dependency manifest')
    for name, expected in plan['input_sha256'].items():
        if sha256(Path(name)) != expected:
            raise ValueError('Changed input: '+name)
    if plan['multipliers'] != [.5, 1., 2.] or plan['bootstrap_family_size'] != 54:
        raise ValueError('Unregistered experiment family')
    metadata = read(ROOT / 'validation/query-metadata.json')
    np.testing.assert_array_equal([r['store_row'] for r in metadata], np.arange(250000, 255000))
    np.testing.assert_array_equal([r['row'] for r in metadata], np.load(C / 'density-2m-v1/query_source_rows.u32.npy'))
    truths = {'original250k': truth_arrays(ROOT / 'validation/source-truth'),
              'density2m': truth_arrays(C / 'density-2m-v1/source-truth', nested=True)}
    return plan, metadata, truths


def score(points, folder, binding, metadata, truths, check):
    results, selected = {}, []
    for panel, budgets in BUDGETS.items():
        check()
        n = 250000 if panel == 'original250k' else 2000000
        reference, queries = points[:n], points[2000000:]
        recall, ties = map_recall(reference, queries, *truths[panel], 15, budgets)
        witness = exhaustive_witnesses(reference, queries, *truths[panel], recall, budgets)
        check()
        cvalues, cmeta = continuity(reference, queries, *truths[panel])
        cwitness = continuity_witnesses(reference, queries, *truths[panel], cvalues)
        destination = folder / panel
        destination.mkdir()
        np.save(destination / 'recall.f64.npy', recall)
        np.save(destination / 'continuity.f64.npy', cvalues)
        source = ROOT / 'validation/source-truth' if panel == 'original250k' else C / 'density-2m-v1/source-truth'
        record = {'status': 'complete', 'binding': binding, 'panel': panel, 'references': n,
            'queries': 5000, 'source_k': 15, 'budgets': budgets, 'recall': recall.mean(axis=0).tolist(),
            'cohort_macro': macros(recall, metadata), 'boundary_ties': ties,
            'exhaustive_witnesses': witness, 'continuity': float(cvalues.mean()),
            'continuity_diagnostic': cmeta, 'continuity_witnesses': cwitness,
            'continuity_cohort_macro': macros(cvalues, metadata),
            'recall_sha256': sha256(destination / 'recall.f64.npy'),
            'continuity_sha256': sha256(destination / 'continuity.f64.npy'),
            'truth_sha256': sha256(source / 'complete.json'), 'final_test_queries_used': False}
        write_json(destination / 'score.json', record)
        chosen = [15, 250, 2000] if panel == 'original250k' else budgets
        selected.extend([recall[:, budgets.index(k)] for k in chosen]); selected.append(cvalues)
        results[panel] = record
    return np.stack(selected, axis=1), results


def local_radii(dimension, direct, check):
    anchor_path = C / f'training-generalization-v1/native-{dimension}d-training.f32.npy'
    anchors = np.asarray(np.load(anchor_path), dtype=np.float64)
    if anchors.shape != (2000000, dimension) or not np.isfinite(anchors).all():
        raise ValueError('Invalid fixed training anchors')
    tree = cKDTree(anchors)
    out = STUDY / f'radius-{dimension}d.f64.npy'
    radii = np.lib.format.open_memmap(out, mode='w+', dtype=np.float64, shape=(2005000,))
    for begin in range(0, len(direct), 16384):
        check()
        end = min(begin+16384, len(direct))
        radii[begin:end] = tree.query(np.asarray(direct[begin:end], dtype=np.float64),
                                     k=[15], workers=4)[0][:, 0]
    rows = [0, 1, 250000, 1999999, 2000000, 2004999]
    errors = []
    for row in rows:
        distances = np.linalg.norm(anchors-np.asarray(direct[row], dtype=np.float64), axis=1)
        expected = np.partition(distances, 14)[14]
        np.testing.assert_allclose(radii[row], expected, atol=1e-14, rtol=1e-12)
        errors.append(float(abs(radii[row]-expected)))
    if not np.isfinite(radii).all() or np.any(radii < 0):
        raise ValueError('Invalid anchor radius')
    radii.flush()
    receipt = {'status': 'complete', 'dimension': dimension, 'neighbor_rank': 15,
        'anchor_coordinates_sha256': sha256(anchor_path), 'radii_sha256': sha256(out),
        'all_anchor_distance_witness_rows': rows, 'witness_absolute_errors': errors,
        'radius_quantiles': np.quantile(radii, [0, .1, .5, .9, 1]).tolist(),
        'zero_radii': int(np.sum(radii == 0)), 'only_training_anchors_define_radius': True}
    write_json(STUDY / f'radius-{dimension}d.json', receipt)
    return radii


def run():
    started = time.monotonic()
    if (STUDY / 'summary.json').exists() or (STUDY / 'error.json').exists() or list(STUDY.glob('radius-*.npy')):
        raise FileExistsError('Existing scientific attempt; preserve all outputs')
    guard(started, 'qualifying')
    plan, metadata, truths = qualify()
    candidates, deltas = [], []
    for dimension in [2, 3]:
        check = lambda: guard(started, 'working', dimension=dimension)
        direct_folder = C / f'density-300k-v1/maps/2m-constant-{dimension}d-300000'
        placed_folder = C / f'native-anchor-placement-2m-v1/{dimension}d'
        direct = np.load(direct_folder / 'coordinates.f32.npy', mmap_mode='r')
        placed = np.load(placed_folder / 'coordinates.f32.npy', mmap_mode='r')
        if direct.shape != placed.shape or direct.shape != (2005000, dimension):
            raise ValueError('Changed coordinate population')
        original_folder = C / f'dose/constant-{dimension}d/u0300000'
        original = np.load(original_folder / 'evaluation.f32.npy')
        np.testing.assert_array_equal(direct[:250000], original[:250000])
        np.testing.assert_array_equal(direct[2000000:], original[250000:])
        radii = local_radii(dimension, direct, check)
        control_folder = STUDY / f'control-{dimension}d'
        control_folder.mkdir()
        control, control_scores = score(direct, control_folder,
            {'dimension': dimension, 'kind': 'direct300K', 'coordinate_sha256': sha256(direct_folder / 'coordinates.f32.npy')},
            metadata, truths, check)
        for panel, previous in [('original250k', original_folder), ('density2m', direct_folder)]:
            np.testing.assert_array_equal(np.load(control_folder / panel / 'recall.f64.npy'), np.load(previous / 'recall.f64.npy'))
        np.testing.assert_array_equal(np.load(control_folder / 'original250k/continuity.f64.npy'),
            np.load(C / f'dose-cohorts-v1/{dimension}d/u0300000/continuity.f64.npy'))
        write_json(control_folder / 'complete.json', {'status': 'complete', 'recall_on_both_panels_and_original_continuity_reproduced_exactly': True,
            'score_sha256': {p: sha256(control_folder / p / 'score.json') for p in BUDGETS}})
        for multiplier in plan['multipliers']:
            key = f'{dimension}d-cap{round(100*multiplier):03d}'
            folder = STUDY / key
            folder.mkdir()
            points = np.lib.format.open_memmap(folder / 'coordinates.f32.npy', mode='w+', dtype=np.float32, shape=direct.shape)
            fractions = np.empty(len(direct))
            maximum_excess = 0.
            for begin in range(0, len(points), 16384):
                check(); end = min(begin+16384, len(points))
                points[begin:end], fractions[begin:end] = capped_coordinates(direct[begin:end], placed[begin:end], radii[begin:end], multiplier)
                old = direct[begin:end].astype(np.float64)
                moved = np.linalg.norm(points[begin:end].astype(np.float64)-old, axis=1)
                excess = moved-multiplier*radii[begin:end]
                allowance = 4*np.finfo(np.float32).eps*np.maximum(1., np.linalg.norm(old, axis=1))
                if np.any(excess > allowance):
                    raise ValueError('Float32 movement exceeds declared rounding allowance')
                maximum_excess = max(maximum_excess, float(excess.max()))
            witnesses = [0, 250000, 1999999, 2000000, 2004999]
            for row in witnesses:
                displacement = [float(placed[row, j])-float(direct[row, j]) for j in range(dimension)]
                length = math.sqrt(sum(v*v for v in displacement))
                fraction = min(1., multiplier*float(radii[row])/length) if length else 0.
                scalar = np.array([float(direct[row, j])+fraction*displacement[j] for j in range(dimension)], dtype=np.float32)
                np.testing.assert_array_equal(points[row], scalar)
            points.flush()
            binding = {'dimension': dimension, 'multiplier': multiplier, 'study_contract_sha256': sha256(STUDY / 'contract.json'),
                'coordinate_sha256': sha256(folder / 'coordinates.f32.npy'), 'radius_receipt_sha256': sha256(STUDY / f'radius-{dimension}d.json'),
                'direct_coordinate_sha256': sha256(direct_folder / 'coordinates.f32.npy'),
                'mode_coordinate_sha256': sha256(placed_folder / 'coordinates.f32.npy')}
            values, scores = score(points, folder, binding, metadata, truths, check)
            macro_min = min(float(np.min(np.asarray(scores[p]['cohort_macro'][f])-control_scores[p]['cohort_macro'][f]))
                            for p in BUDGETS for f in ['field', 'decade', 'type'])
            delta = values-control
            deltas.append(delta)
            candidate = {'candidate': key, 'dimension': dimension, 'multiplier': multiplier,
                'difference': delta.mean(axis=0).tolist(), 'minimum_cohort_macro_difference': macro_min,
                'fraction_quantiles': np.quantile(fractions, [0, .1, .5, .9, 1]).tolist(),
                'query_fraction_quantiles': np.quantile(fractions[2000000:], [0, .1, .5, .9, 1]).tolist(),
                'fraction_fully_moved': float(np.mean(fractions == 1)), 'maximum_float32_movement_excess': maximum_excess,
                'scalar_formula_witnesses': witnesses,
                'score_sha256': {p: sha256(folder / p / 'score.json') for p in BUDGETS}, 'binding': binding}
            write_json(folder / 'complete.json', {'status': 'complete', **candidate, 'final_test_queries_used': False})
            candidates.append(candidate)
            print({'candidate': key, 'difference': candidate['difference']}, flush=True)
            del points, fractions
    delta = np.concatenate(deltas, axis=1)
    if delta.shape != (5000, 54):
        raise ValueError('Changed contrast family')
    boot = paired_bootstrap(delta, 50000, plan['bootstrap_seed'], lambda: guard(started, 'bootstrap'))
    intervals = np.quantile(boot, [.025/54, 1-.025/54], axis=0)
    np.save(STUDY / 'bootstrap-differences.f64.npy', boot)
    np.save(STUDY / 'paired-query-differences.f64.npy', delta)
    for i, candidate in enumerate(candidates):
        ci = intervals[:, i*9:(i+1)*9].T
        difference = candidate['difference']
        candidate['family95_intervals'] = ci.tolist()
        candidate['screen'] = {
            'both_panel_tight_gain_at_least_1pp': all(difference[j] >= .01 for j in [0, 4]),
            'both_tight_family_lower_above_zero': all(ci[j, 0] > 0 for j in [0, 4]),
            'broader_loss_at_most_half_pp': all(difference[j] >= -.005 for j in [1, 2, 5, 6, 7]),
            'both_continuity_loss_at_most_point005': all(difference[j] >= -.005 for j in [3, 8]),
            'all_cohort_macro_loss_at_most_1pp': candidate['minimum_cohort_macro_difference'] >= -.01}
        candidate['screen_pass'] = all(candidate['screen'].values())
    stored = sum(p.stat().st_size for p in STUDY.rglob('*') if p.is_file())
    if stored > .35*2**30:
        raise RuntimeError('Local-cap storage cap')
    guard(started, 'finishing')
    write_json(STUDY / 'summary.json', {'status': 'complete', 'completed_utc': now(), 'candidates': candidates,
        'metrics': plan['metrics'], 'contract_sha256': sha256(STUDY / 'contract.json'),
        'bootstrap_family_size': 54, 'bootstrap_sha256': sha256(STUDY / 'bootstrap-differences.f64.npy'),
        'paired_query_differences_sha256': sha256(STUDY / 'paired-query-differences.f64.npy'),
        'seconds': time.monotonic()-started, 'stored_bytes_before_summary': stored,
        'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'interpretation': 'Adaptive reused-development study; no automatic promotion',
        'final_test_queries_used': False, 'gpu_used': False})
    guard(started, 'complete')


if __name__ == '__main__':
    def interrupted(*unused):
        raise InterruptedError('Local-cap experiment interrupted; partial outputs retained')
    signal.signal(signal.SIGINT, interrupted)
    signal.signal(signal.SIGTERM, interrupted)
    try:
        with threadpool_limits(limits=4):
            run()
    except Exception as exc:
        if not (STUDY / 'error.json').exists():
            write_json(STUDY / 'error.json', {'status': 'failed', 'error': repr(exc), 'updated_utc': now()})
        raise
