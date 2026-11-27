"""Place and score every completed native-initialized snapshot on both fixed panels."""
import os
from pathlib import Path
import sys
import time
import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from native_init_tsne_common import (C, STUDY, BASELINE, PARENT, CAP_CODE, ROOT,
    read, now, checked, qualified, sha256, write_json, resource_reason)
sys.path.insert(0, str(CAP_CODE))
from campaign_native_local_cap import score, macros, BUDGETS
from local_cap_geometry import paired_bootstrap
from campaign_density_score import truth_arrays
from local_placement_probe import mode_place


def load_values(folder):
    columns, records = [], {}
    for panel, budgets in BUDGETS.items():
        target = folder/panel
        record = read(target/'score.json')
        checked(target/'recall.f64.npy', record['recall_sha256'])
        checked(target/'continuity.f64.npy', record['continuity_sha256'])
        recall = np.load(target/'recall.f64.npy')
        cont = np.load(target/'continuity.f64.npy')
        chosen = [15, 250, 2000] if panel == 'original250k' else budgets
        columns.extend([recall[:, budgets.index(k)] for k in chosen])
        columns.append(cont)
        records[panel] = record
    return np.stack(columns, axis=1), records


def place(snapshot, check):
    fit = read(snapshot/'complete.json')
    checked(snapshot/'anchors.f32.npy', fit['coordinate_sha256'])
    anchors = np.load(snapshot/'anchors.f32.npy')
    if anchors.shape != (2000000, 2) or not np.isfinite(anchors).all():
        raise ValueError('Invalid fitted anchors')
    search = BASELINE/'placement-search'
    nearest = np.load(search/'nearest.u32.npy', mmap_mode='r')
    similarities = np.load(search/'cosine.f32.npy', mmap_mode='r')
    if nearest.shape != (2005000, 30) or nearest.shape != similarities.shape:
        raise ValueError('Invalid lookup roles')
    check()
    anchor64 = anchors.astype(np.float64)
    spacing = cKDTree(anchor64).query(anchor64, k=2, workers=4)[0][:, 1]
    bandwidth = 2*float(np.median(spacing))
    if not np.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError('Collapsed anchor spacing')
    points = np.lib.format.open_memmap(snapshot/'coordinates.f32.npy', mode='w+',
                                     dtype=np.float32, shape=(2005000, 2))
    for begin in range(0, len(points), 512):
        if begin % 32768 == 0:
            check()
        end = min(begin+512, len(points))
        points[begin:end] = mode_place(similarities[begin:end], nearest[begin:end], anchors, bandwidth)
    points.flush()
    if not np.isfinite(points).all():
        raise ValueError('Invalid placed coordinates')
    write_json(snapshot/'placement.json', {'status': 'complete', 'rule': 'mode30_tau005_nojitter',
        'bandwidth': bandwidth, 'fit_receipt_sha256': sha256(snapshot/'complete.json'),
        'search_receipt_sha256': sha256(search/'complete.json'),
        'coordinate_sha256': sha256(snapshot/'coordinates.f32.npy'),
        'final_test_queries_used': False})
    return points


def run():
    started = time.monotonic()
    plan = qualified()
    window = read(STUDY/'window.json')
    deadline = min(time.time()+900, window['deadline_timestamp'])
    if (STUDY/'scores').exists():
        raise FileExistsError('Preserve previous scoring attempt')
    (STUDY/'scores').mkdir()
    def check():
        reason = resource_reason(deadline, rss_gib=8)
        if reason:
            raise RuntimeError(reason)
        write_json(STUDY/'scoring-progress.json', {'status': 'scoring', 'pid': os.getpid(),
            'seconds': time.monotonic()-started, 'updated_utc': now()})
    metadata = read(ROOT/'validation/query-metadata.json')
    np.testing.assert_array_equal([r['store_row'] for r in metadata], np.arange(250000, 255000))
    np.testing.assert_array_equal([r['row'] for r in metadata],
                                 np.load(C/'density-2m-v1/query_source_rows.u32.npy'))
    truths = {'original250k': truth_arrays(ROOT/'validation/source-truth'),
              'density2m': truth_arrays(C/'density-2m-v1/source-truth', nested=True)}
    direct_values, direct_scores = load_values(C/'native-local-cap-v1/control-2d')
    candidates, contrasts = [], []
    for iteration in plan['milestones_total_iterations']:
        snapshot = STUDY/f'fit/i{iteration:05d}'
        if not (snapshot/'complete.json').exists():
            continue
        check()
        pca = PARENT/f'i{iteration:05d}'
        pca_points = np.load(pca/'placed/evaluation-density.f32.npy', mmap_mode='r')
        control = STUDY/f'scores/pca-i{iteration:05d}'
        control.mkdir()
        pca_values, pca_scores = score(pca_points, control,
            {'kind': 'existing_PCA_control', 'iterations': iteration,
             'coordinate_sha256': sha256(pca/'placed/evaluation-density.f32.npy')},
            metadata, truths, check)
        for panel in BUDGETS:
            np.testing.assert_array_equal(np.load(control/panel/'recall.f64.npy'),
                                          np.load(pca/panel/'recall.f64.npy'))
        points = place(snapshot, check)
        destination = STUDY/f'scores/native-i{iteration:05d}'
        destination.mkdir()
        values, records = score(points, destination,
            {'kind': 'native_initialization', 'iterations': iteration,
             'placement_receipt_sha256': sha256(snapshot/'placement.json'),
             'coordinate_sha256': sha256(snapshot/'coordinates.f32.npy')}, metadata, truths, check)
        row = {'iterations': iteration, 'recall': {p: records[p]['recall'] for p in BUDGETS},
            'continuity': {p: records[p]['continuity'] for p in BUDGETS},
            'score_sha256': {p: sha256(destination/p/'score.json') for p in BUDGETS},
            'comparisons': {}}
        for name, cv, cs in [('direct300K', direct_values, direct_scores), ('same_iterations_PCA', pca_values, pca_scores)]:
            delta = values-cv
            contrasts.append(delta)
            row['comparisons'][name] = {'difference': delta.mean(axis=0).tolist(),
                'minimum_cohort_macro_difference': min(float(np.min(np.asarray(records[p]['cohort_macro'][f])-cs[p]['cohort_macro'][f]))
                    for p in BUDGETS for f in ['field', 'decade', 'type'])}
        candidates.append(row)
    if contrasts:
        delta = np.concatenate(contrasts, axis=1)
        bootstrap = paired_bootstrap(delta, plan['bootstrap_resamples'], plan['bootstrap_seed'], check)
        # Missing snapshots do not shrink the registered multiplicity correction.
        ci = np.quantile(bootstrap, [.025/54, 1-.025/54], axis=0).T
        np.save(STUDY/'paired-query-differences.f64.npy', delta)
        np.save(STUDY/'bootstrap-differences.f64.npy', bootstrap)
        for i, row in enumerate(candidates):
            for j, name in enumerate(['direct300K', 'same_iterations_PCA']):
                row['comparisons'][name]['family95_intervals'] = ci[18*i+9*j:18*i+9*j+9].tolist()
            direct, pca = [row['comparisons'][name] for name in ['direct300K', 'same_iterations_PCA']]
            d, p = direct['difference'], pca['difference']
            row['screen'] = {
                'both_tight_gains_vs_direct_at_least_1pp_with_positive_lower': all(d[k] >= .01 and direct['family95_intervals'][k][0] > 0 for k in [0, 4]),
                'broader_recall_vs_direct_retained_within_half_pp': all(d[k] >= -.005 for k in [1, 2, 5, 6, 7]),
                'both_continuity_vs_direct_retained_within_point005': all(d[k] >= -.005 for k in [3, 8]),
                'all_cohort_macros_vs_direct_retained_within_1pp': direct['minimum_cohort_macro_difference'] >= -.01,
                'both_tight_recalls_vs_PCA_retained_within_half_pp': all(p[k] >= -.005 for k in [0, 4]),
                'both_widest_gains_vs_PCA_at_least_1pp_with_positive_lower': all(p[k] >= .01 and pca['family95_intervals'][k][0] > 0 for k in [2, 7])}
            row['screen_pass'] = all(row['screen'].values())
    stored = sum(p.stat().st_size for p in STUDY.rglob('*') if p.is_file())
    if stored > plan['additional_storage_plan_gib']*2**30:
        raise RuntimeError('Storage plan exceeded')
    write_json(STUDY/'summary.json', {'status': 'complete' if len(candidates) == 3 else 'incomplete',
        'completed_utc': now(), 'candidates': candidates, 'expected_snapshots': 3,
        'contract_sha256': sha256(STUDY/'contract.json'), 'registered_family_size': 54,
        'bootstrap_sha256': sha256(STUDY/'bootstrap-differences.f64.npy') if contrasts else None,
        'paired_query_sha256': sha256(STUDY/'paired-query-differences.f64.npy') if contrasts else None,
        'seconds': time.monotonic()-started, 'stored_bytes_before_summary': stored,
        'interpretation': 'One fitted initialization; adaptive reused development, not confirmation or full125M quality.',
        'gpu_used': False, 'final_test_queries_used': False})


if __name__ == '__main__':
    try:
        with threadpool_limits(limits=4):
            run()
    except BaseException as exc:
        if not (STUDY/'scoring-error.json').exists():
            write_json(STUDY/'scoring-error.json', {'status': 'failed', 'error': repr(exc), 'utc': now()})
        raise
