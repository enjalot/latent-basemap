"""Prespecified routed-domain 3D pilot, plus whole-panel interference diagnostics."""
import math
import time
from threadpoolctl import threadpool_limits
from openalex_evaluation import *

OUT = H/'openalex-3d-transfer-scores-v1'
MAPS = H/'openalex-3d-transfer-insert-v1'
SEARCH = H/'openalex-3d-transfer-search-v1'


def cohort_minimum(candidate, control, metadata, selected):
    worst = []; groups = {}
    for field in ['field', 'decade', 'type']:
        labels = np.array([r[field] or 'unknown' for r in metadata]); chunks = []
        for label in np.unique(labels[selected]):
            rows = selected[labels[selected] == label]
            if len(rows) >= 20: chunks.append(rows)
        assert chunks, 'insufficient prespecified pilot cohort population'
        groups[field] = len(chunks)
        for panel in BUDGETS:
            for filename in ['recall.f64.npy', 'continuity.f64.npy']:
                left = np.load(candidate/panel/filename); right = np.load(control/panel/filename)
                cm = np.mean([left[r].mean(0) for r in chunks], axis=0)
                om = np.mean([right[r].mean(0) for r in chunks], axis=0)
                worst.append(float(np.min(cm-om)))
    return min(worst), groups


def run():
    start = time.monotonic(); plan = read(H/'openalex-3d-transfer-score-intent-v1.json'); write(OUT/'contract.json', plan)
    while not (MAPS/'terminal.json').exists(): check(); time.sleep(5)
    assert read(MAPS/'terminal.json')['status'] == 'complete'
    for path, digest in plan['input_sha256'].items(): checked(path, digest)
    for directory in DEPENDENCIES:
        for name, digest in read(C/directory/'manifest.json').items(): checked(C/directory/name, digest)
    metadata = read(ROOT/'validation/query-metadata.json'); np.testing.assert_array_equal([r['store_row'] for r in metadata], np.arange(250000, 255000))
    truths = {'original250k': truth_arrays(ROOT/'validation/source-truth'), 'density2m': truth_arrays(C/'density-2m-v1/source-truth', nested=True)}
    route = np.load(SEARCH/'geometry-route.i16.npy'); selected = np.load(SEARCH/'pilot-query-local.u32.npy')
    windows = list(range(0, 128, 16)); np.testing.assert_array_equal(selected, np.flatnonzero(np.isin(route[-5000:], windows)))
    assert len(selected) >= 100
    values = {}; records = {}; folders = {}
    for case, (path, folder) in controls(3).items():
        checked(path, read(folder/'original250k/score.json')['binding']['coordinate_sha256'])
        values[case], records[case], _ = verify_metrics(folder, np.load(path), metadata, truths, check); folders[case] = folder
    base = np.load(controls(3)['native'][0])
    for case in ['local100', 'selected085']:
        path = MAPS/f'maps/{case}/coordinates.f32.npy'; rec = read(path.parent/'complete.json'); checked(path, rec['coordinate_sha256'])
        points = np.load(path); assert np.linalg.norm(points.astype(np.float64)-base, axis=1).max() <= 5
        folder = OUT/'scores'/case; folder.mkdir(parents=True); folders[case] = folder
        values[case], records[case] = score(points, folder, {'coordinate_sha256': sha(path), 'map_receipt_sha256': sha(path.parent/'complete.json')}, metadata, truths, check)
        np.save(folder/'values.f64.npy', values[case])
        write(folder/'complete.json', {'status': 'complete', 'utc': now(), 'values_sha256': sha(folder/'values.f64.npy'), 'coordinate_sha256': sha(path),
              'scores': {panel: sha(folder/panel/'score.json') for panel in BUDGETS}})
    centers = np.load(C/'hierarchical-preflight-v1/centers-3d.f64.npy')
    dist = np.sort(np.linalg.norm(base[-5000:].astype(np.float64)[:, None]-centers, axis=2), axis=1)
    seam = dist[:, 0] > .8*dist[:, 1]; masks = {'seam': seam[selected], 'interior': ~seam[selected]}
    assert all(mask.any() for mask in masks.values()), 'empty prespecified pilot boundary stratum'
    order = ['selected', 'affine4M', 'native']
    delta = np.concatenate([(values['selected085']-values[c])[selected] for c in order], axis=1)
    boot = paired_bootstrap(delta, 100000, 2026101965, check); ci = np.quantile(boot, [.025/27, 1-.025/27], axis=0).T
    replay = explicit_bootstrap(delta, 256, 2026101965, check); np.testing.assert_allclose(replay, boot[:256], atol=5e-14, rtol=0)
    np.save(OUT/'differences.f64.npy', delta); np.save(OUT/'bootstrap.f64.npy', boot); comparisons = []
    for i, control in enumerate(order):
        change = delta[:, i*9:i*9+9]; mean = change.mean(0); interval = ci[i*9:i*9+9]
        worst, groups = cohort_minimum(folders['selected085'], folders[control], metadata, selected)
        boundary = {label: change[mask].mean(0).tolist() for label, mask in masks.items()}
        bywindow = {str(w): change[route[-5000:][selected] == w].mean(0).tolist() for w in windows if np.any(route[-5000:][selected] == w)}
        consistent = [sum(row[k] >= 0 for row in bywindow.values()) for k in [0, 4]]
        gain = min(mean[[0, 4]]) >= .005 and min(interval[[0, 4], 0]) > 0
        keep = min(mean[[1, 2, 3, 5, 6, 7, 8]]) >= -.005 and worst >= -.01 and min(min(v) for v in boundary.values()) >= -.01
        regionok = min(consistent) >= math.ceil(.75*len(bywindow))
        comparisons.append({'candidate': 'selected085', 'control': control, 'difference': mean.tolist(), 'family95_intervals': interval.tolist(),
              'minimum_cohort_macro_difference': worst, 'cohort_groups': groups, 'boundary_differences': boundary,
              'window_differences': bywindow, 'nonnegative_windows_original_dense_B15': consistent,
              'tight_gain_passed': bool(gain), 'retention_passed': bool(keep), 'region_consistency_passed': bool(regionok),
              'pilot_followup_admitted': bool(gain and keep and regionok)})
    fullchange = (values['selected085']-values['selected']).mean(0); fullmacro = macro(records['selected085'], records['selected'])
    fullkeep = min(fullchange) >= -.005 and fullmacro >= -.01
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-start,
          'metrics': METRICS, 'pilot_queries': len(selected), 'active_windows': windows,
          'pilot_means': {k: v[selected].mean(0).tolist() for k, v in values.items()},
          'full5000_descriptive_means': {k: v.mean(0).tolist() for k, v in values.items()},
          'comparisons': comparisons, 'family_size': 27, 'bootstrap_seed': 2026101965, 'bootstrap_draws': 100000,
          'bootstrap256draw_max_error': float(abs(replay-boot[:256]).max()), 'boundary_counts': {k: int(v.sum()) for k, v in masks.items()},
          'purelocal_minus_incumbent_pilot_descriptive': (values['local100']-values['selected'])[selected].mean(0).tolist(),
          'full5000_incumbent_difference': fullchange.tolist(), 'full5000_minimum_cohort_macro_difference': fullmacro,
          'full5000_retention_passed': bool(fullkeep),
          'full3D_followup_admitted': bool(comparisons[0]['pilot_followup_admitted'] and fullkeep),
          'new_confirmation_used': False, 'final_test_queries_used': False, 'production_promotion': False,
          'scope': 'Conditional quality on fixed8native-routed3Dregions using olddevelopment and unchanged complete250K/2Mreferences; selected085 primary27family, purelocal descriptive. Require unchanged incumbent tight/broad/cohort/seam gates,75%window consistency,bothB15 andfull5000retention before full3Dfollowup. Pairedquery intervals condition on these fixedregions; no all128domain claim, no newconfirmation.'})


if __name__ == '__main__':
    with threadpool_limits(limits=4): run()
