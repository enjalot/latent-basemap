"""Frozen secondary-seed recipe on old development only, without seed selection."""
import time
from threadpoolctl import threadpool_limits
from openalex_evaluation import *

OUT = H/'openalex-secondary-seed-scores-v1'
FIT = H/'openalex-secondary-seed-v1'


def run():
    start = time.monotonic(); plan = read(H/'openalex-secondary-seed-score-intent-v1.json'); write(OUT/'contract.json', plan)
    while not (FIT/'terminal.json').exists(): check(); time.sleep(5)
    assert read(FIT/'terminal.json')['status'] == 'complete'
    for path, digest in plan['input_sha256'].items(): checked(path, digest)
    for directory in DEPENDENCIES:
        for name, digest in read(C/directory/'manifest.json').items(): checked(C/directory/name, digest)
    metadata = read(ROOT/'validation/query-metadata.json')
    np.testing.assert_array_equal([r['store_row'] for r in metadata], np.arange(250000, 255000))
    truths = {'original250k': truth_arrays(ROOT/'validation/source-truth'), 'density2m': truth_arrays(C/'density-2m-v1/source-truth', nested=True)}
    pairs = {'selected': controls(2)['selected'], 'primary_seed': (H/'openalex-placement-mix-v1/maps/selected085/coordinates.f32.npy', H/'openalex-placement-mix-v1/scores/selected085')}
    values = {}; records = {}
    for case, (path, folder) in pairs.items():
        checked(path, read(folder/'original250k/score.json')['binding']['coordinate_sha256'])
        values[case], records[case], _ = verify_metrics(folder, np.load(path), metadata, truths, check)
    mapfolder = FIT/'maps/selected085'; rec = read(mapfolder/'complete.json'); path = mapfolder/'coordinates.f32.npy'
    checked(path, rec['coordinate_sha256']); assert rec['only_fit_seed_changed'] and rec['all2005000_rows_covered_once']
    points = np.load(path); base = np.load(controls(2)['native'][0]); assert points.shape == base.shape == (2005000, 2)
    assert np.linalg.norm(points.astype(np.float64)-base, axis=1).max() <= 5
    folder = OUT/'scores/secondary_seed'; folder.mkdir(parents=True)
    values['secondary_seed'], records['secondary_seed'] = score(points, folder,
        {'coordinate_sha256': sha(path), 'map_receipt_sha256': sha(mapfolder/'complete.json'), 'dimension': 2, 'kind': 'prespecified_secondary_seed'}, metadata, truths, check)
    np.save(folder/'values.f64.npy', values['secondary_seed'])
    write(folder/'complete.json', {'status': 'complete', 'utc': now(), 'values_sha256': sha(folder/'values.f64.npy'),
          'coordinate_sha256': sha(path), 'scores': {panel: sha(folder/panel/'score.json') for panel in BUDGETS}})
    centers = np.load(C/'hierarchical-preflight-v1/centers-2d.f64.npy')
    dist = np.sort(np.linalg.norm(base[-5000:].astype(np.float64)[:, None]-centers, axis=2), axis=1)
    seam = dist[:, 0] > .8*dist[:, 1]; masks = {'seam': seam, 'interior': ~seam}
    order = ['selected', 'primary_seed']; delta = np.concatenate([values['secondary_seed']-values[c] for c in order], axis=1)
    assert delta.shape == (5000, 18)
    boot = paired_bootstrap(delta, 100000, 2026101963, check); ci = np.quantile(boot, [.025/18, 1-.025/18], axis=0).T
    replay = explicit_bootstrap(delta, 256, 2026101963, check); np.testing.assert_allclose(replay, boot[:256], atol=5e-14, rtol=0)
    np.save(OUT/'differences.f64.npy', delta); np.save(OUT/'bootstrap.f64.npy', boot); comparisons = []
    for i, control in enumerate(order):
        change = delta[:, i*9:i*9+9]; mean = change.mean(0); interval = ci[i*9:i*9+9]
        worst = macro(records['secondary_seed'], records[control]); boundary = {label: change[mask].mean(0).tolist() for label, mask in masks.items()}
        result = {'candidate': 'secondary_seed', 'control': control, 'difference': mean.tolist(), 'family95_intervals': interval.tolist(),
                  'minimum_cohort_macro_difference': worst, 'boundary_differences': boundary}
        if control == 'selected':
            gain = min(mean[[0, 4]]) >= .005 and min(interval[[0, 4], 0]) > 0
            keep = min(mean[[1, 2, 3, 5, 6, 7, 8]]) >= -.005 and worst >= -.01 and min(min(v) for v in boundary.values()) >= -.01
            result.update(tight_gain_passed=bool(gain), retention_passed=bool(keep), development_screen_passed=bool(gain and keep))
        else:
            keep = min(mean) >= -.005 and worst >= -.01 and min(min(v) for v in boundary.values()) >= -.01
            result.update(point_estimate_stability_passed=bool(keep), statistical_noninferiority_claim=False)
        comparisons.append(result)
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-start,
          'metrics': METRICS, 'means': {k: v.mean(0).tolist() for k, v in values.items()}, 'comparisons': comparisons,
          'family_size': 18, 'bootstrap_seed': 2026101963, 'bootstrap_draws': 100000,
          'bootstrap256draw_max_error': float(abs(replay-boot[:256]).max()),
          'boundary_counts': {k: int(v.sum()) for k, v in masks.items()},
          'development_screen_passed': comparisons[0]['development_screen_passed'],
          'point_estimate_stability_passed': comparisons[1]['point_estimate_stability_passed'],
          'fit_summary_sha256': sha(FIT/'summary.json'), 'confirmation_quality_opened': False,
          'final_test_queries_used': False, 'seed_selection_performed': False, 'production_promotion': False,
          'scope': 'One prespecified second fit seed with unchanged geometry/85%mixture, evaluated only on old development against incumbent and primary seed.18-metric family; primary-seed retention is a point-estimate diagnostic, not statistical noninferiority. Newconfirmation not reused; no best-seed choice.'})


if __name__ == '__main__':
    with threadpool_limits(limits=4): run()
