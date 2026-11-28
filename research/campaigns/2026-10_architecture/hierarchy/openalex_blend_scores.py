"""A prespecified geometric blend of strong OpenAlex and local-placement maps."""
import time
from threadpoolctl import threadpool_limits
from openalex_evaluation import *

OUT = H/'openalex-local-blend-v1'
PLAN = H/'openalex-local-blend-intent-v1.json'
LOCAL = H/'openalex-local-insert-v1/maps/geometry'
CASES = {'blend025': .25, 'blend050': .5, 'blend075': .75}
SCOPE = 'Three prespecified constant-coordinate mixtures of selected2D and geometric local-insertion2D. Same2M map references/old5K development, unchanged tight,broad,cohort,seam gates. Geometry endpoint is a descriptive tradeoff control; only selected is incumbent. Development qualification still needs fresh independent confirmation.'


def proposal(case, weight, incumbent, local, base):
    return ((1-weight)*incumbent.astype(np.float64)+weight*local.astype(np.float64)).astype(np.float32), {
        'local_weight': weight, 'selected_weight': 1-weight, 'query_dependent_weights': False}


def extra_controls(): return {}


def run():
    started = time.monotonic(); plan = read(PLAN); write(OUT/'contract.json', plan)
    for path, digest in plan['input_sha256'].items(): checked(path, digest)
    assert read(H/'openalex-local-audit-v1/summary.json')['all_gates_reproduced']
    for directory in DEPENDENCIES:
        for name, digest in read(C/directory/'manifest.json').items(): checked(C/directory/name, digest)
    metadata = read(ROOT/'validation/query-metadata.json')
    np.testing.assert_array_equal([r['store_row'] for r in metadata], np.arange(250000, 255000))
    np.testing.assert_array_equal([r['row'] for r in metadata], np.load(C/'density-2m-v1/query_source_rows.u32.npy'))
    truths = {'original250k': truth_arrays(ROOT/'validation/source-truth'), 'density2m': truth_arrays(C/'density-2m-v1/source-truth', nested=True)}
    values = {}; records = {}
    for control, (path, folder) in controls(2).items():
        check(); points = np.load(path); checked(path, read(folder/'original250k/score.json')['binding']['coordinate_sha256'])
        values[control], records[control], _ = verify_metrics(folder, points, metadata, truths, check)
    local = np.load(LOCAL/'coordinates.f32.npy'); checked(LOCAL/'coordinates.f32.npy', read(LOCAL/'complete.json')['coordinate_sha256'])
    values['geometry'], records['geometry'], _ = verify_metrics(H/'openalex-local-scores-v1/scores/geometry', local, metadata, truths, check)
    for name, (path, score_folder) in extra_controls().items():
        values[name], records[name], _ = verify_metrics(score_folder, np.load(path), metadata, truths, check)
    base = np.load(controls(2)['native'][0]); incumbent = np.load(controls(2)['selected'][0])
    assert local.shape == incumbent.shape == base.shape
    for weight, expected in [(0., incumbent), (1., local)]:
        reconstructed = ((1-weight)*incumbent.astype(np.float64)+weight*local.astype(np.float64)).astype(np.float32)
        np.testing.assert_array_equal(reconstructed, expected)
    for case, weight in CASES.items():
        check(); tick = time.monotonic(); folder = OUT/'maps'/case; folder.mkdir(parents=True)
        proposed, construction = proposal(case, weight, incumbent, local, base)
        points, active = totalcap(base, proposed)
        np.testing.assert_allclose(scalar_cap(base, proposed), points, atol=2e-6, rtol=1e-7)
        assert np.linalg.norm(points.astype(np.float64)-base, axis=1).max() <= 5
        np.save(folder/'coordinates.f32.npy', points)
        write(folder/'complete.json', {'status': 'complete', 'utc': now(), 'dimension': 2,
              **construction, 'rows': len(points),
              'coordinate_sha256': sha(folder/'coordinates.f32.npy'), 'native_cap5_active': int(active.sum()),
              'selected_coordinate_sha256': sha(controls(2)['selected'][0]), 'local_coordinate_sha256': sha(LOCAL/'coordinates.f32.npy'),
              'per_row_quality_dependent_weights': False,
              'followup_motivated_by_prior_development_results': True, 'final_test_queries_used': False})
        score_folder = OUT/'scores'/case; score_folder.mkdir(parents=True)
        values[case], records[case] = score(points, score_folder,
            {'coordinate_sha256': sha(folder/'coordinates.f32.npy'), 'map_receipt_sha256': sha(folder/'complete.json')}, metadata, truths, check)
        np.save(score_folder/'values.f64.npy', values[case])
        write(score_folder/'complete.json', {'status': 'complete', 'utc': now(),
              'values_sha256': sha(score_folder/'values.f64.npy'), 'coordinate_sha256': sha(folder/'coordinates.f32.npy'),
              'scores': {p: sha(score_folder/p/'score.json') for p in BUDGETS}})
        write(OUT/'progress.json', {'status': 'scoring_fixed_blends', 'utc': now(), 'completed_case': case, 'seconds': time.monotonic()-tick})
    centers = np.load(C/'hierarchical-preflight-v1/centers-2d.f64.npy')
    distances = np.sort(np.linalg.norm(base[-5000:].astype(np.float64)[:, None]-centers, axis=2), axis=1)
    seam = distances[:, 0] > .8*distances[:, 1]; masks = {'seam': seam, 'interior': ~seam}
    specs = [(case, control) for case in CASES for control in ['selected', 'geometry']]
    family = 9*len(specs)
    delta = np.concatenate([values[case]-values[control] for case, control in specs], axis=1); assert delta.shape == (5000, family)
    boot = paired_bootstrap(delta, 100000, plan['bootstrap_seed'], check)
    ci = np.quantile(boot, [.025/family, 1-.025/family], axis=0).T
    replay = explicit_bootstrap(delta, 256, plan['bootstrap_seed'], check); np.testing.assert_allclose(replay, boot[:256], atol=5e-14, rtol=0)
    np.save(OUT/'differences.f64.npy', delta); np.save(OUT/'bootstrap.f64.npy', boot)
    comparisons = []
    for i, (case, control) in enumerate(specs):
        change = delta[:, i*9:i*9+9]; mean = change.mean(0); interval = ci[i*9:i*9+9]
        worst = macro(records[case], records[control]); boundary = {name: change[mask].mean(0).tolist() for name, mask in masks.items()}
        gain = min(mean[[0, 4]]) >= .005 and min(interval[[0, 4], 0]) > 0
        keep = min(mean[[1, 2, 3, 5, 6, 7, 8]]) >= -.005 and worst >= -.01 and min(min(v) for v in boundary.values()) >= -.01
        comparisons.append({'candidate': case, 'control': control, 'difference': mean.tolist(), 'family95_intervals': interval.tolist(),
              'minimum_cohort_macro_difference': worst, 'boundary_differences': boundary, 'tight_gain_passed': bool(gain),
              'retention_passed': bool(keep), 'screen_passed': bool(gain and keep)})
    admitted = [r['candidate'] for r in comparisons if r['control'] == 'selected' and r['screen_passed']]
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-started,
          'means': {name: array.mean(0).tolist() for name, array in values.items()}, 'comparisons': comparisons,
          'family_size': family, 'bootstrap_seed': plan['bootstrap_seed'], 'bootstrap_draws': 100000,
          'bootstrap256draw_max_error': float(abs(replay-boot[:256]).max()), 'boundary_counts': {name: int(mask.sum()) for name, mask in masks.items()},
          'admitted_on_development_only': admitted, 'final_test_queries_used': False, 'new_confirmation_used': False, 'production_promotion': False,
          'scope': SCOPE})


if __name__ == '__main__':
    with threadpool_limits(limits=4): run()
