"""Entire old development panel, one85% candidate and the original27metric family."""
import time
from threadpoolctl import threadpool_limits
from openalex_evaluation import *
from openalex_full3d_common import begin, wait, PROTOCOL_SHA, INSERT, SEARCH, SCORES

OUT = SCORES


def run():
    queued = time.monotonic(); wait(INSERT); begin(OUT, 'scores'); start = time.monotonic()
    for directory in DEPENDENCIES:
        for name, digest in read(C/directory/'manifest.json').items(): checked(C/directory/name, digest)
    metadata = read(ROOT/'validation/query-metadata.json'); np.testing.assert_array_equal([r['store_row'] for r in metadata], np.arange(250000, 255000))
    truths = {'original250k': truth_arrays(ROOT/'validation/source-truth'), 'density2m': truth_arrays(C/'density-2m-v1/source-truth', nested=True)}
    values = {}; records = {}
    for case, (path, folder) in controls(3).items():
        checked(path, read(folder/'original250k/score.json')['binding']['coordinate_sha256'])
        values[case], records[case], _ = verify_metrics(folder, np.load(path), metadata, truths, check)
    base = np.load(controls(3)['native'][0])
    write(OUT/'quality-opened.json', {'utc': now(), 'protocol_sha256': PROTOCOL_SHA, 'candidate': 'selected085', 'development_only': True})
    for case in ['local100', 'selected085']:
        path = INSERT/f'maps/{case}/coordinates.f32.npy'; rec = read(path.parent/'complete.json'); checked(path, rec['coordinate_sha256'])
        assert rec['all2005000_rows_covered_once']; points = np.load(path)
        assert np.linalg.norm(points.astype(np.float64)-base, axis=1).max() <= 5
        folder = OUT/'scores'/case; folder.mkdir(parents=True)
        values[case], records[case] = score(points, folder, {'coordinate_sha256': sha(path), 'map_receipt_sha256': sha(path.parent/'complete.json')}, metadata, truths, check)
        np.save(folder/'values.f64.npy', values[case])
        write(folder/'complete.json', {'status': 'complete', 'utc': now(), 'values_sha256': sha(folder/'values.f64.npy'), 'coordinate_sha256': sha(path),
              'scores': {panel: sha(folder/panel/'score.json') for panel in BUDGETS}})
    centers = np.load(C/'hierarchical-preflight-v1/centers-3d.f64.npy')
    dist = np.sort(np.linalg.norm(base[-5000:].astype(np.float64)[:, None]-centers, axis=2), axis=1)
    seam = dist[:, 0] > .8*dist[:, 1]; masks = {'seam': seam, 'interior': ~seam}; assert all(v.any() for v in masks.values())
    order = ['selected', 'affine4M', 'native']; delta = np.concatenate([values['selected085']-values[c] for c in order], axis=1)
    assert delta.shape == (5000, 27)
    boot = paired_bootstrap(delta, 100000, 2026101972, check); ci = np.quantile(boot, [.025/27, 1-.025/27], axis=0).T
    replay = explicit_bootstrap(delta, 256, 2026101972, check); np.testing.assert_allclose(replay, boot[:256], atol=5e-14, rtol=0)
    np.save(OUT/'differences.f64.npy', delta); np.save(OUT/'bootstrap.f64.npy', boot); comparisons = []
    for i, control in enumerate(order):
        change = delta[:, i*9:i*9+9]; mean = change.mean(0); interval = ci[i*9:i*9+9]
        worst = macro(records['selected085'], records[control]); boundary = {label: change[mask].mean(0).tolist() for label, mask in masks.items()}
        gain = min(mean[[0, 4]]) >= .005 and min(interval[[0, 4], 0]) > 0
        keep = min(mean[[1, 2, 3, 5, 6, 7, 8]]) >= -.005 and worst >= -.01 and min(min(v) for v in boundary.values()) >= -.01
        comparisons.append({'candidate': 'selected085', 'control': control, 'difference': mean.tolist(), 'family95_intervals': interval.tolist(),
              'minimum_cohort_macro_difference': worst, 'boundary_differences': boundary, 'tight_gain_passed': bool(gain),
              'retention_passed': bool(keep), 'development_screen_passed': bool(gain and keep)})
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-queued, 'active_seconds': time.monotonic()-start,
          'metrics': METRICS, 'means': {k: v.mean(0).tolist() for k, v in values.items()}, 'comparisons': comparisons,
          'family_size': 27, 'bootstrap_seed': 2026101972, 'bootstrap_draws': 100000, 'bootstrap256draw_max_error': float(abs(replay-boot[:256]).max()),
          'boundary_counts': {k: int(v.sum()) for k, v in masks.items()}, 'development_screen_passed': comparisons[0]['development_screen_passed'],
          'purelocal_minus_incumbent_descriptive': (values['local100']-values['selected']).mean(0).tolist(),
          'insert_summary_sha256': sha(INSERT/'summary.json'), 'protocol_sha256': PROTOCOL_SHA,
          'new_confirmation_admission_requires_independent_audit': True, 'new_confirmation_used': False, 'final_test_queries_used': False,
          'production_promotion': False, 'scope': 'Prospectively admitted all128window3D replication on unchanged5000olddevelopment queries and250K/2Mreference panels.85%candidate only; purelocal descriptive.27metric simultaneous family, originalincumbent tight/broad/cohort/seam/cap gates. Retention is a point tolerance, not statistical noninferiority.'})


if __name__ == '__main__':
    with threadpool_limits(limits=4): run()
