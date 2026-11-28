"""Frozen-family evaluation of local UMAP insertion and source-neighbor routing."""
import time
from threadpoolctl import threadpool_limits
from openalex_evaluation import *

OUT = H/'openalex-local-scores-v1'
MAPS = H/'openalex-local-insert-v1'
CASES = ['geometry', 'sourcevote']


def progress(status, **kw):
    write(OUT/'progress.json', {'status': status, 'utc': now(), **kw})


def run():
    started = time.monotonic(); plan = read(H/'openalex-local-score-intent-v1.json'); write(OUT/'contract.json', plan)
    while not (MAPS/'terminal.json').exists():
        check(); progress('waiting_for_local_insertion'); time.sleep(5)
    assert read(MAPS/'terminal.json')['status'] == 'complete'
    for path, digest in plan['input_sha256'].items(): checked(path, digest)
    for directory in DEPENDENCIES:
        for name, digest in read(C/directory/'manifest.json').items(): checked(C/directory/name, digest)
    metadata = read(ROOT/'validation/query-metadata.json')
    np.testing.assert_array_equal([r['store_row'] for r in metadata], np.arange(250000, 255000))
    np.testing.assert_array_equal([r['row'] for r in metadata], np.load(C/'density-2m-v1/query_source_rows.u32.npy'))
    truths = {'original250k': truth_arrays(ROOT/'validation/source-truth'),
              'density2m': truth_arrays(C/'density-2m-v1/source-truth', nested=True)}
    values = {}; records = {}
    for control, (path, folder) in controls(2).items():
        check(); points = np.load(path)
        checked(path, read(folder/'original250k/score.json')['binding']['coordinate_sha256'])
        values[control], records[control], _ = verify_metrics(folder, points, metadata, truths, check)
    base = np.load(controls(2)['native'][0])
    for case in CASES:
        check(); progress('scoring_local_insertion', case=case)
        path = MAPS/f'maps/{case}/coordinates.f32.npy'; rec = read(path.parent/'complete.json')
        checked(path, rec['coordinate_sha256']); points = np.load(path)
        assert points.shape == base.shape and np.linalg.norm(points.astype(np.float64)-base, axis=1).max() <= 5.
        folder = OUT/'scores'/case; folder.mkdir(parents=True)
        values[case], records[case] = score(points, folder,
            {'coordinate_sha256': sha(path), 'map_receipt_sha256': sha(path.parent/'complete.json')}, metadata, truths, check)
        np.save(folder/'values.f64.npy', values[case])
        write(folder/'complete.json', {'status': 'complete', 'utc': now(), 'values_sha256': sha(folder/'values.f64.npy'),
              'coordinate_sha256': sha(path), 'scores': {p: sha(folder/p/'score.json') for p in BUDGETS}})
    centers = np.load(C/'hierarchical-preflight-v1/centers-2d.f64.npy')
    distances = np.sort(np.linalg.norm(base[-5000:].astype(np.float64)[:, None]-centers, axis=2), axis=1)
    seam = distances[:, 0] > .8*distances[:, 1]; masks = {'seam': seam, 'interior': ~seam}
    specs = [(case, control) for case in CASES for control in CONTROLS]
    delta = np.concatenate([values[case]-values[control] for case, control in specs], axis=1)
    assert delta.shape == (5000, 54); seed = plan['bootstrap_seed']; progress('bootstrap')
    boot = paired_bootstrap(delta, 100000, seed, check)
    ci = np.quantile(boot, [.025/54, 1-.025/54], axis=0).T
    replay = explicit_bootstrap(delta, 256, seed, check)
    np.testing.assert_allclose(replay, boot[:256], atol=5e-14, rtol=0)
    np.save(OUT/'differences.f64.npy', delta); np.save(OUT/'bootstrap.f64.npy', boot)
    comparisons = []
    for i, (case, control) in enumerate(specs):
        change = delta[:, i*9:i*9+9]; mean = change.mean(0); interval = ci[i*9:i*9+9]
        worst = macro(records[case], records[control])
        boundary = {name: change[mask].mean(0).tolist() for name, mask in masks.items()}
        gain = min(mean[[0, 4]]) >= .005 and min(interval[[0, 4], 0]) > 0
        keep = min(mean[[1, 2, 3, 5, 6, 7, 8]]) >= -.005 and worst >= -.01 and min(min(v) for v in boundary.values()) >= -.01
        comparisons.append({'candidate': case, 'control': control, 'difference': mean.tolist(),
              'family95_intervals': interval.tolist(), 'minimum_cohort_macro_difference': worst,
              'boundary_differences': boundary, 'tight_gain_passed': bool(gain), 'retention_passed': bool(keep),
              'screen_passed': bool(gain and keep)})
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-started,
          'means': {name: array.mean(0).tolist() for name, array in values.items()}, 'comparisons': comparisons,
          'family_size': 54, 'bootstrap_seed': seed, 'bootstrap_draws': 100000,
          'bootstrap256draw_max_error': float(abs(replay-boot[:256]).max()),
          'sourcevote_minus_geometry_descriptive_difference': (values['sourcevote']-values['geometry']).mean(0).tolist(),
          'boundary_counts': {name: int(mask.sum()) for name, mask in masks.items()},
          'map_summary_sha256': sha(MAPS/'summary.json'), 'final_test_queries_used': False,
          'new_confirmation_used': False, 'production_promotion': False,
          'scope': 'Sameold5Kdevelopment/twofixedreferencepopulations. Twofrozenroutes/localUMAPinsertionversusselected,4Maffine,native;54primaryfamily. Anycandidate needs alloriginaltight/broad/cohort/boundarygates and laterindependentconfirmation.'})


if __name__ == '__main__':
    with threadpool_limits(limits=4): run()
