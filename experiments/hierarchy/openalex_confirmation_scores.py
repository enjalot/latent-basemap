"""One frozen OpenAlex2D candidate on prospective identities, without reselection."""
import time
from threadpoolctl import threadpool_limits
from openalex_evaluation import *
from openalex_confirmation_metrics import score as fresh_score, TRUTH

OUT = H/'openalex-confirmation-scores-v1'
ROLES = H/'openalex-confirmation-roles-v1'
LOCAL = H/'openalex-confirmation-local-v2'
PARENT = H/'openalex-confirmation-incumbent-v2'
NATIVE = H/'openalex-confirmation-native-v1'


def run():
    start = time.monotonic(); plan = read(H/'openalex-confirmation-score-intent-v1.json'); write(OUT/'contract.json', plan)
    while not (LOCAL/'terminal.json').exists(): check(); time.sleep(5)
    assert read(LOCAL/'terminal.json')['status'] == 'complete'
    for path, digest in plan['input_sha256'].items(): checked(path, digest)
    for directory in DEPENDENCIES:
        for name, digest in read(C/directory/'manifest.json').items(): checked(C/directory/name, digest)
    for folder in [ROLES, LOCAL, PARENT, NATIVE]:
        for name, digest in read(folder/'summary.json')['files'].items(): checked(folder/name, digest)
    selection = read(H/'openalex-confirmation-selection-v1.json'); assert selection['candidate'] == 'selected085' and selection['dimension'] == 2
    assert selection['bootstrap_seed'] == 2026101960 and selection['no_reuse_for_tuning']
    metadata = read(ROLES/'query-metadata.json'); ids = np.load(ROLES/'query_store_rows.u32.npy'); sourceids = np.load(ROLES/'query_source_rows.u32.npy')
    np.testing.assert_array_equal([r['store_row'] for r in metadata], ids); np.testing.assert_array_equal([r['row'] for r in metadata], sourceids)
    assert len(ids) == 5000 and np.all(ids >= 260000)
    references = np.load(C/'density-2m-v1/reference_store_rows.u32.npy'); assert not np.intersect1d(ids, references).size
    truths = {}
    for panel in BUDGETS:
        folder = TRUTH/panel; record = read(folder/'complete.json'); assert record['status'] == 'complete'
        assert record['query_role_sha256'] == sha(ROLES/'query_store_rows.u32.npy')
        for name, digest in record['files'].items(): checked(folder/name, digest)
        truths[panel] = tuple(np.load(folder/name) for name in ['offsets.u64.npy', 'reference_indices.u32.npy', 'mass.f64.npy'])
    originals = {case: path for case, (path, _) in controls(2).items()}
    originals.update(selected085=H/'openalex-placement-mix-v1/maps/selected085/coordinates.f32.npy',
                     provider=C/'density-2m-v1/maps/provider/coordinates.f32.npy')
    queries = {'native': np.load(NATIVE/'native-2d.f32.npy'), 'affine4M': np.load(PARENT/'affine4M-2d.f32.npy'),
               'selected': np.load(PARENT/'selected-2d.f32.npy'), 'selected085': np.load(LOCAL/'selected085-2d.f32.npy')}
    atlas = ROOT/'supplied-atlas/coordinates.f32.npy'; external = read(H/'openalex-confirmation-external-comparison-v1.json')
    for path, digest in external['input_sha256'].items(): checked(path, digest)
    queries['provider'] = np.load(atlas, mmap_mode='r')[sourceids]
    maps = {}; points_by_case = {}
    for case in ['native', 'affine4M', 'selected', 'selected085', 'provider']:
        check(); source = originals[case]; folder = OUT/'maps'/case; folder.mkdir(parents=True)
        path = folder/'coordinates.f32.npy'; points = np.lib.format.open_memmap(path, mode='w+', dtype=np.float32, shape=(2005000, 2))
        points[:2000000] = np.load(source, mmap_mode='r')[:2000000]; points[2000000:] = queries[case]
        assert np.isfinite(points).all(); points.flush()
        binding = {'coordinate_sha256': sha(path), 'source_reference_map_sha256': sha(source),
                   'reference_store_rows_sha256': sha(C/'density-2m-v1/reference_store_rows.u32.npy'),
                   'query_ids_sha256': sha(ROLES/'query_store_rows.u32.npy'), 'query_source_ids_sha256': sha(ROLES/'query_source_rows.u32.npy'),
                   'selection_receipt_sha256': sha(H/'openalex-confirmation-selection-v1.json'),
                   'dimension': 2, 'kind': case, 'prospective_confirmation': True}
        write(folder/'complete.json', {'status': 'complete', 'utc': now(), **binding, 'final_test_queries_used': False})
        maps[case] = binding; points_by_case[case] = points
    for case in ['affine4M', 'selected', 'selected085']:
        assert np.linalg.norm(points_by_case[case].astype(np.float64)-points_by_case['native'], axis=1).max() <= 5
    # Preserve an explicit timestamp before the first new map metric is computed.
    opened = {'status': 'opening_frozen_confirmation', 'utc': now(), 'candidate': 'selected085', 'dimension': 2,
              'selection_receipt_sha256': sha(H/'openalex-confirmation-selection-v1.json'),
              'score_contract_sha256': sha(OUT/'contract.json'), 'query_role_sha256': sha(ROLES/'summary.json'), 'no_reselection': True}
    write(OUT/'quality-opened.json', opened); values = {}; records = {}
    for case, points in points_by_case.items():
        check(); folder = OUT/'scores'/case; folder.mkdir(parents=True)
        write(OUT/'progress.json', {'status': 'scoring_frozen_confirmation', 'utc': now(), 'case': case})
        values[case], records[case] = fresh_score(points, folder, maps[case], metadata, truths, check)
        np.save(folder/'values.f64.npy', values[case])
        write(folder/'complete.json', {'status': 'complete', 'utc': now(), 'values_sha256': sha(folder/'values.f64.npy'),
              'coordinate_sha256': maps[case]['coordinate_sha256'], 'scores': {p: sha(folder/p/'score.json') for p in BUDGETS}})
    centers = np.load(C/'hierarchical-preflight-v1/centers-2d.f64.npy')
    distance = np.sort(np.linalg.norm(queries['native'].astype(np.float64)[:, None]-centers, axis=2), axis=1)
    seam = distance[:, 0] > .8*distance[:, 1]; masks = {'seam': seam, 'interior': ~seam}
    controls_order = ['selected', 'affine4M', 'native']
    delta = np.concatenate([values['selected085']-values[case] for case in controls_order], axis=1); assert delta.shape == (5000, 27)
    boot = paired_bootstrap(delta, 100000, selection['bootstrap_seed'], check)
    ci = np.quantile(boot, [.025/27, 1-.025/27], axis=0).T
    replay = explicit_bootstrap(delta, 256, selection['bootstrap_seed'], check); np.testing.assert_allclose(replay, boot[:256], atol=5e-14, rtol=0)
    np.save(OUT/'differences.f64.npy', delta); np.save(OUT/'bootstrap.f64.npy', boot); comparisons = []
    for i, control in enumerate(controls_order):
        change = delta[:, i*9:i*9+9]; mean = change.mean(0); interval = ci[i*9:i*9+9]
        worst = macro(records['selected085'], records[control]); boundary = {name: change[mask].mean(0).tolist() for name, mask in masks.items()}
        gain = min(mean[[0, 4]]) >= .005 and min(interval[[0, 4], 0]) > 0
        keep = min(mean[[1, 2, 3, 5, 6, 7, 8]]) >= -.005 and worst >= -.01 and min(min(v) for v in boundary.values()) >= -.01
        comparisons.append({'candidate': 'selected085', 'control': control, 'difference': mean.tolist(), 'family95_intervals': interval.tolist(),
              'minimum_cohort_macro_difference': worst, 'boundary_differences': boundary, 'tight_gain_passed': bool(gain),
              'retention_passed': bool(keep), 'confirmation_screen_passed': bool(gain and keep)})
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-start,
          'means': {name: array.mean(0).tolist() for name, array in values.items()}, 'metrics': METRICS, 'comparisons': comparisons,
          'family_size': 27, 'bootstrap_seed': selection['bootstrap_seed'], 'bootstrap_draws': 100000,
          'bootstrap256draw_max_error': float(abs(replay-boot[:256]).max()), 'boundary_counts': {name: int(mask.sum()) for name, mask in masks.items()},
          'external_descriptive_differences': {case: (values[case]-values['provider']).mean(0).tolist() for case in ['selected085', 'selected']},
          'provider_training_membership_unknown': True, 'confirmation_screen_passed': comparisons[0]['confirmation_screen_passed'],
          'selection_unchanged': True, 'quality_opened_receipt_sha256': sha(OUT/'quality-opened.json'), 'maps': maps,
          'confirmation_quality_opened': True, 'final_test_queries_used': False, 'production_promotion': False,
          'scope': 'One prespecified2D85%local/15%incumbent candidate, new5K unused identities, unchanged250K/2M references and all original gates. Only comparison against incumbent decides primary confirmation. Native/affine are additional fixed controls; provider is descriptive with unknown fitting membership. No reselection, no final test. Independent audit and seed stability remain separate requirements.'})


if __name__ == '__main__':
    with threadpool_limits(limits=4): run()
