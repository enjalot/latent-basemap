"""Register one adaptive movement-dose comparison before generating new maps."""
import ast
import shutil
from cap4_2d_common import *


def run():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    if STUDY.exists() or CODE.exists():
        raise FileExistsError('Preserve the existing attempt')
    values = {key: np.full((17, 9), value, dtype=np.float64) for key, value in
              [('original0', 1), ('original2', 3), ('original4', 7),
               ('learned0', 5), ('learned2', 10), ('learned4', 16)]}
    np.testing.assert_array_equal(contrasts(values), np.tile(np.repeat([6, 4, 11, 15, 6, 9, 2], 9), (17, 1)))
    sample = np.random.default_rng(45).normal(size=(17, FAMILY))
    np.testing.assert_allclose(paired_bootstrap(sample, 73, SEED),
                              explicit_bootstrap(sample, 73, SEED), atol=2e-15, rtol=0)
    mean = np.zeros(9); mean[[0, 4]] = .01
    ci = np.column_stack([np.full(9, .001), np.full(9, .1)])
    assert screen(mean, ci, -.01, 'primary')['passed']
    for j in [0, 4]:
        fail = mean.copy(); fail[j] = np.nextafter(.01, -np.inf)
        assert not screen(fail, ci, -.01, 'primary')['passed']
        fail = mean.copy(); fail[j] = 0
        assert not screen(fail, ci, -.01, 'incremental')['passed']
        fail_ci = ci.copy(); fail_ci[j, 0] = 0
        assert not screen(mean, fail_ci, -.01, 'primary')['passed']
    for j in [1, 2, 3, 5, 6, 7, 8]:
        boundary = mean.copy(); boundary[j] = -.005
        assert screen(boundary, ci, -.01, 'primary')['passed']
        boundary[j] = np.nextafter(-.005, -np.inf)
        assert not screen(boundary, ci, -.01, 'primary')['passed']
    assert not screen(mean, ci, np.nextafter(-.01, -np.inf), 'primary')['passed']
    points, fractions = capped_coordinates(np.array([[0, 0], [1, -1], [2, 3], [4, 5]]),
        np.array([[3, 4], [1, -1], [5, 7], [10, 5]]), np.array([.5, 1, 0, 2]), 4.)
    np.testing.assert_array_equal(points, np.array([[1.2, 1.6], [1, -1], [2, 3], [10, 5]], dtype=np.float32))
    np.testing.assert_array_equal(fractions, [.4, 0, 0, 1])
    inputs = {}
    def bind(path, expected=None):
        digest = sha256(path)
        if expected is not None:
            assert digest == expected, str(path)
        inputs[str(path)] = digest
    for name in ['native-local-cap-v1', 'normalization-local-cap-v1']:
        prior = C/name; audit = read(prior/'result-audit.json')
        assert audit['status'] == 'passed' and not audit['final_test_queries_used']
        bind(prior/'summary.json', audit['summary_sha256'])
        bind(prior/'contract.json', read(prior/'summary.json')['contract_sha256'])
        bind(prior/'result-audit.json')
    for branch in ['original', 'learned']:
        item = paths(branch)
        for key in ['direct', 'mode', 'radius', 'anchors', 'cap2']:
            bind(item[key])
        for level, coordinate in [(0, item['direct']), (2, item['cap2'])]:
            folder = item[f'control{level}']; bind(folder/'complete.json')
            for panel in BUDGETS:
                record = read(folder/panel/'score.json')
                bind(coordinate, record['binding']['coordinate_sha256'])
                for filename in ['score.json', 'recall.f64.npy', 'continuity.f64.npy']:
                    bind(folder/panel/filename)
    item = paths('original'); radius = C/'native-local-cap-v1/radius-2d.json'
    bind(radius); receipt = read(radius)
    bind(item['radius'], receipt['radii_sha256']); bind(item['anchors'], receipt['anchor_coordinates_sha256'])
    mode_receipt = C/'native-anchor-placement-2m-v1/2d/placement-complete.json'
    bind(mode_receipt); receipt = read(mode_receipt)['binding']
    bind(item['mode'], receipt['coordinate_sha256']); bind(item['anchors'], receipt['anchor_coordinate_sha256'])
    item = paths('learned'); geometry = C/'normalization-local-cap-v1/geometry-2d'
    bind(geometry/'complete.json'); receipt = read(geometry/'complete.json')
    for name, digest in receipt['files'].items():
        bind(geometry/name, digest)
    bind(item['direct'], receipt['direct_coordinates_sha256']); bind(item['cap2'], receipt['coordinates_sha256'])
    for path in [C/'large-tsne-2m-v1/anchor_store_rows.u32.npy',
                 C/'density-2m-v1/reference_store_rows.u32.npy', C/'density-2m-v1/query_store_rows.u32.npy',
                 C/'density-2m-v1/query_source_rows.u32.npy', ROOT/'validation/query-metadata.json']:
        bind(path)
    for folder in [ROOT/'validation/source-truth', C/'density-2m-v1/source-truth']:
        bind(folder/'complete.json')
        for name, receipt in read(folder/'complete.json')['files'].items():
            bind(folder/name, receipt if isinstance(receipt, str) else receipt['sha256'])
    names = ['cap4_2d_common.py', 'prepare_cap4_2d.py', 'run_cap4_2d.py', 'audit_cap4_2d.py']
    for name in names:
        ast.parse(Path(__file__).with_name(name).read_text())
    disk_guard(ROOT, .25*2**30)
    STUDY.mkdir(); CODE.mkdir()
    for name in names:
        shutil.copyfile(Path(__file__).with_name(name), CODE/name)
    write_json(CODE/'manifest.json', {name: sha256(CODE/name) for name in names})
    write_json(STUDY/'contract.json', {'status': 'registered', 'created_utc': now(),
        'hypothesis': 'The 2D cap2 movement allowance may be too small to meet the tight-neighbor gain target.',
        'registration_timing': 'Adaptive after audited cap2 results, before any new cap4 coordinates or scores.',
        'dimensions': [2], 'new_multiplier': 4., 'existing_control_multipliers': [0., 2.],
        'branches': ['original native300K', 'whole learned-logit300K training branch'],
        'training_factor_caveat': 'Learned branch also changes noise and removes native fog/tanh; not an isolated normalization parameter effect.',
        'geometry': 'Reuse immutable direct, mode30 tau.05 no-jitter targets, and distance to the15th fixed training-anchor coordinate. Cap movement at4*radius; FP64 formula then FP32 output.',
        'contrasts': [{'candidate': a, 'control': b, 'kind': k} for a, b, k in DEFINITIONS],
        'metrics': METRICS, 'family_size': FAMILY, 'bootstrap_draws': DRAWS, 'bootstrap_seed': SEED,
        'uncertainty': 'Shared paired query resamples; percentile .025/63 and1-.025/63. Fixed fits, adaptive reused development queries; not seed uncertainty.',
        'primary': 'Both B15 gains>=.01 and both family lower bounds>0.',
        'incremental_against_own_cap2': 'Both B15 gains>0 and both family lower bounds>0; no extra1pp threshold.',
        'retention': 'All five broader recalls and both continuity differences>=-.005; all12 recall-budget field/decade/type macro differences>=-.01.',
        'candidate_decision': 'Original4 must pass its primary and incremental comparisons; learned4 must pass both primary comparisons and its incremental comparison. Cross-branch cap4 and incremental interaction are descriptive.',
        'interpretation': 'Movement-dose follow-up; does not retroactively change prior combination complementarity screen. No automatic promotion or further cap grid.',
        'input_sha256': inputs, 'dependency_manifests': {str(p): sha256(p/'manifest.json') for p in DEPENDENCIES},
        'window_seconds_including_audit': 600, 'cpu_threads': 4, 'rss_cap_gib': 4,
        'available_host_floor_gib': 16, 'free_disk_floor_gib': 150,
        'additional_storage_plan_gib': .25, 'campaign_storage_plan_gib': 172.80,
        'gpu_used': False, 'final_test_queries_used': False, 'full125m_projection_complete': False})
    write_json(STUDY/'math-qualification.json', {'status': 'passed',
        'hand_contrasts': True, 'explicit_bootstrap': True, 'decision_boundaries': True,
        'cap4_scalar_examples_including_zero_cases': True, 'new_quality_scores_computed': False})
    write_json(STUDY/'execution.json', {'status': 'prepared', 'created_utc': now(),
        'contract_sha256': sha256(STUDY/'contract.json'), 'manifest_sha256': sha256(CODE/'manifest.json'),
        'math_qualification_sha256': sha256(STUDY/'math-qualification.json')})
    print(read(STUDY/'execution.json'), flush=True)


if __name__ == '__main__':
    run()
