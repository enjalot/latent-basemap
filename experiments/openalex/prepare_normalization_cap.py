"""Register the combination before generating learned-anchor placement scores."""
import ast
import shutil
from normalization_cap_common import *


def run():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    if STUDY.exists() or CODE.exists():
        raise FileExistsError('Preserve the existing attempt')
    for path in [C/'native-local-cap-v1/result-audit.json',
                 C/'normalization-density-v1/result-audit.json',
                 C/'normalization-v1/comparison-audit.json']:
        assert read(path)['status'] == 'passed'
    # Independent hand-built contrasts and boundary decisions, before map generation.
    values = {f'{d}d-{name}': np.full((17, 9), value, dtype=np.float64)
              for d in [2, 3] for name, value in [('original-direct', 1),
                ('original-cap2', 3), ('learned-direct', 5), ('learned-cap2', 10)]}
    difference, definitions = contrasts(values)
    np.testing.assert_array_equal(difference, np.tile(np.repeat([5, 9, 7, 3]*2, 9), (17, 1)))
    sample = np.random.default_rng(41).normal(size=(17, FAMILY))
    np.testing.assert_allclose(paired_bootstrap(sample, 53, SEED),
                              explicit_bootstrap(sample, 53, SEED), atol=2e-15, rtol=0)
    base = np.zeros(9); base[[0, 4]] = .01
    ci = np.column_stack([np.full(9, .001), np.full(9, .1)])
    assert decision(base, ci, -.01, 'original-direct')['passed']
    for j in [0, 4]:
        fail = base.copy(); fail[j] = np.nextafter(.01, -np.inf)
        assert not decision(fail, ci, -.01, 'original-direct')['passed']
    complement = np.zeros(9); complement[[2, 7]] = .005; complement[[0, 4]] = -.005
    assert decision(complement, ci, -.01, 'original-cap2')['passed']
    for j in [2, 7]:
        fail = complement.copy(); fail[j] = np.nextafter(.005, -np.inf)
        assert not decision(fail, ci, -.01, 'original-cap2')['passed']
    inputs = dict(read(C/'native-local-cap-v1/contract.json')['input_sha256'])
    paths = [C/'native-local-cap-v1/contract.json', C/'native-local-cap-v1/summary.json',
        C/'native-local-cap-v1/result-audit.json', C/'normalization-v1/comparison-audit.json',
        C/'normalization-density-v1/result-audit.json',
        ROOT/'training/uniform-2000000/graph/store_rows.u32.npy',
        C/'large-tsne-2m-v1/placement-search/complete.json',
        C/'large-tsne-2m-v1/placement-search/nearest.u32.npy',
        C/'large-tsne-2m-v1/placement-search/cosine.f32.npy']
    for d in [2, 3]:
        fit = C/f'normalization-v1/fits/learned_logit-{d}d/u0300000'
        fit_receipt = read(fit/'complete.json')
        assert fit_receipt['completed_total'] == 300000 and fit_receipt['dimension'] == d
        assert fit_receipt['arm'] == 'learned_logit' and not fit_receipt['final_test_queries_used']
        for name in ['model.pt', 'evaluation.f32.npy']:
            checked(fit/name, fit_receipt['files'][name])
        paths += [fit/name for name in ['complete.json', 'model.pt', 'evaluation.f32.npy',
            'score.json', 'recall.f64.npy', 'continuity.json', 'continuity.f64.npy']]
        dense = C/f'normalization-density-v1/maps/learned_logit-{d}d'
        dense_receipt = read(dense/'complete.json')
        checked(fit/'complete.json', dense_receipt['fit_receipt_sha256'])
        checked(fit/'model.pt', dense_receipt['model_sha256'])
        checked(dense/'coordinates.f32.npy', dense_receipt['coordinate_sha256'])
        paths += [dense/'complete.json', dense/'coordinates.f32.npy']
        paths += list((C/f'normalization-density-v1/scores/learned_logit-{d}d').glob('*.*'))
        for folder in [C/f'native-local-cap-v1/control-{d}d', C/f'native-local-cap-v1/{d}d-cap200']:
            paths += [p for p in folder.rglob('*') if p.is_file()]
    for path in paths:
        inputs[str(path)] = sha256(path)
    search = C/'large-tsne-2m-v1/placement-search'
    lookup = read(search/'complete.json')
    checked(C/'large-tsne-2m-v1/anchor_store_rows.u32.npy', lookup['anchor_ids_sha256'])
    for name, digest in lookup['files'].items():
        checked(search/name, digest)
    inputs[str(ROOT/'candidate-pool/embeddings.f16.npy')] = '3405bf0e9992e00e66aae7dd15a5e3ae8636249e587be3cf8ace0c9c26121262'
    names = ['normalization_cap_common.py', 'prepare_normalization_cap.py',
             'run_normalization_cap.py', 'audit_normalization_cap.py']
    for name in names:
        ast.parse(Path(__file__).with_name(name).read_text())
    disk_guard(ROOT, 2**30)
    STUDY.mkdir(); CODE.mkdir()
    for name in names:
        shutil.copyfile(Path(__file__).with_name(name), CODE/name)
    write_json(CODE/'manifest.json', {name: sha256(CODE/name) for name in names})
    plan = {'status': 'registered', 'created_utc': now(), 'dimensions': [2, 3],
        'hypothesis': 'Learned normalization broad-recovery gains may complement cap2 local-placement gains; additivity is tested, not assumed.',
        'registration_timing': 'After normalization and native-cap development results, before any learned-anchor cap coordinates or scores. Adaptive reused development queries.',
        'models': 'Immutable learned_logit and original native300K endpoints, each trained on the same2M anchors.',
        'placement': 'Existing shared2M-anchor source lookup; mode30 tau.05, three mean shifts, bandwidth2*median nearest-other training-anchor spacing; no jitter.',
        'radius': 'FP64 distance from each learned direct point to its15th nearest learned training-anchor coordinate among all2M anchors.',
        'coordinate_rule': 'float32(direct + min(1,2*radius/norm(mode-direct))*(mode-direct)); zero displacement fraction0.',
        'cpu_projection': 'SourceFP16->normalizeFP32->FP16->FP32; batch4096, fourCPUthreads. Discard source mmap page mappings after each copied batch.',
        'multiplier': 2., 'references': [250000, 2000000], 'queries': 5000,
        'metrics': METRICS, 'contrasts': definitions, 'bootstrap_family_size': FAMILY,
        'bootstrap_resamples': DRAWS, 'bootstrap_seed': SEED,
        'uncertainty': 'Shared paired-query resamples; Bonferroni percentile .025/72 and1-.025/72. Conditional on fixed fits and reused dev queries; not seed uncertainty.',
        'primary_screen_against_both_direct_controls': {'both_B15_gain_min': .01, 'both_B15_family_lower_gt': 0,
            'wider_max_loss': .005, 'continuity_max_loss': .005, 'all12budget_cohort_macro_max_loss': .01},
        'additional_complementarity_screen_against_original_cap2': {'original_B2000_and_dense_B16000_gain_min': .005,
            'both_broad_gain_family_lower_gt': 0, 'both_B15_max_loss': .005,
            'other_wide_continuity_and_cohort_retention': 'same as primary screen'},
        'decision': 'A combined candidate must pass all three comparisons. Interaction descriptive within the same72-contrast family. No automatic promotion.',
        'scope': 'Only cap2 in both dimensions; no new cap grid, no unbounded-mode scoring, no final-test access.',
        'input_sha256': inputs,
        'dependency_manifests': {str(p): sha256(p/'manifest.json') for p in DEPENDENCIES},
        'cpu_threads': 4, 'rss_cap_gib': 4, 'window_seconds_including_preflight_and_audit': 1800,
        'available_host_floor_gib': 16, 'free_disk_floor_gib': 150,
        'additional_storage_plan_gib': 1., 'campaign_storage_plan_gib': 169.55,
        'gpu_used': False, 'final_test_queries_used': False, 'full125m_projection_complete': False}
    write_json(STUDY/'contract.json', plan)
    write_json(STUDY/'math-qualification.json', {'status': 'passed', 'contrasts_match_hand_calculation': True,
        'paired_bootstrap_matches_explicit_indexing': True, 'screen_boundaries': 'passed', 'quality_scores_computed': False})
    write_json(STUDY/'execution.json', {'status': 'prepared', 'created_utc': now(),
        'contract_sha256': sha256(STUDY/'contract.json'), 'manifest_sha256': sha256(CODE/'manifest.json'),
        'math_qualification_sha256': sha256(STUDY/'math-qualification.json')})
    print({'study': str(STUDY), 'contract_sha256': sha256(STUDY/'contract.json'),
           'manifest_sha256': sha256(CODE/'manifest.json')}, flush=True)


if __name__ == '__main__':
    run()
