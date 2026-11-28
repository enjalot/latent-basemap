"""Register one fixed placement change, with direct and retained-map controls."""
from mode_common import *


def run():
    started = time.monotonic()
    guard(started)
    assert not STUDY.exists() and not CODE.exists()
    assert read(DIAGNOSTIC / 'terminal.json')['status'] == 'complete_and_audited'
    assert read(DIAGNOSTIC / 'result-audit.json')['summary_sha256'] == sha256(DIAGNOSTIC / 'summary.json')
    inputs = [DIAGNOSTIC / n for n in ['contract.json', 'summary.json', 'result-audit.json', 'terminal.json']]
    inputs += [SEARCH / n for n in ['complete.json', 'nearest.u32.npy', 'cosine.f32.npy']]
    inputs += [ROOT / 'training/uniform-2000000/graph/store_rows.u32.npy',
               C / 'large-tsne-2m-v1/graph/contract.json', C / 'density-2m-v1/contract.json',
               C / 'density-2m-v1/reference_store_rows.u32.npy', C / 'density-2m-v1/query_store_rows.u32.npy',
               C / 'density-2m-v1/query_source_rows.u32.npy', ROOT / 'validation/query-metadata.json',
               ROOT / 'validation/source-truth/complete.json', C / 'density-2m-v1/source-truth/complete.json']
    for dimension in [2, 3]:
        p = paths(dimension)
        inputs += [p['native'], p['direct'], p['incumbent'], p['incumbent_receipt'],
                   p['prior'] / 'contract.json', p['prior'] / 'initialization.f64.npy',
                   p['snapshot'] / 'anchors.f64.npy', p['snapshot'] / 'complete.json',
                   TRAIN / f'native-{dimension}d-complete.json']
        receipt = read(p['snapshot'] / 'complete.json')
        assert receipt['completed_updates'] == (50 if dimension == 2 else 200)
        assert sha256(p['snapshot'] / 'anchors.f64.npy') == receipt['coordinate_sha256']
        assert sha256(p['incumbent']) == read(p['incumbent_receipt'])['coordinate_sha256']
        assert sha256(p['native']) == read(TRAIN / f'native-{dimension}d-complete.json')['files'][p['native'].name]
        assert sha256(p['prior'] / 'initialization.f64.npy') == read(p['prior'] / 'contract.json')['initialization_sha256']
        for folder in [p['direct_scores'], p['incumbent_scores']]:
            inputs += [folder / panel / name for panel in ['original250k', 'density2m']
                       for name in ['score.json', 'recall.f64.npy', 'continuity.f64.npy']]
    for name in ['nearest.u32.npy', 'cosine.f32.npy']:
        assert sha256(SEARCH / name) == read(SEARCH / 'complete.json')['files'][name]
    assert sha256(ROOT / 'training/uniform-2000000/graph/store_rows.u32.npy') == read(C / 'large-tsne-2m-v1/graph/contract.json')['anchor_ids_sha256']
    dependencies = {}
    for folder in DEPENDENCIES:
        for name, expected in read(folder / 'manifest.json').items():
            assert sha256(folder / name) == expected
        dependencies[str(folder)] = sha256(folder / 'manifest.json')
    qualification = fixtures()
    # Hash every required input before creating the immutable registration.
    digests = {str(path): sha256(path) for path in sorted(set(inputs))}
    STUDY.mkdir()
    CODE.mkdir()
    for source in Path(__file__).parent.glob('*.py'):
        shutil.copy2(source, CODE / source.name)
    write_json(CODE / 'manifest.json', {p.name: sha256(p) for p in sorted(CODE.glob('*.py'))})
    plan = {'status': 'registered', 'registered_utc': now(), 'dimensions': [2, 3],
        'purpose': 'Test absolute density-mode placement on short-refined anchors after the fitted/unseen diagnostic',
        'fixed_anchor_steps': {'2d': 50, '3d': 200}, 'new_fits': 0,
        'reference_frame': 'native + (refined - initial) / original scale, FP64',
        'placement': 'same30 source neighbors; tau0.05; start at highest Gaussian density anchor; three mean shifts; no jitter',
        'bandwidth': 'twice median Euclidean nearest-other spacing over all2M actual refined anchors in native frame',
        'bandwidth_selection_uses_development_quality': False, 'total_cap': 5,
        'candidate': 'mode followed by final radial displacement cap5 from direct native map',
        'controls': CONTROLS, 'uncapped_control': 'diagnostic only; cannot be selected; no noninferiority requirement against it',
        'metrics': METRICS, 'family_size': 54, 'bootstrap_resamples': 100000, 'bootstrap_seed': 2026101803,
        'quality_rule': {'direct_tight_point_gain_min': .01, 'incumbent_tight_point_gain_min': .005,
                         'both_tight_family95_lower_bounds_positive': True,
                         'other7_point_difference_min': -.005, 'minimum_cohort_macro_difference': -.01,
                         'maximum_actual_stored_displacement': 5, 'pass_both_controls': True},
        'qualification': 'independent scalar mode/cap fixtures; all-row bound/cap checks; exhaustive spacing witnesses; independent score/bootstrap replay',
        'interpretation': 'reused-development follow-up; not final confirmation or a pure causal placement-only estimate of prior train/unseen gap',
        'no_automatic_extension_or_cap_bandwidth_sweep': True,
        'cpu_threads': 4, 'elapsed_cap_seconds': 3600, 'maximum_rss_gib': 12,
        'minimum_available_host_gib': 16, 'minimum_free_disk_gib': 150,
        'additional_storage_plan_gib': .5, 'final_test_queries_used': False, 'GPU_used': False,
        'dependencies': dependencies, 'input_sha256': digests}
    write_json(STUDY / 'contract.json', plan)
    write_json(STUDY / 'execution.json', {'contract_sha256': sha256(STUDY / 'contract.json'),
                                        'manifest_sha256': sha256(CODE / 'manifest.json')})
    write_json(STUDY / 'math-qualification.json', qualification)
    print(json.dumps({'study': str(STUDY), **read(STUDY / 'execution.json')}))


if __name__ == '__main__':
    run()
