"""Register both fixed dimensions and references before new diagnostic scores."""
from window_diagnostic_common import *


def run():
    assert not STUDY.exists() and not CODE.exists(), 'Preserve original study'
    original = read(PRIOR / 'contract.json')
    audit = read(PRIOR / 'result-audit.json')
    assert audit['status'] == 'passed' and audit['summary_sha256'] == sha(PRIOR / 'summary.json')
    assert read(WINDOW / 'result-audit.json')['summary_sha256'] == sha(WINDOW / 'summary.json')
    assert read(WINDOW / 'result-audit.json')['status'] == 'passed'
    assert read(WINDOW / 'terminal.json')['all_children_exited']
    inputs = [TRAIN / n for n in ['contract.json', 'identity-audit.json', 'truth-complete.json',
        'training_query_indices.u32.npy', 'development_query_indices.u32.npy',
        'reference_store_rows.u32.npy', 'query_store_rows.u32.npy', 'offsets.u64.npy',
        'truth_indices.u32.npy', 'truth_mass.f64.npy', 'source_boundary.f64.npy']]
    inputs += [PRIOR / n for n in ['contract.json', 'summary.json', 'result-audit.json']]
    inputs += [WINDOW / n for n in ['contract.json', 'summary.json', 'result-audit.json', 'terminal.json']]
    inputs += [GRAPH / 'store_rows.u32.npy', C / 'density-2m-v1/query_store_rows.u32.npy']
    inputs += [SEARCH / n for n in ['complete.json', 'nearest.u32.npy', 'cosine.f32.npy']]
    prior_summary = read(PRIOR / 'summary.json')
    for d in [2, 3]:
        fit = WINDOW / f'fits/{d}d'
        assert sha(fit / 'stitched.f64.npy') == read(fit / 'complete.json')['stitched_sha256']
        output = WINDOW / f'maps/{d}d/affine'
        assert sha(output / 'coordinates.f32.npy') == read(output / 'complete.json')['coordinate_sha256']
        inputs += [fit / 'stitched.f64.npy', fit / 'complete.json',
                   output / 'coordinates.f32.npy', output / 'complete.json',
                   TRAIN / f'native-{d}d-training.f32.npy',
                   C / f'density-300k-v1/maps/2m-constant-{d}d-300000/coordinates.f32.npy']
        for kind in ['native', 'refined']:
            p = PRIOR / f'scores/{kind}-{d}d-recall.f64.npy'
            assert sha(p) == prior_summary['records'][f'{kind}-{d}d']['recall_sha256']
            inputs.append(p)
    for p in inputs:
        if str(p) in original['input_sha256']:
            assert sha(p) == original['input_sha256'][str(p)]
    dependencies = {}
    for folder in ['priority-code-v1', 'training-generalization-code-v1',
                   'affine-bounded-code-v1', 'affine-bounded-3d200-code-v1',
                   'affine-totalcap-3d200-code-v1', 'window-refinement-code-v1']:
        directory = C / folder
        for name, digest in read(directory / 'manifest.json').items():
            assert sha(directory / name) == digest
        dependencies[str(directory)] = sha(directory / 'manifest.json')
    STUDY.mkdir()
    CODE.mkdir()
    for source in Path(__file__).parent.glob('*.py'):
        shutil.copy2(source, CODE / source.name)
    write(CODE / 'manifest.json', {p.name: sha(p) for p in sorted(CODE.glob('*.py'))})
    plan = {'status': 'registered', 'registered_utc': now(), 'dimensions': [2, 3],
        'source_k': 15, 'budgets': BUDGETS, 'reference_count': 1999488,
        'training_queries': 512, 'unseen_queries': 512,
        'references': 'Original2M training anchors excluding all512 training query rows; same identities as previous diagnostic.',
        'training_coordinates': 'Actual completed stitchedFP64 positions, without displacement cap.',
        'unseen_coordinates': 'Saved bounded-affineFP32 placement, replay all512 from source30 lookup.',
        'controls': ['native300K', 'short2M-tSNE2D50/3D200'],
        'control_evidence': 'Previously audited per-query arrays on identical queries and reference IDs; rehash and re-reduce.',
        'metric': 'FP64 Euclidean with complete fractional ties at8eps64*max(1,radius).',
        'interpretation': 'Descriptive existing-coordinate diagnostic; no promotion, causal train-to-unseen inference or new fitting.',
        'limitations': ['Training queries participated in original fitting.',
            'Training and unseen query groups contain different papers.',
            'Local optimizer, affinities, alignment and stitching all differ from global shorttSNE.',
            'Reference identities match prior diagnostic but differ from main unseen density panel.',
            'Selected recipes and unseen queries reuse development data.'],
        'recovery': {'original': str(C / 'window-anchor-diagnostic-v1'), 'original_terminal_sha256': sha(C / 'window-anchor-diagnostic-v1/terminal.json'), 'original_window_sha256': sha(C / 'window-anchor-diagnostic-v1/window.json'), 'change': 'Rename local common module to avoid inherited scorer import collision; no data/science change, original deadline and reservation retained.'},
        'new_fits': 0, 'new_parameter_selection': False, 'GPU_used': False,
        'cpu_threads': 4, 'maximum_rss_gib': 4, 'minimum_available_host_gib': 16,
        'elapsed_cap_seconds': 1800, 'additional_storage_plan_gib': .1,
        'minimum_free_disk_gib': 150, 'final_test_queries_used': False,
        'dependencies': dependencies, 'input_sha256': {str(p): sha(p) for p in sorted(set(inputs))}}
    write(STUDY / 'contract.json', plan)
    write(STUDY / 'execution.json', {'contract_sha256': sha(STUDY / 'contract.json'),
        'manifest_sha256': sha(CODE / 'manifest.json')})
    print(json.dumps(read(STUDY / 'execution.json')))


if __name__ == '__main__':
    run()
