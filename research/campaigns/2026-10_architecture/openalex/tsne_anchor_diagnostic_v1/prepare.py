"""Freeze identities, six fixed endpoints and resource bounds before scoring."""
import shutil
from diagnostic_common import *


def run():
    if STUDY.exists() or CODE.exists():
        raise FileExistsError('Preserve existing diagnostic')
    inputs = [TRAIN / name for name in [
        'contract.json', 'identity-audit.json', 'truth-complete.json', 'result-audit.json',
        'training_query_indices.u32.npy', 'development_query_indices.u32.npy',
        'reference_store_rows.u32.npy', 'query_store_rows.u32.npy', 'offsets.u64.npy',
        'truth_indices.u32.npy', 'truth_mass.f64.npy', 'source_boundary.f64.npy',
        'native-2d-recall.f64.npy', 'native-3d-recall.f64.npy']]
    inputs += [GRAPH / 'store_rows.u32.npy', GRAPH / 'complete.json',
               C / 'large-tsne-2m-v1/graph/contract.json', C / 'large-tsne-2m-v1/graph/complete.json',
               C / 'density-2m-v1/query_store_rows.u32.npy', SEARCH / 'complete.json',
               SEARCH / 'nearest.u32.npy', SEARCH / 'cosine.f32.npy']
    for row in cases():
        for key in ['anchors', 'queries', 'receipt', 'initial', 'parent_contract', 'query_receipt', 'direct']:
            if key in row:
                inputs.append(Path(row[key]))
        receipt = read(row['receipt'])
        if row['kind'] == 'native':
            for key in ['anchors', 'queries']:
                assert sha(row[key]) == receipt['files'][Path(row[key]).name]
        else:
            assert receipt['status'] == 'complete'
            assert sha(row['anchors']) == receipt['coordinate_sha256']
            assert sha(row['queries']) == read(row['query_receipt'])['coordinate_sha256']
        if row['kind'] == 'refined':
            assert sha(row['initial']) == read(row['parent_contract'])['initialization_sha256']
            assert receipt['completed_updates'] == row['steps']
    truth = read(TRAIN / 'truth-complete.json')
    for name in ['offsets.u64.npy', 'truth_indices.u32.npy', 'truth_mass.f64.npy', 'source_boundary.f64.npy']:
        assert sha(TRAIN / name) == truth['files'][name]
    identity = read(TRAIN / 'identity-audit.json')
    for name in ['training_query_indices.u32.npy', 'development_query_indices.u32.npy',
                 'reference_store_rows.u32.npy', 'query_store_rows.u32.npy']:
        assert sha(TRAIN / name) == identity['files'][name]
    assert sha(GRAPH / 'store_rows.u32.npy') == read(C / 'large-tsne-2m-v1/graph/contract.json')['anchor_ids_sha256']
    for name in ['nearest.u32.npy', 'cosine.f32.npy']:
        assert sha(SEARCH / name) == read(SEARCH / 'complete.json')['files'][name]
    dependencies = {}
    for folder in ['priority-code-v1', 'training-generalization-code-v1',
                   'affine-bounded-code-v1', 'affine-bounded-3d200-code-v1', 'affine-totalcap-3d200-code-v1']:
        directory = C / folder
        for name, digest in read(directory / 'manifest.json').items():
            assert sha(directory / name) == digest
        dependencies[str(directory)] = sha(directory / 'manifest.json')
    STUDY.mkdir()
    CODE.mkdir()
    for source in Path(__file__).parent.glob('*.py'):
        shutil.copy2(source, CODE / source.name)
    write(CODE / 'manifest.json', {p.name: sha(p) for p in sorted(CODE.glob('*.py'))})
    plan = {
        'status': 'registered', 'registered_utc': now(), 'cases': cases(), 'budgets': BUDGETS,
        'training_queries': 512, 'unseen_queries': 512, 'reference_count': 1999488, 'source_k': 15,
        'reference_population': 'same 2M fitted training anchors excluding all 512 training query rows',
        'query_population': 'first512 fitted training queries plus fixed512 development queries from existing truth',
        'refined_reference_frame': 'native + (saved_refined - saved_initial) / saved_isotropic_scale, FP64',
        'refined_training_coordinates': 'actual refined anchors in native frame, without movement capping',
        'query_placement': 'existing saved maps only; all512 unseen placements replayed from existing search',
        'metric': 'FP64 Euclidean, complete fractional boundary ties at8eps64*max(1,radius)',
        'audit': 'inherited source/identity hashes; replay native1024 scores; full-sort fixed and fractional map witnesses; placement replay',
        'interpretation': 'descriptive conditional diagnostic, not a promotion test or causal train-to-unseen gap estimate',
        'limitations': ['training queries participated in fitting', 'training/unseen groups are different papers',
                        'reference population differs from main all-unseen density panel',
                        'refinement/placement recipes were selected on reused development data',
                        'short-refinement anchor precision FP64; PCA layouts savedFP32; native CPU versus transferred query GPU inference'],
        'parameter_selection': 'none; fixed2D50,3D200 and both2250 endpoints', 'new_fits': 0,
        'cpu_threads': 4, 'maximum_rss_gib': 4, 'minimum_available_host_gib': 16,
        'elapsed_cap_seconds': 1800, 'additional_storage_plan_gib': .1, 'minimum_free_disk_gib': 150,
        'final_test_queries_used': False, 'GPU_used': False,
        'dependencies': dependencies, 'input_sha256': {str(p): sha(p) for p in sorted(set(inputs))}}
    write(STUDY / 'contract.json', plan)
    write(STUDY / 'execution.json', {'contract_sha256': sha(STUDY / 'contract.json'),
                                    'manifest_sha256': sha(CODE / 'manifest.json')})
    print(json.dumps({'study': str(STUDY), **read(STUDY / 'execution.json')}))


if __name__ == '__main__':
    run()
