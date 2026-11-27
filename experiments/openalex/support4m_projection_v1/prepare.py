"""Register CPU projection with the retained2M native300K models and exact old prefix."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path('/data/openalex-denseon/20261012T073823Z')
C = ROOT / 'research/fidelity-20261017'
GRAPH = C / 'support4m-graph-v1'
STUDY = C / 'support4m-projection-v1'
CODE = C / 'support4m-projection-code-v1'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def run():
    assert not STUDY.exists() and not CODE.exists()
    assert shutil.disk_usage(C).free > 150.5 * 2**30
    graph_contract = json.loads((GRAPH / 'graph/contract.json').read_text())
    assert graph_contract['anchors'] == 4000000 and not graph_contract['final_test_queries_used']
    pool_receipt = json.loads((ROOT / 'candidate-pool/complete.json').read_text())
    assert graph_contract['source_vectors_sha256'] == pool_receipt['files']['embeddings.f16.npy']['sha256']
    inputs = [GRAPH / 'contract.json', GRAPH / 'anchor_store_rows.u32.npy', GRAPH / 'graph/contract.json',
              ROOT / 'candidate-pool/complete.json', ROOT / 'training/uniform-2000000/graph/store_rows.u32.npy',
              ROOT / 'training/uniform-4000000/graph/store_rows.u32.npy',
              ROOT / 'training/uniform-2000000/native-2d/complete.json',
              Path('/home/enjalot/code/latent-basemap/basemap/pumap/parametric_umap/models/mlp.py')]
    for d in [2, 3]:
        prior = C / f'dose/constant-{d}d/u0300000'
        train = C / 'training-generalization-v1'
        inputs += [prior / 'model.pt', prior / 'complete.json', train / f'native-{d}d-training.f32.npy',
                   train / f'native-{d}d-complete.json']
        assert sha(prior / 'model.pt') == json.loads((prior / 'complete.json').read_text())['files']['model.pt']
        assert sha(train / f'native-{d}d-training.f32.npy') == json.loads((train / f'native-{d}d-complete.json').read_text())['files'][f'native-{d}d-training.f32.npy']
    dependency = C / 'priority-code-v1'
    for name, digest in json.loads((dependency / 'manifest.json').read_text()).items():
        assert sha(dependency / name) == digest
    digests = {str(p): sha(p) for p in inputs}
    STUDY.mkdir()
    CODE.mkdir()
    for p in Path(__file__).parent.glob('*.py'):
        shutil.copy2(p, CODE / p.name)
    (CODE / 'manifest.json').write_text(json.dumps({p.name: sha(p) for p in sorted(CODE.glob('*.py'))}, indent=2) + '\n')
    plan = {'status': 'registered', 'registered_utc': datetime.now(timezone.utc).isoformat(),
        'rows': 4000000, 'dimensions': [2, 3], 'models': 'same original2M native300K weights',
        'prefix': 'copy exact2M audited CPU coordinates; replay three original contiguous projection batches',
        'new_rows': 'project only latter2M using original normalized-half inputs promotedFP32 and CPU inference',
        'cpu_batch_size': 4096, 'cpu_threads': 4, 'deterministic_algorithms': True,
        'source_mmap_policy': 'MADV_DONTNEED after each completed copied input batch; drops local resident mappings, not data or shared page cache',
        'scale': {'2': 11.051044154855315, '3': 14.144474107966042},
        'initialization': 'center all4M coordinates inFP64 and apply unchanged2M isotropic scale, no jitter',
        'qualification': 'exact old prefix; replay original-shape CPU batches; selected new-batch replay; finite coordinates; centered-scale inversion',
        'source_hash_verification': 'inherited from completed immutable graph input binding written after its full source rehash; graph output arrays not read',
        'source_vectors_sha256': graph_contract['source_vectors_sha256'],
        'elapsed_cap_seconds': 1800, 'maximum_RSS_gib': 8, 'minimum_available_host_gib': 16,
        'minimum_free_disk_gib': 150, 'additional_storage_plan_gib': .5,
        'future_total_reservation_gib': 75, 'total_graph_and_projection_reserved_gib': 25.5,
        'remaining49_5GiB_not_admitted': True, 'coordinate_fit_admitted': False,
        'GPU_used': False, 'final_test_queries_used': False,
        'dependency_manifest_sha256': sha(dependency / 'manifest.json'), 'input_sha256': digests}
    (STUDY / 'contract.json').write_text(json.dumps(plan, indent=2) + '\n')
    execution = {'contract_sha256': sha(STUDY / 'contract.json'), 'manifest_sha256': sha(CODE / 'manifest.json')}
    (STUDY / 'execution.json').write_text(json.dumps(execution, indent=2) + '\n')
    print(json.dumps(execution))


if __name__ == '__main__':
    run()
