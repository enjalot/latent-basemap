"""Register read-only identity and sparse-affinity engineering checks for4M support."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path('/data/openalex-denseon/20261012T073823Z')
C = ROOT / 'research/fidelity-20261017'
STUDY = C / 'support-4m-feasibility-v1'
CODE = C / 'support-4m-feasibility-code-v1'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def run():
    assert not STUDY.exists() and not CODE.exists()
    assert shutil.disk_usage(C).free > 150.05 * 2**30
    inputs = [ROOT / 'qualified-selection/complete.json', ROOT / 'qualified-selection/pool_store_rows.u32.npy',
              ROOT / 'training/uniform-2000000/graph/store_rows.u32.npy', ROOT / 'training/uniform-2000000/graph/complete.json',
              ROOT / 'training/uniform-4000000/graph/store_rows.u32.npy', ROOT / 'training/uniform-4000000/graph/complete.json',
              C / 'density-2m-v1/reference_store_rows.u32.npy', C / 'density-2m-v1/query_store_rows.u32.npy',
              C / 'density-2m-v1/contract.json', C / 'large-tsne-2m-v1/graph/complete.json',
              C / 'large-tsne-2m-v1/preparation-complete.json',
              C / 'native-refinement-transport-v1/fit/i00050/complete.json',
              C / 'native-refinement-3d-v2/fit/i00200/complete.json',
              C / 'refined-mode-v1/poststudy-review.json']
    site = C / 'tsne-env/lib/python3.12/site-packages/openTSNE'
    inputs += [site / 'affinity.py', site / 'tsne.py'] + list(site.glob('_tsne*.so'))
    hashes = {str(path): sha(path) for path in inputs}
    STUDY.mkdir()
    CODE.mkdir()
    for path in Path(__file__).parent.glob('*.py'):
        shutil.copy2(path, CODE / path.name)
    manifest = {p.name: sha(p) for p in sorted(CODE.glob('*.py'))}
    (CODE / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    plan = {'status': 'registered', 'registered_utc': datetime.now(timezone.utc).isoformat(),
        'purpose': 'Qualify nested4M identities, streamed conditional-affinity equivalence and installed32/64-bit sparse-index support before any4M fit',
        'training_sizes': [2000000, 4000000], 'no_final_test_access': True,
        'affinity_fixture': {'rows': 4096, 'neighbors': 300, 'perplexity': 100, 'seed': 2026101805,
                             'chunk_rows': 64, 'dimensions': [2, 3], 'optimizer_steps': 5, 'CPU_threads': 4},
        'sparse_bound': '4M times300 directed entries; at most2.4B symmetric entries; allow64-bit indices/pointers in upper bound',
        'GPU_forecast': 'twice observed2M whole-device reading is a rough estimate only, not full-size qualification',
        'fit_forecast': '2D50 and3D200 prior times scaled byN andlogN, with separate conservative margin; not measured4M runtime',
        'no_new_fit_admitted': True, 'no_GPU_used': True, 'no_graph_build_admitted': True,
        'additional_storage_plan_gib': .05, 'elapsed_cap_seconds': 1200, 'maximum_RSS_gib': 8,
        'minimum_available_host_gib': 16, 'minimum_free_disk_gib': 150,
        'input_sha256': hashes}
    (STUDY / 'contract.json').write_text(json.dumps(plan, indent=2) + '\n')
    execution = {'contract_sha256': sha(STUDY / 'contract.json'), 'manifest_sha256': sha(CODE / 'manifest.json')}
    (STUDY / 'execution.json').write_text(json.dumps(execution, indent=2) + '\n')
    print(json.dumps(execution))


if __name__ == '__main__':
    run()
