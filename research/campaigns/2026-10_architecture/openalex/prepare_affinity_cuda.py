"""Register implementation qualification, with no map-quality selection or fit."""
import ast
import io
import os
from pathlib import Path
import shutil
import torch
from affinity_cuda_common import C, ROOT, FROZEN, STUDY, read, sha256, write_json, now, guard
from affinity_training_state import cpu_copy, digest


def run():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('Preparation must be CPU-only')
    guard()
    code = C / 'affinity-sampler-gpu-code-v1'
    if STUDY.exists() or code.exists():
        raise FileExistsError('Qualification attempt already exists')
    directory = Path(__file__).parent
    names = ['affinity_cuda_common.py', 'affinity_training_state.py', 'affinity_positive_sampler.py',
             'qualify_affinity_cuda.py', 'run_affinity_cuda_qualification.py', 'prepare_affinity_cuda.py']
    for name in names:
        ast.parse((directory / name).read_text())
    original_sampler = read(C / 'affinity-sampler-cpu-v1/contract.json')['sampler_sha256']
    if sha256(directory / 'affinity_positive_sampler.py') != original_sampler:
        raise ValueError('CPU-qualified sampler changed')
    fixture = {'model': {'weight': torch.arange(16, dtype=torch.float32).reshape(4, 4)},
        'optimizer': {'state': {0: {'step': torch.tensor(5.), 'exp_avg': torch.arange(4.)}},
                      'param_groups': [{'lr': .0003, 'params': [0]}]},
        'rng': torch.arange(256, dtype=torch.uint8), 'nested': (True, [1, 2., 'x'])}
    frozen = cpu_copy(fixture)
    expected = digest(frozen)
    fixture['model']['weight'][0, 0] = -100
    fixture['optimizer']['param_groups'][0]['lr'] = 1
    assert digest(frozen) == expected and digest(fixture) != expected
    memory = io.BytesIO(); torch.save(frozen, memory); memory.seek(0)
    restored = torch.load(memory, weights_only=False)
    assert digest(restored) == expected
    assert digest(torch.ones(4, dtype=torch.float32)) != digest(torch.ones(4, dtype=torch.float64))
    assert digest(torch.ones(4)) != digest(torch.ones(2, 2))
    assert digest({'a': 1, 'b': 2}) == digest({'b': 2, 'a': 1})
    inputs = {}
    def bind(path, expected=None):
        if not path.is_file():
            raise FileNotFoundError(path)
        inputs[str(path)] = expected or sha256(path)
    for path in [C / 'affinity-sampler-cpu-v1/contract.json', C / 'affinity-sampler-cpu-v1/complete.json',
                 C / 'affinity-sampler-prep-v2/contract.json', C / 'affinity-sampler-prep-v2/complete.json',
                 C / 'affinity-native2m-v1/result-audit.json', C / 'large-tsne-2m-v1/graph/complete.json',
                 C / 'large-tsne-2m-v1/preparation-audit.json', ROOT / 'qualified-selection/complete.json',
                 ROOT / 'training/uniform-2000000/graph/complete.json', ROOT / 'candidate-pool/complete.json',
                 C / 'normalization-runtime-recovery-v1/contract.json', C / 'normalization-density-v1/contract.json',
                 C / 'normalization-density-v1/execution.json',
                 Path('/home/enjalot/code/latent-basemap/basemap/pumap/parametric_umap/models/mlp.py')]:
        bind(path)
    cdf_receipt = read(C / 'affinity-sampler-prep-v2/complete.json')
    large_receipt = read(C / 'large-tsne-2m-v1/graph/complete.json')
    graph_receipt = read(ROOT / 'training/uniform-2000000/graph/complete.json')
    source_receipt = read(ROOT / 'candidate-pool/complete.json')
    bind(C / 'affinity-sampler-prep-v2/conditional-cdf.f64.npy', cdf_receipt['cdf_sha256'])
    bind(C / 'large-tsne-2m-v1/graph/neighbors.u32.npy', large_receipt['files']['neighbors.u32.npy'])
    bind(ROOT / 'training/uniform-2000000/graph/store_rows.u32.npy', graph_receipt['files']['store_rows.u32.npy']['sha256'])
    bind(ROOT / 'candidate-pool/embeddings.f16.npy', source_receipt['files']['embeddings.f16.npy']['sha256'])
    for dimension in [2, 3]:
        parent = C / f'dose/constant-{dimension}d/u0200000'
        receipt = read(parent / 'complete.json')
        assert receipt['status'] == 'complete' and receipt['completed_total'] == 200000
        bind(parent / 'complete.json')
        bind(parent / 'checkpoint.pt', receipt['files']['checkpoint.pt'])
    STUDY.mkdir()
    plan = {'status': 'registered', 'created_utc': now(), 'deadline_utc': '2026-10-18T00:25:27Z',
        'scope': 'GPU implementation, full2M residency, exact training restart and timing only; no map-quality evaluation or production fit',
        'input_sha256': inputs, 'frozen_training_manifest_sha256': sha256(FROZEN / 'manifest.json'),
        'sampler_sha256': original_sampler, 'sampler_seed': 2026101730,
        'dimensions': [2, 3], 'recipes': ['native', 'learned_logit'], 'widths': [15, 300], 'weighted': [False, True],
        'recipe_scope': 'Unchanged frozen native capped/fog loss with self-allowed uniform noise; unchanged learned-logit loss with ordered nonself noise and beta0/AdamW.001. No choice between recipes is made here.',
        'positive_scope': 'Uniform training source row; common FP64 uniform variates; uniform rank or audited p100 conditional CDF. Width15 weights renormalize the first15 entries of the p100 law.',
        'graph_scope': 'Same2M training rows and common300-neighbor graph. Its first15 differs from historical native15; observed directed-edge overlap99.89365%. Any production comparison needs this explicit common-graph control.',
        'training_rows': 2000000, 'positive_slots': 1638, 'batch_size': 16384,
        'sampler_checks': 'Two noise laws x four positive laws;128full batches each;8sigma+5 rank/source count bounds; exact generator64plus64; common source/noise draws; self-noise frequency; plateaus and43 audited real-CDF scalar rows',
        'restart_checks': 'All16 dimension/recipe/width/weight cases:128 uninterrupted successful updates equals64 + disk checkpoint + restored64, byte-exact model/optimizer/scaler/normalizer/all RNG and dose. Same inherited200K states.',
        'timing': 'Four recipe-by-dimension weighted300 cases:2048 additional successful updates after the128canary; no evaluation. Other variants are not individually long-timed.',
        'retention': 'Keep16mid64 checkpoints, four timing2176 checkpoints, exact state hashes, receipts and all failures. Do not initialize production from these probes.',
        'gpu_admission': 'After original normalization GPU queue succeeds and density controller terminates, with actual process check and shared leases. A failed CPU density score is retained but does not itself invalidate sampler qualification.',
        'maximum_seconds': 900, 'additional_storage_plan_gib': 4, 'campaign_storage_plan_gib': 135.15,
        'whole_device_cap_bytes': 30000000000, 'host_available_floor_gib': 16, 'free_disk_floor_gib': 150,
        'production_fit_registered': False, 'evaluation_coordinates_produced': False, 'final_test_queries_used': False,
        'preflight_limit': 'CPU snapshot-copy/digest/serialization and syntax checks only; CUDA results remain pending'}
    write_json(STUDY / 'contract.json', plan)
    write_json(STUDY / 'cpu-preflight.json', {'status': 'passed', 'completed_utc': now(),
        'snapshot_isolation': True, 'torch_serialization_roundtrip_exact': True,
        'digest_binds_dtype_shape_values_structure': True, 'CPU_qualified_sampler_unchanged': True,
        'syntax_files': names, 'CUDA_used': False, 'qualification_results_pending': True})
    code.mkdir()
    for name in names:
        shutil.copyfile(directory / name, code / name)
    write_json(code / 'manifest.json', {name: sha256(code / name) for name in names})
    write_json(STUDY / 'execution.json', {'status': 'prepared', 'created_utc': now(),
        'contract_sha256': sha256(STUDY / 'contract.json'), 'manifest_sha256': sha256(code / 'manifest.json'),
        'preflight_sha256': sha256(STUDY / 'cpu-preflight.json'), 'frozen_code': str(code)})
    print({'study': str(STUDY), 'contract_sha256': sha256(STUDY / 'contract.json'),
           'manifest_sha256': sha256(code / 'manifest.json'), 'CUDA_qualification': 'pending'})


if __name__ == '__main__':
    run()
