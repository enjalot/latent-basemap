"""Bind full-size training inputs and fixed CUDA qualification before execution."""
import ast
import mmap
import subprocess
from common import *


def run():
    guard()
    assert not STUDY.exists() and not CODE.exists()
    source = Path(__file__).parent
    for p in source.glob('*.py'):
        ast.parse(p.read_text())
    provenance = read(source / 'parent-source-provenance.json')
    for name, entry in provenance.items():
        assert sha256(source / name) == entry['copied_sha256']
        assert sha256(entry['source']) == entry['source_sha256']
    intent = C / 'nce-kernel-noise-intent-v1/intent.json'
    math = C / 'nce-kernel-noise-math-v1/complete.json'
    assert read(math)['status'] == 'passed'
    assert read(intent)['production_fit_admitted'] is False
    roles = ROOT / 'training/uniform-2000000/graph/store_rows.u32.npy'
    ids = np.load(roles)
    assert ids.shape == (N,) and ids.min() >= 260000 and len(np.unique(ids)) == N
    graph = read(GRAPH / 'complete.json')
    assert sha256(roles) == graph['anchor_ids_sha256']
    for name in ['anchor-vectors.f32.npy', 'neighbors.u32.npy']:
        assert sha256(GRAPH / name) == graph['files'][name]
    assert sha256(CDF) == read(CDF.parent / 'complete.json')['cdf_sha256']
    inputs = [intent, math, roles, GRAPH / 'complete.json', GRAPH / 'anchor-vectors.f32.npy',
              GRAPH / 'neighbors.u32.npy', CDF, CDF.parent / 'complete.json', ROOT / 'candidate-pool/complete.json',
              C / 'priority-code-v1/native.py', C / 'priority-code-v1/train.py',
              C / 'priority-code-v1/local_placement_probe.py']
    for d in [2, 3]:
        parent = C / f'dose/constant-{d}d/u0300000'
        receipt = read(parent / 'complete.json')
        assert receipt['status'] == 'complete' and receipt['completed_total'] == 300000
        assert sha256(parent / 'checkpoint.pt') == receipt['files']['checkpoint.pt']
        native = C / f'training-generalization-v1/native-{d}d-training.f32.npy'
        assert sha256(native) == read(native.with_name(f'native-{d}d-complete.json'))['files'][native.name]
        inputs += [parent / 'checkpoint.pt', parent / 'complete.json', native,
                   native.with_name(f'native-{d}d-complete.json')]
    # Original neural preprocessing is FP32 L2 normalization followed by FP16 cast.
    rng = np.random.default_rng(2026101820)
    witness = np.unique(np.r_[[0, N - 1], rng.choice(N, 1024, replace=False)]).astype(np.uint32)
    raw = np.load(ROOT / 'candidate-pool/embeddings.f16.npy', mmap_mode='r')
    vectors = np.load(GRAPH / 'anchor-vectors.f32.npy', mmap_mode='r')
    original = np.array(raw[ids[witness]], dtype=np.float32, copy=True)
    original /= np.linalg.norm(original, axis=1, keepdims=True)
    np.testing.assert_array_equal(original, vectors[witness])
    np.testing.assert_array_equal(original.astype(np.float16), vectors[witness].astype(np.float16))
    raw._mmap.madvise(mmap.MADV_DONTNEED)
    vectors._mmap.madvise(mmap.MADV_DONTNEED)
    STUDY.mkdir()
    np.save(STUDY / 'preprocessing-witness-ids.u32.npy', witness)
    write_json(STUDY / 'preprocessing.json', {'status': 'passed', 'witness_rows': len(witness),
        'FP32_and_FP16_values_bit_exact_to_original_preprocessing': True,
        'scope': 'Fixed witnesses plus unchanged normalization source functions; not a new all-row source recomputation.',
        'source_pool_receipt_sha256': sha256(ROOT / 'candidate-pool/complete.json')})
    # Independent ordered nonself training pairs; identical IDs across dimensions/kernels.
    rng = np.random.default_rng(2026101821)
    heads = rng.integers(N, size=1048576)
    compressed = rng.integers(N - 1, size=len(heads))
    tails = compressed + (compressed >= heads)
    assert np.all(heads != tails)
    np.save(STUDY / 'normalizer-heads.u32.npy', heads.astype(np.uint32))
    np.save(STUDY / 'normalizer-tails.u32.npy', tails.astype(np.uint32))
    for d in [2, 3]:
        point = np.load(C / f'training-generalization-v1/native-{d}d-training.f32.npy').astype(np.float64)
        r2 = ((point[heads] - point[tails]) ** 2).sum(1)
        values = {'native': 1 / (1 + 1.9328 * r2 ** .7905),
                  'student': 1 / (1 + 1.9328 ** (1 / .7905) * r2)}
        report = {}
        for name, value in values.items():
            mean = float(value.mean())
            report[name] = {'mean_kernel': mean, 'log_mean_kernel': float(np.log(mean)),
                'sample_standard_error_of_mean': float(value.std(ddof=1) / np.sqrt(len(value))),
                'pairs': len(value), 'scope': 'Training-coordinate Monte Carlo initialization, not exact partition function.'}
        write_json(STUDY / f'normalizer-{d}d.json', report)
        del point, r2, values
    for p in STUDY.iterdir():
        inputs.append(p)
    smoke = subprocess.run(['/home/enjalot/code/latent-basemap/.venv/bin/python', '-c',
        'import common,state,worker,watch'], cwd=source,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1'),
        capture_output=True, text=True, timeout=60)
    assert smoke.returncode == 0, smoke.stderr
    CODE.mkdir()
    for p in source.iterdir():
        if p.is_file() and p.suffix in ['.py', '.json', '.patch']:
            shutil.copy2(p, CODE / p.name)
    write_json(CODE / 'manifest.json', {p.name: sha256(p) for p in sorted(CODE.iterdir())})
    plan = {'status': 'registered_before_CUDA_qualification', 'registered_utc': now(),
        'intent': str(intent), 'cases': cases(), 'training_rows': N, 'positive_count': POS,
        'noise_pool_size_each': POOL, 'noise_pair_terms': POOL * POOL,
        'noise_pairs_correlated': True, 'noise_pool_count_same_for_both_m': True,
        'input_preprocessing': 'Existing FP32-normalized original source features cast to FP16; original preprocessing witnesses exact.',
        'continuous_vs_resume': '4 successful updates versus2 plus disk checkpoint plus2 in a separate worker process; every model/optimizer/scaler/RNG byte compared by typed SHA256 digest.',
        'qualifications_use_full2M_resident_inputs': True,
        'timing': 'Fresh parent per case;32 warmup updates then256 measured successful updates. All updates discarded.',
        'saved_state_budget': 'Only split2 checkpoints saved; continuous4 state retained by complete typed digest, not duplicate checkpoint.',
        'expected_resident_tensor_bytes': 10272000000,
        'parent_optimizer': 'Inherited native300K model optimizer/scaler; add eta Adam group lr.001, weight_decay0. Model lr.0003,weight_decay.01,FP16AMP,gradientnormcap1.',
        'normalizer': 'log mean kernel; logits subtract eta and log(m). Original optimizer counters remain300K plus successful updates.',
        'CUDA_objective_qualification': 'FP32 actual coordinate values versus independent FP64 scalar loss, and CPU FP64 coordinate/normalizer gradients.',
        'production_forecast': 'Sum eight timed256-block seconds times100000/256, multiply1.5 and add600seconds; no automatic production admission.',
        'input_sha256': {str(p): sha256(p) for p in sorted(set(inputs))},
        'CPU_threads': 2, 'maximum_RSS_gib': 16, 'host_available_floor_gib': 16,
        'whole_device_limit_bytes': 30000000000, 'disk_free_floor_gib': 150,
        'elapsed_cap_seconds': 1200, 'additional_storage_plan_gib': 0,
        'within_shared2GiB_feasibility_allowance': True, 'production_fit_admitted': False,
        'development_or_final_queries_used': False, 'final_test_queries_used': False}
    write_json(STUDY / 'contract.json', plan)
    write_json(STUDY / 'execution.json', {'contract_sha256': sha256(STUDY / 'contract.json'),
        'manifest_sha256': sha256(CODE / 'manifest.json')})
    write_json(STUDY / 'preparation.json', {'status': 'passed', 'completed_utc': now(),
        'source_preprocessing_witnesses_exact': True, 'parents_graph_CDF_hashes_checked': True,
        'import_smoke_passed': True, 'normalizer_initialization_training_only': True,
        'production_admitted': False, 'final_test_queries_used': False})
    print(json.dumps(read(STUDY / 'execution.json')))


if __name__ == '__main__':
    run()
