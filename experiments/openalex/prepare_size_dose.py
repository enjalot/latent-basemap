"""Freeze a prospective matched-size study without admitting any GPU work."""
import ast
import importlib
import shutil
import subprocess
import torch
from size_dose_common import *
from size_dose_contrasts import specifications, differences, compare
from size_dose_state import cpu_copy, digest
import native


def run():
    started = time.monotonic()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    if STUDY.exists() or CODE.exists():
        raise FileExistsError('Preserve prior prepared registration')
    guard(time.time()+300, 4)
    sources = ['size_dose_common.py', 'size_dose_state.py', 'size_dose_gpu.py',
        'qualify_size_dose_cuda.py', 'train_size_dose.py', 'project_size_dose_controls.py',
        'size_dose_contrasts.py', 'score_size_dose.py', 'render_size_dose.py',
        'run_size_dose.py', 'prepare_size_dose.py']
    for name in sources:
        ast.parse(Path(__file__).with_name(name).read_text())
    # Nontrivial, sign-sensitive oracle for all ten contrasts.
    names = [key(*parts) for parts in endpoint_keys()]
    values = {name: np.full((7, 9), i*i+3*i, dtype=np.float64) for i, name in enumerate(names)}
    expected = []
    def v(size, d, dose):
        i = names.index(key(size, d, dose)); return i*i+3*i
    for d in [2, 3]:
        for dose in DOSES:
            expected.append(v(12, d, dose)-v(2, d, dose))
    for d in [2, 3]:
        expected.append(v(12, d, 300000)-v(12, d, 90000))
    for d in [2, 3]:
        expected.append((v(12, d, 300000)-v(12, d, 100000))-(v(2, d, 300000)-v(2, d, 100000)))
    np.testing.assert_array_equal(differences(values), np.tile(np.repeat(expected, 9), (7, 1)))
    assert len(specifications()) == 10 and len(names) == 14
    # Protect nested CPU optimizer counters, not just model parameters.
    original = {'optimizer': {'state': {1: {'step': torch.tensor(90000.)}}}, 'rng': [torch.arange(8)]}
    before = digest(original); clone = cpu_copy(original)
    clone['optimizer']['state'][1]['step'].add_(1); clone['rng'][0][0] = 99
    assert digest(original) == before and digest(clone) != before
    ids, rows = row_roles()
    feasibility = C/'size-dose-feasibility-v1/complete.json'
    assert read(feasibility)['status'] == 'passed_cpu_feasibility_only'
    dependencies = [FROZEN, C/'native-local-cap-code-v1', C/'native-init-tsne-code-v2',
                    C/'native-init-tsne-audit-code-v1']
    inputs = {}
    def add(path, expected=None):
        path = Path(path)
        actual = sha256(path)
        if expected is not None and expected != actual:
            raise ValueError('Preparation input differs: '+str(path))
        inputs[str(path)] = actual
    add(feasibility)
    add(C/'size-dose-preparation-diagnostic-v1/complete.json')
    for path in [ROOT/'candidate-pool/complete.json', ROOT/'qualified-selection/complete.json', GRAPH/'complete.json',
                 ROOT/'validation/query-metadata.json', C/'density-2m-v1/contract.json',
                 C/'deferred-native-density-v2/result-audit.json', C/'density-300k-v1/projection-complete.json',
                 C/'density-result-audit-v1/result-audit.json']:
        add(path)
    graph = read(GRAPH/'complete.json')
    assert graph['status'] == 'passed' and graph['rows'] == 12000000
    for name in ['store_rows.u32.npy', 'neighbors.u32.npy']:
        add(GRAPH/name, graph['files'][name]['sha256'])
    for size in [2000000, 4000000]:
        add(ROOT/f'training/uniform-{size}/graph/store_rows.u32.npy')
    for name in ['reference_store_rows.u32.npy', 'reference_source_rows.u32.npy', 'query_store_rows.u32.npy', 'query_source_rows.u32.npy']:
        add(C/'density-2m-v1'/name)
    for folder in [ROOT/'validation/source-truth', C/'density-2m-v1/source-truth']:
        for name in ['complete.json', 'offsets.u64.npy', 'reference_indices.u32.npy', 'mass.f64.npy']:
            add(folder/name)
    parent_records = {}
    for d in [2, 3]:
        folder = parent(d); receipt = read(folder/'complete.json')
        assert receipt['successful_updates'] == 90000 and receipt['rows'] == 12000000
        assert receipt['recipe'] == native.CONFIG
        assert receipt['torch_version'] == torch.__version__ and receipt['cuda_version'] == torch.version.cuda
        for name in ['train.py', 'native.py']:
            assert sha256(FROZEN/name) == receipt['code_sha256'][name]
        architecture = Path('/home/enjalot/code/latent-basemap/basemap/pumap/parametric_umap/models/mlp.py')
        add(architecture, receipt['code_sha256']['mlp.py'])
        for name in ['complete.json', 'contract.json']:
            add(folder/name)
        for name in ['checkpoint.pt', 'model.pt']:
            add(folder/name, receipt['files'][name]['sha256'])
        saved = torch.load(folder/'checkpoint.pt', map_location='cpu', weights_only=False)
        exported = torch.load(folder/'model.pt', map_location='cpu', weights_only=False)
        assert saved['binding'] == exported['binding'] == read(folder/'contract.json')
        assert saved['successful_updates'] == exported['successful_updates'] == 90000
        assert sorted(set(float(s['step']) for s in saved['optimizer']['state'].values())) == [90000.]
        assert saved['model'].keys() == exported['model'].keys()
        assert all(torch.equal(value, exported['model'][name]) for name, value in saved['model'].items())
        parent_records[str(d)] = {'checkpoint_sha256': inputs[str(folder/'checkpoint.pt')],
                                 'model_sha256': inputs[str(folder/'model.pt')], 'receipt_sha256': inputs[str(folder/'complete.json')]}
        del saved, exported
        for dose in DOSES:
            fit, points = endpoint_paths(2, d, dose); fit_receipt = read(fit/'complete.json')
            add(fit/'complete.json'); add(fit.parent/'contract.json')
            for name in ['checkpoint.pt', 'model.pt', 'evaluation.f32.npy']:
                add(fit/name, fit_receipt['files'][name])
            if dose == 300000:
                add(points); add(points.parent/'complete.json')
        _, points = endpoint_paths(12, d, 90000)
        add(points, read(points.parent/'complete.json')['coordinate_sha256']); add(points.parent/'complete.json')
    # Full vector bytes are verified once here and again by each admitted worker.
    add(SOURCE, read(ROOT/'candidate-pool/complete.json')['files']['embeddings.f16.npy']['sha256'])
    guard(time.time()+60, 4)
    plan = {'status': 'prepared_pending_post_400k_review', 'created_utc': now(),
        'hypothesis': 'More training support may improve generalization when successful optimizer-update budgets are matched.',
        'registration_timing': 'After original12M90K and2M300K scores; before any12M continuation or new dense100K/200K control scores.',
        'training_rows': 12000000, 'dimensions': [2, 3], 'parent_total_updates': 90000, 'doses': DOSES,
        'recipe': native.CONFIG, 'parents': parent_records,
        'schedule': '100K2D,100K3D,200K2D,200K3D,300K2D,300K3D; unchanged native sampler, loss and AdamW state.',
        'qualification': 'Full12M resident vectors/int32 graph;128 continuous vs64+serialized64 updates in each dimension, exact optimizer/model/scaler/RNG comparison, caller-state immutability, then1024-step timing. All updates discarded.',
        'qualification_seconds': 600, 'fit_window_seconds': 10800, 'program_window_seconds': 12600,
        'rolling_checkpoint_every_successful_updates': 5000,
        'partial_runs': 'Preserve interrupted segments; no automatic resume, retry, replacement window or escalation of dose.',
        'projection': 'FP32 on normalized-half inputs, TF32off;2M references plus5Kdevelopment queries; eight independently rebatched GPU and CPU witnesses per endpoint.',
        'old_controls': 'Copy original255K reference/query coordinates byte-exactly for2M100K/200K; use audited existing12M90K and2M300K dense projections.',
        'source_query_panel': 'Same fixed5K development queries, exact source-k15 truth and complete boundary ties; final5K sealed.',
        'metrics': METRICS, 'family_size': 90, 'bootstrap_resamples': 100000, 'bootstrap_seed': 2026101751,
        'contrast_family': specifications(),
        'primary': '12M minus2M at300K in each dimension; both-panelB15 point gain>=.01 and family95lower>0; all broader/continuity differences>=-.005; minimum of12recall/continuity cohort macros>=-.01.',
        'intermediate_and_within_size_contrasts': 'Descriptive registered contrasts; no adaptive checkpoint selection.',
        'interpretation': 'Matched successful-update comparison of existing2M/12M pipelines. Graph builder/accuracy and per-point exposure also differ; not an isolated causal sample-count estimate.',
        'prior_counterevidence': '2M/4M30K were close on original development panel; interval overlap was not an equivalence test.',
        'dependencies': {str(p): sha256(p/'manifest.json') for p in dependencies}, 'input_sha256': inputs,
        'wait_for_actual_process_exit': read(C/'dose-extension-400k-v1/contract.json')['wait_for_actual_process_exit'],
        'admission': 'Separate evidence review after final attraction and400Kterminal, with actual controller/audit exit, then fresh CUDA qualification and time gate.',
        'whole_device_cap_bytes': 30000000000, 'host_available_floor_gib': 16, 'free_disk_floor_gib': 150,
        'GPU_worker_RSS_limit_gib': 48, 'CPU_scoring_RSS_limit_gib': 6, 'CPU_threads': 4,
        'additional_storage_plan_gib': 6, 'campaign_storage_plan_gib': 203.85,
        'no_automatic_promotion_or_further_extension': True, 'final_test_queries_used': False,
        'deadline_utc': '2026-10-18T00:25:27Z'}
    CODE.mkdir(); STUDY.mkdir()
    for name in sources:
        shutil.copyfile(Path(__file__).with_name(name), CODE/name)
    write_json(CODE/'manifest.json', {name: sha256(CODE/name) for name in sources})
    write_json(STUDY/'contract.json', plan)
    write_json(STUDY/'execution.json', {'contract_sha256': sha256(STUDY/'contract.json'),
        'manifest_sha256': sha256(CODE/'manifest.json'), 'controller': str(CODE/'run_size_dose.py')})
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='4', OMP_NUM_THREADS='4')
    # Import exactly the frozen package in a fresh CPU-only process.
    command = "import importlib; modules="+repr([p[:-3] for p in sources])+"; [importlib.import_module(m) for m in modules]; import torch; assert not torch.cuda.is_initialized()"
    imported = subprocess.run(['/home/enjalot/code/latent-basemap/.venv/bin/python', '-c', command],
        cwd=CODE, env=environment, text=True, capture_output=True, timeout=60)
    if imported.returncode:
        raise RuntimeError('Frozen import failed: '+imported.stderr)
    # The real controller must refuse missing scientific admission before window creation.
    refusal_env = dict(environment); refusal_env.pop('CUDA_VISIBLE_DEVICES', None)
    refusal = subprocess.run(['/home/enjalot/code/latent-basemap/.venv/bin/python', str(CODE/'run_size_dose.py')],
        env=refusal_env, text=True, capture_output=True, timeout=60)
    assert refusal.returncode != 0 and 'decision.json' in refusal.stderr
    assert not any((STUDY/name).exists() for name in ['admission.json', 'window.json', 'terminal.json', 'fits'])
    write_json(STUDY/'preparation.json', {'status': 'passed_cpu_preparation_no_GPU_admission', 'created_utc': now(),
        'contract_sha256': sha256(STUDY/'contract.json'), 'manifest_sha256': sha256(CODE/'manifest.json'),
        'all_frozen_modules_imported_CPU_only': True, 'ten_sign_sensitive_contrast_oracles_passed': True,
        'deep_nested_optimizer_and_RNG_clone_isolation_passed': True,
        'nested_training_IDs_and_both_panel_disjointness_rechecked': True,
        'all_registered_input_bytes_rehashed': True,
        'original12Mparents_runtime_and_optimizer_steps_rechecked': True,
        'missing_decision_controller_refused_before_any_window': True,
        'fresh_GPU_qualification_pending': True, 'seconds': time.monotonic()-started,
        'no_new_fit_admitted': True, 'final_test_queries_used': False})
    print(json.dumps({'preparation': str(STUDY/'preparation.json'), 'seconds': time.monotonic()-started,
                      'contract_sha256': sha256(STUDY/'contract.json'), 'manifest_sha256': sha256(CODE/'manifest.json')}))


if __name__ == '__main__':
    run()
