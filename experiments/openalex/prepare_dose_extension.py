"""Prepare and audit a bounded native continuation without admitting GPU work."""
import ast
import shutil
import tempfile
from threadpoolctl import threadpool_limits
from dose_extension_common import *
from train import save_checkpoint


def run():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    if STUDY.exists() or CODE.exists() or any(branch(d).exists() for d in [2, 3]):
        raise FileExistsError('Continuation preparation or branch already exists')
    started = time.monotonic(); deadline = min(time.time()+180, 1792283127)
    torch.set_num_threads(4)
    assert read(C/'priority-v1/matched300k-audit.json')['status'] == 'passed'
    for folder in DEPENDENCIES:
        for name, digest in read(folder/'manifest.json').items():
            checked(folder/name, digest)
    _, rows = row_roles()
    source = np.load(ROOT/'candidate-pool/embeddings.f16.npy', mmap_mode='r')
    parents = {}
    inputs = dict(read(C/'native-local-cap-v1/contract.json')['input_sha256'])
    extra = [C/'contract.json', C/'priority-v1/contract.json', C/'priority-v1/matched300k-audit.json',
             C/'dose-marginal-v1/complete.json', ROOT/'candidate-pool/complete.json',
             ROOT/'training/uniform-2000000/graph/complete.json',
             ROOT/'training/uniform-2000000/graph/store_rows.u32.npy',
             ROOT/'training/uniform-2000000/graph/neighbors.u32.npy']
    for d in [2, 3]:
        snapshot = parent(d); receipt = read(snapshot/'complete.json')
        binding = read(snapshot.parent/'contract.json')
        checked(FROZEN/'campaign_dose.py', binding['worker_sha256'])
        checked(C/'contract.json', binding['campaign_contract_sha256'])
        assert receipt['completed_total'] == 300000 and receipt['segment_successful_updates'] == 100000
        points = np.load(C/f'density-300k-v1/maps/2m-constant-{d}d-300000/coordinates.f32.npy')
        parents[str(d)] = audit_state(snapshot, points, rows, source)
        parents[str(d)]['snapshot'] = str(snapshot)
        parents[str(d)]['checkpoint_sha256'] = receipt['files']['checkpoint.pt']
        parents[str(d)]['previous_100k_fit_seconds'] = receipt['fit_seconds']
        extra += [snapshot/name for name in ['complete.json', 'checkpoint.pt', 'model.pt', 'evaluation.f32.npy']]
        extra += [snapshot.parent/'contract.json']
        for directory in [C/f'native-local-cap-v1/control-{d}d']:
            extra += [p for p in directory.rglob('*') if p.is_file()]
    expected_pool = read(ROOT/'candidate-pool/complete.json')['files']['embeddings.f16.npy']['sha256']
    inputs[str(ROOT/'candidate-pool/embeddings.f16.npy')] = expected_pool
    for path in extra:
        inputs[str(path)] = sha256(path)
    for path, digest in inputs.items():
        resource_check(deadline, rss_gib=4); checked(path, digest)
    # Verify inode preservation on this filesystem with the exact frozen writer.
    with tempfile.TemporaryDirectory(prefix='openalex-dose-link-check-', dir=C) as temporary:
        folder = Path(temporary); old, rolling = folder/'immutable.pt', folder/'rolling.pt'
        save_checkpoint(old, {'sentinel': torch.tensor([300000])}); digest = sha256(old)
        os.link(old, rolling)
        save_checkpoint(rolling, {'sentinel': torch.tensor([400000])})
        assert sha256(old) == digest and old.stat().st_ino != rolling.stat().st_ino
        assert torch.load(old, weights_only=True)['sentinel'].item() == 300000
        assert torch.load(rolling, weights_only=True)['sentinel'].item() == 400000
    sample = np.random.default_rng(43).normal(size=(31, 18))
    np.testing.assert_allclose(paired_bootstrap(sample, 73, 2026101743),
        explicit_bootstrap(sample, 73, 2026101743), atol=2e-15, rtol=0)
    try:
        require_decision({})
    except FileNotFoundError:
        pass
    else:
        raise AssertionError('Missing post-attraction decision did not refuse admission')
    processes = [identity(pid) for pid in [3058930, 3059456, 3065181]]
    assert all(process and alive(process) for process in processes)
    names = ['dose_extension_common.py', 'prepare_dose_extension.py', 'run_dose_extension.py',
             'project_dose_extension.py', 'score_dose_extension.py', 'render_dose_extension.py']
    for name in names:
        ast.parse(Path(__file__).with_name(name).read_text())
    forecast = 1.2*sum(row['previous_100k_fit_seconds'] for row in parents.values())+600
    resource_check(deadline, rss_gib=4)
    assert forecast < 5400 and not torch.cuda.is_initialized()
    plan = {'status': 'prepared_pending_post_attraction_decision', 'created_utc': now(),
        'hypothesis': 'Measure whether another100K successful updates on the unchanged original objective improves local recall while retaining broader recovery.',
        'registration_timing': 'After300K dose, objective/schedule and placement results; before400K training or scores. GPU admission awaits the final attraction comparison or documented failure review.',
        'dimensions': [2, 3], 'parent_total_updates': 300000, 'target_total_updates': 400000,
        'training_worker': str(FROZEN/'campaign_dose.py'), 'training_worker_unchanged': True,
        'recipe': read(parent(2).parent/'contract.json')['recipe'],
        'parent_choice': 'Immutableu0300000 snapshots; preserve and never resume the2D301620 rolling race.',
        'branch_rule': 'New output directories, initial checkpoint byte-identical hardlink; frozen writer atomically replaces branch rolling entries. Source snapshots remain immutable.',
        'parents': parents, 'metrics': METRICS, 'references': [250000, 2000000], 'queries': 5000,
        'family': '400K minus matching300K, two dimensions by nine metrics;18 scalar contrasts.',
        'bootstrap_resamples': 50000, 'bootstrap_seed': 2026101743,
        'intervals': 'Shared paired-query percentile intervals .025/18 and1-.025/18; conditional on fixed fits and reused development queries.',
        'reporting_screen': 'Both B15 gains >=.01 with positive adjusted lower bounds; wider/continuity losses <=.005 and all12budget cohort macro losses <=.01.',
        'further_dose_policy': 'No automatic extension beyond400K. Report all scores and marginal costs, then record a new decision. Failure of the one-point screen alone is not proof that1M is futile.',
        'required_decision': 'decision.json must bind this contract/code and the final or failed prior attraction result, give a review rationale, and explicitly admit both400K targets.',
        'wait_for_actual_process_exit': processes,
        'fit_window_seconds': 5400, 'program_window_seconds': 7200,
        'forecast_with_headroom_seconds': forecast, 'whole_device_cap_bytes': 30000000000,
        'cpu_threads': 4, 'cpu_scoring_rss_gib': 4, 'available_host_floor_gib': 16,
        'free_disk_floor_gib': 150, 'additional_storage_plan_gib': 3., 'campaign_storage_plan_gib': 172.55,
        'dependency_manifests': {str(p): sha256(p/'manifest.json') for p in DEPENDENCIES},
        'input_sha256': inputs, 'gpu_admitted': False, 'final_test_queries_used': False,
        'full125m_projection_complete': False}
    STUDY.mkdir(); CODE.mkdir()
    for name in names:
        shutil.copyfile(Path(__file__).with_name(name), CODE/name)
    write_json(CODE/'manifest.json', {name: sha256(CODE/name) for name in names})
    write_json(STUDY/'contract.json', plan)
    write_json(STUDY/'preparation.json', {'status': 'passed', 'created_utc': now(),
        'parent_state_and_CPU_GPU_inference_audits': parents,
        'unchanged_worker_hash_matches_both_original_bindings': True,
        'atomic_hardlink_replacement_preserves_source_inode': True,
        'paired_resampling_matches_explicit_query_indexing': True,
        'missing_decision_refuses_admission': True, 'branch_directories_created': False,
        'GPU_used': False, 'seconds': time.monotonic()-started,
        'final_test_queries_used': False})
    write_json(STUDY/'execution.json', {'status': 'prepared_not_launched', 'created_utc': now(),
        'contract_sha256': sha256(STUDY/'contract.json'), 'manifest_sha256': sha256(CODE/'manifest.json'),
        'preparation_sha256': sha256(STUDY/'preparation.json')})
    print({'study': str(STUDY), 'status': 'prepared_not_admitted',
        'contract_sha256': sha256(STUDY/'contract.json'), 'manifest_sha256': sha256(CODE/'manifest.json'),
        'forecast_with_headroom_seconds': forecast}, flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        run()
