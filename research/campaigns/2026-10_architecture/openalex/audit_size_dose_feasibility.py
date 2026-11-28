"""CPU-only inspection of immutable 12M parents for a possible matched-dose study."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import time

import numpy as np
import torch

ROOT = Path('/data/openalex-denseon/20261012T073823Z')
C = ROOT/'research/fidelity-20261017'
OUT = C/'size-dose-feasibility-v1'


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*2**20), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_text())


def checked(path, digest, bindings):
    actual = sha(path)
    if actual != digest:
        raise ValueError('Changed feasibility input: '+str(path))
    bindings[str(path)] = actual


def state_hash(state):
    digest = hashlib.sha256()
    for key, value in sorted(state.items()):
        array = value.detach().cpu().contiguous().numpy()
        for part in [key.encode(), str(array.dtype).encode(), str(array.shape).encode(), array.tobytes()]:
            digest.update(part)
    return digest.hexdigest()


def run():
    started = time.monotonic()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('This inspection must remain CPU-only')
    execution = read(OUT/'execution.json')
    bindings = {str(OUT/'execution.json'): sha(OUT/'execution.json')}
    manifest = Path(__file__).with_name('manifest.json')
    checked(manifest, execution['manifest_sha256'], bindings)
    for name, digest in read(manifest).items():
        checked(manifest.parent/name, digest, bindings)
    if (OUT/'complete.json').exists():
        raise FileExistsError('Preserve previous feasibility result')
    deadline = min(time.time()+120, 1792283127)
    def check():
        if time.time() >= deadline:
            raise TimeoutError('Feasibility inspection deadline')
        if shutil.disk_usage(C).free < 150*2**30:
            raise MemoryError('Disk floor')
        available = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                             if line.startswith('MemAvailable:')))*1024
        if available < 16*2**30 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 > 4*2**30:
            raise MemoryError('Feasibility host-memory limit')
    for path, digest in execution['input_sha256'].items():
        check()
        checked(Path(path), digest, bindings)
    graph_path = ROOT/'training/uniform-12000000/graph'
    graph = read(graph_path/'complete.json')
    assert graph['status'] == 'passed' and graph['rows'] == 12000000 and graph['k'] == 15
    checked(ROOT/'qualified-selection/complete.json', graph['qualified_selection_sha256'], bindings)
    checked(ROOT/'candidate-pool/complete.json', graph['vector_gather_sha256'], bindings)
    for name in ['store_rows.u32.npy', 'neighbors.u32.npy']:
        checked(graph_path/name, graph['files'][name]['sha256'], bindings)
    rows = np.load(graph_path/'store_rows.u32.npy')
    neighbors = np.load(graph_path/'neighbors.u32.npy', mmap_mode='r')
    assert rows.shape == (12000000,) and rows.dtype == np.uint32
    assert neighbors.shape == (12000000, 15) and neighbors.dtype == np.uint32
    assert rows.min() >= 260000 and rows.max() < 24260000
    present = np.zeros(24260000, dtype=bool)
    present[rows] = True
    assert present.sum() == 12000000
    for size in [2000000, 4000000]:
        smaller = np.load(ROOT/f'training/uniform-{size}/graph/store_rows.u32.npy')
        np.testing.assert_array_equal(rows[:size], smaller)
    panel = read(C/'density-2m-v1/contract.json')
    refs = np.load(C/'density-2m-v1/reference_store_rows.u32.npy')
    queries = np.load(C/'density-2m-v1/query_store_rows.u32.npy')
    assert refs.shape == (2000000,) and not present[refs].any()
    np.testing.assert_array_equal(refs[:250000], np.arange(250000))
    np.testing.assert_array_equal(queries, np.arange(250000, 255000))
    assert not present[queries].any()
    for name in ['reference_store_rows.u32.npy', 'query_store_rows.u32.npy']:
        checked(C/'density-2m-v1'/name, panel['prepared_files'][name], bindings)
    assert not np.any((refs >= 255000) & (refs < 260000))
    records = []
    torch.set_num_threads(4)
    for dimension in [2, 3]:
        check()
        folder = ROOT/f'training/uniform-12000000/native-{dimension}d'
        receipt = read(folder/'complete.json')
        contract = read(folder/'contract.json')
        assert receipt['status'] == 'complete' and receipt['successful_updates'] == receipt['updates'] == 90000
        assert receipt['dimension'] == dimension and receipt['rows'] == 12000000
        checked(graph_path/'complete.json', receipt['graph_complete_sha256'], bindings)
        for name in ['checkpoint.pt', 'model.pt']:
            checked(folder/name, receipt['files'][name]['sha256'], bindings)
        saved = torch.load(folder/'checkpoint.pt', map_location='cpu', weights_only=False)
        exported = torch.load(folder/'model.pt', map_location='cpu', weights_only=False)
        assert saved['binding'] == exported['binding'] == contract
        assert all(receipt[k] == value for k, value in contract.items())
        assert saved['successful_updates'] == exported['successful_updates'] == 90000
        steps = sorted(set(float(s['step']) for s in saved['optimizer']['state'].values()))
        assert steps == [90000.]
        assert saved['model'].keys() == exported['model'].keys()
        for key, value in saved['model'].items():
            assert torch.equal(value, exported['model'][key]) and torch.isfinite(value).all()
        for state in saved['optimizer']['state'].values():
            assert all(torch.isfinite(value).all() for value in state.values() if isinstance(value, torch.Tensor))
        assert state_hash(saved['model']) == receipt['model_state_sha256']
        assert saved['scaler']['scale'] > 0
        for rng in [saved['generator'], saved['cpu_rng'], *saved['cuda_rng']]:
            assert rng.dtype == torch.uint8 and rng.ndim == 1 and rng.numel() > 0
        group, = saved['optimizer']['param_groups']
        assert group['lr'] == receipt['recipe']['learning_rate'] == .0003
        assert group['weight_decay'] == receipt['recipe']['weight_decay'] == .01
        assert contract['model_seed'] == 20261014 and contract['sampler_seed'] == 2026101401
        records.append({'dimension': dimension, 'parent': str(folder),
                        'completed_updates': 90000, 'optimizer_steps': steps,
                        'checkpoint_sha256': sha(folder/'checkpoint.pt'),
                        'model_sha256': sha(folder/'model.pt'),
                        'model_state_sha256': receipt['model_state_sha256'],
                        'finite_model_and_optimizer': True, 'export_matches_checkpoint': True,
                        'RNG_and_scaler_state_present': True,
                        'historical_fit_seconds': receipt['fit_seconds'],
                        'historical_device_peak_bytes': receipt['observed_device_peak_bytes']})
        del saved, exported
    check()
    assert not torch.cuda.is_initialized()
    predicted = sum(record['historical_fit_seconds'] / 90000 * 210000 for record in records)
    result = {'status': 'passed_cpu_feasibility_only',
        'completed_utc': datetime.now(timezone.utc).isoformat(),
        'worker_sha256': sha(Path(__file__)), 'input_sha256': bindings,
        'parents': records, 'training_rows': 12000000, 'nested_2m_and_4m_ID_prefixes_match': True,
        'training_IDs_disjoint_from_both_reference_panels_and_dev_queries': True,
        'final_test_rows_excluded_from_training_and_reference_IDs': True,
        'vector_family_disjointness_scope': 'Existing qualified-selection receipt; this inspection rechecks IDs, not vector families.',
        'qualified_12m_graph_mean_strict_recall_at15': graph['audit_attempts'][-1]['mean_strict_recall_at_15'],
        'target_for_cost_estimate_only': 300000, 'additional_successful_updates_per_dimension': 210000,
        'forecast_fit_seconds_both_dimensions': predicted,
        'forecast_with_20percent_margin_and_600seconds': predicted*1.2+600,
        'forecast_scope': 'Extrapolates October15 measured rates; not a current GPU qualification or quality forecast.',
        'proposed_interpretation': 'Matched successful-update budget comparison of existing2M and12M pipelines; graph builder/accuracy and per-point exposure also differ, so not an isolated sample-count causal estimate.',
        'prior_counterevidence': '2M and4M at30K were close on the original development panel; interval overlap was not an equivalence proof.',
        'source_vector_bytes_rehashed': False,
        'evaluation_coordinates_read': False, 'quality_scores_computed': False,
        'fresh_GPU_restart_qualified': False, 'training_runtime_prepared': False,
        'new_fit_admitted': False, 'new_storage_reserved': False,
        'gpu_used': False, 'final_test_queries_used': False,
        'seconds': time.monotonic()-started,
        'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'free_disk_bytes': shutil.disk_usage(C).free}
    # Only small immutable inputs need a closing stability check; graph and parent bytes are receipt-bound above.
    for record in records:
        folder = Path(record['parent'])
        checked(folder/'checkpoint.pt', record['checkpoint_sha256'], bindings)
        checked(folder/'model.pt', record['model_sha256'], bindings)
    check()
    result['seconds'] = time.monotonic()-started
    (OUT/'complete.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({'result': str(OUT/'complete.json'), 'seconds': result['seconds'],
                      'forecast_seconds_with_margin': result['forecast_with_20percent_margin_and_600seconds'],
                      'GPU_fit_admitted': False}), flush=True)


if __name__ == '__main__':
    run()
