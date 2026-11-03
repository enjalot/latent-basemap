"""Project and score fixed300K native controls on the already registered2M panel."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import signal
import time
os.environ['NVIDIA_TF32_OVERRIDE'] = '0'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import numpy as np
from common import ROOT, disk_guard, sha256, write_json
from gpu import GpuLease
from campaign_density import CAMPAIGN, PANEL, check_time, interrupt, load_panel, source_store, normalized
from campaign_density_score import exhaustive_witnesses, truth_arrays, old_state as previous_state
from score_validation import map_recall, query_metadata
from campaign_priority import require_relinquished

STUDY = CAMPAIGN / 'density-300k-v1'


def load_current_panel():
    require_relinquished()
    contract, refs, queries = load_panel()
    plan = json.loads((STUDY / 'contract.json').read_text())
    if (plan['panel_contract_sha256'] != sha256(PANEL / 'contract.json') or
            plan['target_total_updates'] != 300000 or
            plan['endpoints'] != ['provider', '2m-constant-2d-300000', '2m-constant-3d-300000']):
        raise ValueError('Changed fixed300K comparison')
    if sha256(Path(__file__)) != plan['worker_sha256']:
        raise ValueError('Changed frozen supplemental worker')
    return {**contract, 'endpoints': plan['endpoints']}, refs, queries


def old_state(endpoint):
    if endpoint == 'provider':
        return previous_state(endpoint)
    match = re.fullmatch(r'2m-constant-(2|3)d-300000', endpoint)
    if not match:
        raise ValueError('Unregistered current native endpoint')
    dimension = int(match.group(1))
    directory = CAMPAIGN / f'dose/constant-{dimension}d/u0300000'
    receipt = json.loads((directory / 'complete.json').read_text())
    score = json.loads((directory / 'score.json').read_text())
    if (receipt['completed_total'] != 300000 or receipt['status'] != 'complete' or
            score['status'] != 'complete' or score['final_test_queries_used'] or
            score['binding']['fit_receipt_sha256'] != sha256(directory / 'complete.json')):
        raise ValueError('Unqualified fixed300K original score')
    path = directory / 'evaluation.f32.npy'
    if sha256(path) != receipt['files']['evaluation.f32.npy'] or sha256(directory / 'recall.f64.npy') != score['recall_sha256']:
        raise ValueError('Changed original300K coordinates or recall')
    return np.load(path), np.load(directory / 'recall.f64.npy'), score['budgets'], score


def project():
    stage_started = time.monotonic()
    contract, refs, queries = load_current_panel()
    import torch
    import native
    from score_validation import load_endpoint
    original = json.loads((ROOT / 'training/uniform-2000000/native-2d/complete.json').read_text())
    for filename in ['native.py', 'train.py']:
        if sha256(Path(__file__).with_name(filename)) != original['code_sha256'][filename]:
            raise ValueError('Native runtime changed')
    architecture = Path('/home/enjalot/code/latent-basemap/basemap/pumap/parametric_umap/models/mlp.py')
    if sha256(architecture) != original['code_sha256']['mlp.py']:
        raise ValueError('Native architecture changed')
    source = source_store()
    n = len(refs)
    maps = STUDY / 'maps'
    maps.mkdir(exist_ok=True)
    spec = {}
    arrays = {}
    parent_points = {}
    for endpoint in contract['endpoints']:
        if endpoint.startswith('tsne-'):
            continue
        folder = maps / endpoint
        folder.mkdir(exist_ok=False)
        if endpoint == 'provider':
            points, binding = load_endpoint(ROOT, endpoint)
            source_ids = np.load(PANEL / 'reference_source_rows.u32.npy')
            atlas = np.load(ROOT / 'supplied-atlas/coordinates.f32.npy', mmap_mode='r')
            array = np.lib.format.open_memmap(folder / 'coordinates.f32.npy', mode='w+', dtype='<f4', shape=(n + len(queries), 2))
            for begin in range(0, n, 32768):
                end = min(begin + 32768, n)
                array[begin:end] = atlas[source_ids[begin:end]]
                check_time()
            array[n:] = points[250000:255000]
            np.testing.assert_array_equal(array[:250000], points[:250000])
            if not np.isfinite(array).all():
                raise ValueError('Invalid provider coordinates')
            array.flush()
            write_json(folder / 'complete.json', {'status': 'complete', 'endpoint': endpoint,
                'dimension': 2, 'references': n, 'queries': len(queries), 'binding': binding,
                'coordinate_sha256': sha256(folder / 'coordinates.f32.npy'),
                'panel_contract_sha256': sha256(PANEL / 'contract.json'),
                'study_contract_sha256': sha256(STUDY / 'contract.json'),
                'original_reference_and_query_coordinates_reproduced_exactly': True,
                'final_test_queries_used': False})
            continue
        match = re.fullmatch(r'uniform-(4000000|12000000)-(2|3)d', endpoint)
        if match:
            rows, dim = map(int, match.groups())
            fit = ROOT / f'training/uniform-{rows}/native-{dim}d'
            receipt = json.loads((fit / 'complete.json').read_text())
            model_sha = receipt['files']['model.pt']['sha256']
            points, projection_binding = load_endpoint(ROOT, endpoint)
        else:
            match = re.fullmatch(r'2m-constant-(2|3)d-300000', endpoint)
            if not match:
                raise ValueError('Unknown native endpoint')
            dim = int(match.group(1))
            fit = CAMPAIGN / f'dose/constant-{dim}d/u0300000'
            receipt = json.loads((fit / 'complete.json').read_text())
            if receipt['completed_total'] != 300000:
                raise ValueError('Incomplete fixed300K trajectory')
            model_sha = receipt['files']['model.pt']
            coordinate_sha = receipt['files']['evaluation.f32.npy']
            if sha256(fit / 'evaluation.f32.npy') != coordinate_sha:
                raise ValueError('Changed300K validation projection')
            points = np.load(fit / 'evaluation.f32.npy')
            projection_binding = {'coordinate_sha256': coordinate_sha}
        if receipt['status'] != 'complete' or sha256(fit / 'model.pt') != model_sha:
            raise ValueError('Unqualified native weights')
        arrays[endpoint] = np.lib.format.open_memmap(folder / 'coordinates.f32.npy', mode='w+', dtype='<f4', shape=(n + len(queries), dim))
        arrays[endpoint][:] = np.nan
        arrays[endpoint][:250000] = points[:250000]
        arrays[endpoint][n:] = points[250000:255000]
        parent_points[endpoint] = points
        spec[endpoint] = {'dimension': dim, 'model': str(fit / 'model.pt'), 'model_sha256': model_sha,
            'fit_receipt_sha256': sha256(fit / 'complete.json'), 'parent_projection': projection_binding}
    disk_guard(ROOT, 2**30)
    started = time.monotonic()
    checks = {}
    with GpuLease('openalex-density2m-fixed300k-projection', ROOT) as lease:
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.set_per_process_memory_fraction(.8)
        models = {}
        for endpoint, info in spec.items():
            saved = torch.load(info['model'], map_location='cpu', weights_only=False)
            model = native.make_model(info['dimension']).eval()
            model.load_state_dict(saved['model'])
            models[endpoint] = model
        covered = 0
        with torch.inference_mode():
            for begin in range(250000, n, 16384):
                check_time()
                end = min(begin + 16384, n)
                # Preserve the trained input quantization, then use full-fp32 inference.
                inputs = normalized(source[refs[begin:end]]).astype(np.float16).astype(np.float32)
                device = torch.from_numpy(inputs).cuda()
                for endpoint, model in models.items():
                    values = model(device).cpu().numpy()
                    if not np.isfinite(values).all():
                        raise ValueError('Nonfinite projected points')
                    arrays[endpoint][begin:end] = values
                covered += end - begin
                lease.check()
                write_json(STUDY / 'projection-progress.json', {'status': 'projecting', 'added_rows': covered,
                    'total_added_rows': n - 250000, 'seconds': time.monotonic() - started})
            if covered != n - 250000:
                raise ValueError('Missing projected references')
            witnesses = np.array([250000, 250001, 1111111, 1999999])
            inputs = normalized(source[refs[witnesses]]).astype(np.float16).astype(np.float32)
            for endpoint, model in models.items():
                small = model(torch.from_numpy(inputs).cuda()).cpu().numpy()
                expected = arrays[endpoint][witnesses]
                np.testing.assert_allclose(small, expected, atol=1e-5, rtol=1e-5)
                checks[endpoint] = {'reference_indices': witnesses.tolist(),
                    'batch_shape_max_absolute_difference': float(np.abs(small - expected).max()),
                    'rtol': 1e-5, 'atol': 1e-5, 'status': 'passed'}
        lease.check(force=True)
    for endpoint, array in arrays.items():
        points = parent_points[endpoint]
        np.testing.assert_array_equal(array[:250000], points[:250000])
        np.testing.assert_array_equal(array[n:], points[250000:255000])
        if not np.isfinite(array).all():
            raise ValueError('Incomplete native map')
        array.flush()
        folder = maps / endpoint
        write_json(folder / 'complete.json', {'status': 'complete', 'endpoint': endpoint,
            'dimension': spec[endpoint]['dimension'], 'references': n, 'queries': len(queries),
            'binding': spec[endpoint], 'panel_contract_sha256': sha256(PANEL / 'contract.json'),
                'study_contract_sha256': sha256(STUDY / 'contract.json'),
            'code_sha256': sha256(Path(__file__)), 'coordinate_sha256': sha256(folder / 'coordinates.f32.npy'),
            'original_reference_and_query_coordinates_reproduced_exactly': True,
            'new_reference_batch_witnesses': checks[endpoint],
            'inference': 'normalized fp16 inputs promoted tofp32; fullfp32 weights; TF32 disabled',
            'final_test_queries_used': False})
    write_json(STUDY / 'projection-complete.json', {'status': 'complete', 'endpoints': ['provider', *spec],
        'seconds': time.monotonic() - started, 'seconds_total': time.monotonic() - stage_started,
        'peak_device_bytes': lease.peak_bytes,
        'map_receipt_sha256': {name: sha256(maps / name / 'complete.json') for name in ['provider', *spec]},
        'final_test_queries_used': False})


def evaluate(endpoint, contract, truth, old_truth):
    directory = STUDY / 'maps' / endpoint
    receipt = json.loads((directory / 'complete.json').read_text())
    if receipt['status'] != 'complete' or receipt['final_test_queries_used']:
        raise ValueError('Unqualified density coordinates')
    if receipt['study_contract_sha256'] != sha256(STUDY / 'contract.json'):
        raise ValueError('Changed supplemental density study')
    if receipt['panel_contract_sha256'] != sha256(PANEL / 'contract.json'):
        raise ValueError('Mismatched coordinate population')
    path = directory / 'coordinates.f32.npy'
    if sha256(path) != receipt['coordinate_sha256']:
        raise ValueError('Changed density coordinates')
    points = np.load(path, mmap_mode='r')
    n = contract['references']
    if points.shape != (n + contract['queries'], receipt['dimension']) or not np.isfinite(points).all():
        raise ValueError('Invalid density map shape/values')
    old, old_values, old_budgets, old_receipt = old_state(endpoint)
    np.testing.assert_array_equal(points[:250000], old[:250000])
    np.testing.assert_array_equal(points[n:], old[250000:])
    started = time.monotonic()
    prefix_values, _ = map_recall(points[:250000], points[n:], *old_truth, 15, [15, 250, 2000])
    np.testing.assert_array_equal(prefix_values, old_values[:, [old_budgets.index(k) for k in [15, 250, 2000]]])
    budgets = contract['map_budgets']
    values, ties = map_recall(points[:n], points[n:], *truth, 15, budgets)
    witnesses = exhaustive_witnesses(points[:n], points[n:], *truth, values, budgets)
    metadata = query_metadata(ROOT)
    macros = {}
    for field in ['field', 'decade', 'type']:
        labels = np.array([item[field] or 'unknown' for item in metadata])
        groups = [values[labels == label].mean(axis=0) for label in np.unique(labels)
                  if np.count_nonzero(labels == label) >= 20]
        macros[field] = np.mean(groups, axis=0).tolist()
    np.save(directory / 'recall.f64.npy', values)
    write_json(directory / 'score.json', {'status': 'complete', 'endpoint': endpoint,
        'dimension': receipt['dimension'], 'budgets': budgets, 'source_k': 15,
        'references': n, 'queries': len(values), 'recall': values.mean(axis=0).tolist(),
        'cohort_macro': macros, 'boundary_ties': ties, 'exhaustive_witnesses': witnesses,
        'unique_reference_positions': len(np.unique(points[:n], axis=0)),
        'original_250k_prefix': {'budgets': [15, 250, 2000], 'recall': prefix_values.mean(axis=0).tolist(),
            'all_per_query_scores_reproduced_exactly': True},
        'truth_sha256': sha256(PANEL / 'source-truth/complete.json'),
        'map_receipt_sha256': sha256(directory / 'complete.json'),
        'recall_sha256': sha256(directory / 'recall.f64.npy'),
        'code_sha256': sha256(Path(__file__)), 'seconds': time.monotonic() - started,
        'scored_utc': datetime.now(timezone.utc).isoformat(), 'final_test_queries_used': False,
        'interpretation': 'Reference-density stress on the same development queries; not a new independent test or full125M recall'})
    print(json.dumps({'scored': endpoint, 'recall': values.mean(axis=0).tolist()}), flush=True)


def score_all():
    contract, _, _ = load_current_panel()
    truth = truth_arrays(PANEL / 'source-truth', nested=True)
    old_truth = truth_arrays(ROOT / 'validation/source-truth')
    deadline = datetime.fromisoformat(contract['deadline_utc'].replace('Z', '+00:00')).timestamp()
    failures = {}
    while time.time() < deadline:
        check_time()
        for endpoint in contract['endpoints']:
            folder = STUDY / 'maps' / endpoint
            if endpoint in failures or (folder / 'score.json').exists() or not (folder / 'complete.json').exists():
                continue
            if endpoint.startswith('2m-'):
                dimension = endpoint.split('-')[2]
                if not (CAMPAIGN / f'dose/constant-{dimension}/u0300000/score.json').exists():
                    continue
            try:
                write_json(STUDY / 'scoring-progress.json', {'status': 'scoring', 'endpoint': endpoint,
                    'pid': os.getpid(), 'failures': failures, 'updated_utc': datetime.now(timezone.utc).isoformat()})
                evaluate(endpoint, contract, truth, old_truth)
            except Exception as exc:
                failures[endpoint] = repr(exc)
        results = {}
        for endpoint in contract['endpoints']:
            path = STUDY / 'maps' / endpoint / 'score.json'
            if path.exists():
                result = json.loads(path.read_text())
                results[endpoint] = {**result, 'score_sha256': sha256(path), 'score': str(path)}
        done = len(results) == len(contract['endpoints'])
        write_json(STUDY / 'summary.json', {'status': 'complete' if done else 'running',
            'updated_utc': datetime.now(timezone.utc).isoformat(), 'results': results, 'failures': failures,
            'contract_sha256': sha256(STUDY / 'contract.json'), 'budgets': contract['map_budgets'],
            'references': 2000000, 'queries': 5000,
            'same_reference_fraction': [{'old_budget': 250, 'new_budget': 2000}, {'old_budget': 2000, 'new_budget': 16000}],
            'scope': 'Same reused development queries; new exact source truth on denser2M references; fixed300K controls, no peak selection or full125M claim',
            'final_test_queries_used': False})
        terminal = done or len(results) + len(failures) == len(contract['endpoints'])
        write_json(STUDY / 'scoring-progress.json', {'status': 'complete' if done else 'incomplete' if terminal else 'watching',
            'pid': os.getpid(), 'failures': failures, 'scored_endpoints': len(results),
            'updated_utc': datetime.now(timezone.utc).isoformat()})
        if terminal:
            return
        time.sleep(5)


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, interrupt); signal.signal(signal.SIGINT, interrupt)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['project', 'score'], required=True)
    args = parser.parse_args()
    project() if args.stage == 'project' else score_all()
