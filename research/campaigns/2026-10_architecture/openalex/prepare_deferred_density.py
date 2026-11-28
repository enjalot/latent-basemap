"""Bind deferred original endpoints to a separate bounded execution window."""
import ast
import os
from pathlib import Path
import shutil
import time
import numpy as np
from deferred_density_common import (C, STUDY, FROZEN, ROOT, PANEL, read, now, guard,
    sha256, write_json, load_panel)
from score_validation import load_endpoint
from campaign_density_score import old_state


def run():
    started = time.monotonic()
    code = C/'deferred-native-density-code-v1'
    if STUDY.exists() or code.exists():
        raise FileExistsError('Existing registered attempt')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('Preparation must be CPU-only')
    guard()
    contract, refs, queries = load_panel()
    np.testing.assert_array_equal(queries, np.arange(250000, 255000))
    if len(refs) != 2000000 or np.intersect1d(refs, queries).size:
        raise ValueError('Changed evaluation population')
    paths = [PANEL/'contract.json', PANEL/'source-truth/complete.json',
             ROOT/'validation/source-truth/complete.json', ROOT/'validation/query-metadata.json',
             C/'affinity-sampler-gpu-v1/contract.json', C/'affinity-sampler-gpu-v1/launch.json',
             Path('/home/enjalot/code/latent-basemap/basemap/pumap/parametric_umap/models/mlp.py')]
    paths += [PANEL/name for name in contract['prepared_files']]
    endpoints = {}
    for rows in [4000000, 12000000]:
        for dimension in [2, 3]:
            endpoint = f'uniform-{rows}-{dimension}d'
            if endpoint not in contract['endpoints'] or (PANEL/'maps'/endpoint).exists():
                raise ValueError('Endpoint unavailable for completion')
            fit = ROOT/f'training/uniform-{rows}/native-{dimension}d'
            receipt = read(fit/'complete.json')
            model_sha = receipt['files']['model.pt']['sha256']
            if receipt['status'] != 'complete' or sha256(fit/'model.pt') != model_sha:
                raise ValueError('Unqualified original model')
            for name in ['native.py', 'train.py']:
                if sha256(FROZEN/name) != receipt['code_sha256'][name]:
                    raise ValueError('Native runtime changed')
            if sha256(paths[6]) != receipt['code_sha256']['mlp.py']:
                raise ValueError('Architecture changed')
            points, binding = load_endpoint(ROOT, endpoint)
            old, values, budgets, old_receipt = old_state(endpoint)
            np.testing.assert_array_equal(points, old)
            if points.shape != (255000, dimension) or not np.isfinite(points).all():
                raise ValueError('Invalid existing coordinates')
            graph = ROOT/f'training/uniform-{rows}/graph'
            if np.intersect1d(np.load(graph/'store_rows.u32.npy', mmap_mode='r'), np.concatenate([refs, queries])).size:
                raise ValueError('Training/evaluation overlap')
            endpoints[endpoint] = {'dimension': dimension, 'training_rows': rows,
                'model': str(fit/'model.pt'), 'model_sha256': model_sha,
                'fit_receipt_sha256': sha256(fit/'complete.json'), 'old_projection_binding': binding}
            paths += [fit/'model.pt', fit/'complete.json', graph/'complete.json', graph/'store_rows.u32.npy']
    names = ['deferred_density_common.py', 'project_deferred_density.py',
             'audit_deferred_density.py', 'run_deferred_density.py', 'prepare_deferred_density.py']
    for name in names:
        ast.parse((Path(__file__).parent/name).read_text())
    inputs = {str(p): sha256(p) for p in paths}
    if time.monotonic()-started > 300:
        raise TimeoutError('Preparation time cap')
    STUDY.mkdir()
    write_json(STUDY/'contract.json', {'status': 'registered', 'created_utc': now(),
        'purpose': 'Complete four original density-panel endpoints deferred when1M constant training became conditional.',
        'endpoints': endpoints, 'original_panel_contract_sha256': sha256(PANEL/'contract.json'),
        'input_sha256': inputs, 'priority_manifest_sha256': sha256(FROZEN/'manifest.json'),
        'projection': 'Copy original250K reference prefix and5K query tail byte-exactly; infer added1.75M references usingFP32 on normalized-half source inputs,TF32off.',
        'witnesses': 'Eight independently rebatched rows permodel, including original references, added references and queries, within1e-5abs/rel.',
        'scoring': 'Existing frozen original density scorer; same2M exact source truth,4budgets,complete ties,cohorts and original per-query prefix reproduction.',
        'quality_selection': 'Descriptive only;4M/12M original training doses differ. No newpromotion screen.',
        'projection_elapsed_cap_seconds': 600, 'program_elapsed_cap_seconds': 1200,
        'audit_elapsed_cap_seconds': 300, 'preparation_elapsed_cap_seconds': 300,
        'whole_device_cap_bytes': 30000000000, 'host_available_floor_gib': 16, 'free_disk_floor_gib': 150,
        'additional_storage_plan_gib': 0, 'storage_accounting': 'Uses previously reserved3GiB density-panel allocation; projected arrays total80.2MB.',
        'campaign_storage_plan_gib': 160.5,
        'start_after': 'Existing affinity GPU qualification terminal and actualcontroller/worker exit; then bothGPUleases/actualdeviceprocesschecks.',
        'deadline_utc': '2026-10-18T00:25:27Z', 'final_test_queries_used': False,
        'one_million_endpoints_remain_conditional': True})
    write_json(STUDY/'preflight.json', {'status': 'passed', 'created_utc': now(),
        'four_models_and_runtime_verified': True, 'original_coordinates_and_scores_verified': True,
        'training_disjoint_from_all_reference_and_query_rows': True, 'seconds': time.monotonic()-started,
        'new_coordinates_produced': False, 'cuda_used': False})
    code.mkdir()
    for name in names:
        shutil.copyfile(Path(__file__).parent/name, code/name)
    write_json(code/'manifest.json', {name: sha256(code/name) for name in names})
    write_json(STUDY/'execution.json', {'status': 'prepared', 'created_utc': now(),
        'contract_sha256': sha256(STUDY/'contract.json'), 'manifest_sha256': sha256(code/'manifest.json'),
        'frozen_code': str(code), 'preflight_sha256': sha256(STUDY/'preflight.json')})
    print({'study': str(STUDY), 'seconds': time.monotonic()-started,
           'contract_sha256': sha256(STUDY/'contract.json'), 'manifest_sha256': sha256(code/'manifest.json')})


if __name__ == '__main__':
    run()
