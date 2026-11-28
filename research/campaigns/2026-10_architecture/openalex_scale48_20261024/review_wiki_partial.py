"""Canonical full-dose fit audit for Wikipedia4M with explicitly partial public roles."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def audit(fit_path: Path, role_audit_path: Path, job_path: Path, graph_path: Path, output: Path):
    import torch
    torch.set_num_threads(2)
    fit, roles, job = (json.loads(p.read_text()) for p in
                       (fit_path, role_audit_path, job_path))
    errors, checked = [], []

    def check(ok, message):
        if not ok:
            errors.append(message)

    def file(path, digest):
        actual = sha(path)
        checked.append({'path': str(path), 'sha256': actual})
        check(actual == digest, f'file digest mismatch: {path}')

    binding = fit['binding']
    binding_sha = hashlib.sha256(json.dumps(binding, sort_keys=True,
                                separators=(',', ':')).encode()).hexdigest()
    check(fit['status'] == job['status'] == 'complete', 'fit/job incomplete')
    check(binding_sha == fit['binding_sha256'], 'fit binding content mismatch')
    check(roles['status'] == 'passed' and not roles['failures'], 'role audit failed')
    check(roles['manifest_sha256'] == binding['role_manifest_sha256'], 'role audit belongs to another manifest')
    file(binding['role_manifest_path'], binding['role_manifest_sha256'])
    manifest = json.loads(Path(binding['role_manifest_path']).read_text())
    recipe = binding['recipe']
    expected_updates = round(4 * .6782 * binding['edge_count'] / round(8192 * .05))
    check(recipe['dose_multiplier'] == 4, 'noncanonical dose')
    check(recipe['seed'] == 42, 'noncanonical seed')
    check(expected_updates == recipe['horizon_updates'] == fit['target_updates']
          == fit['realized_positive_lr_updates'], 'incomplete or incorrect full-dose horizon')
    check(fit['actual_positive_pairs'] == expected_updates * round(16384 * .1), 'positive pair accounting mismatch')
    expected_epochs = math.ceil(expected_updates * 1638 / binding['edge_count'])
    check(recipe['n_epochs'] == binding['constructor']['n_epochs'] == expected_epochs,
          'epoch budget differs from registered horizon law')
    expected_constructor = {'low_dim_kernel': 'umap', 'a': 1.9328, 'b': .7905,
                            'batch_size': 16384, 'pos_ratio': .1,
                            'architecture': 'residual_bottleneck', 'hidden_dim': 2048,
                            'n_layers': 3, 'learning_rate': .001, 'lr_schedule': 'cosine',
                            'neg_tanh_gamma': 4., 'fneg_weight': 1., 'correlation_weight': 0.,
                            'require_full_budget': True, 'use_amp': True,
                            'weighted_edge_sampling': False,
                            'rankneg_window': round(binding['train_rows'] * .25)}
    expected_constructor.update(n_components=binding['dimension'], n_neighbors=15,
                                total_steps_estimate=expected_updates,
                                positive_target_mode='binary', use_batchnorm=False,
                                use_dropout=False, kernel_alpha=1.0)
    for key, value in expected_constructor.items():
        check(binding['constructor'][key] == value, f'constructor mismatch: {key}')
    file(binding['edges_path'], binding['edges_sha256'])
    fuzzy_path = Path(binding['edges_path']).parent / 'fuzzy_receipt.json'
    file(fuzzy_path, binding['edges_receipt_sha256'])
    fuzzy = json.loads(fuzzy_path.read_text())
    check(fuzzy['edge_count'] == binding['edge_count'] == recipe['edge_count'],
          'horizon uses a different fuzzy edge count')
    file(graph_path, fuzzy['graph_receipt_sha256'])
    graph = json.loads(graph_path.read_text())
    check(graph['status'] == 'complete' and graph['exact_sample_audit']['gate']['passed'], 'graph not qualified')
    check(graph['source_manifest_id'] == binding['role_manifest_id'], 'graph uses different roles')
    file(fit['model_path'], fit['model_sha256'])
    saved = torch.load(fit['model_path'], map_location='cpu', weights_only=False)
    state_hash = hashlib.sha256()
    for name, tensor in sorted(saved['model_state_dict'].items()):
        state_hash.update(name.encode())
        values = tensor.detach().cpu().contiguous().numpy()
        check(np.isfinite(values).all(), f'nonfinite model tensor: {name}')
        state_hash.update(values.tobytes())
    check(state_hash.hexdigest() == fit['trained_state_sha256'], 'saved state differs from trained state')
    reload = fit['saved_model_reload_validation']
    check(reload['passed'] and reload['projection_bitwise_equal']
          and reload['weights_sha256'] == state_hash.hexdigest(), 'saved-model replay check failed')
    check(binding['train_rows']==4000000 and manifest['dataset_id']=='minilm-wikipedia-en', 'partial adapter is restricted to Wikipedia4M')
    role_names = {'train': {524288: 'train_512k', 2000000: 'train_2m', 4000000: 'train_4m'}[binding['train_rows']],
                  'dev_queries': 'dev_queries', 'ref_heldout': 'ref_heldout',
                  'projection': 'proj_4m'}
    check(set(fit['inference_roles']) == set(role_names), 'unexpected or sealed inference role')
    expected_rows = {'train': binding['train_rows'], 'dev_queries': 4096,
                     'ref_heldout': 1000000, 'projection': 4000000}
    coordinate_checks = {}
    for role, item in fit['inference_roles'].items():
        record = item['coordinates']
        file(record['path'], record['sha256'])
        a = np.load(record['path'], mmap_mode='r', allow_pickle=False)
        check(a.dtype == np.float32 and a.shape == (expected_rows[role], binding['dimension'])
              and np.isfinite(a).all(), f'invalid coordinates: {role}')
        check(item['coordinates_scattered_to_manifest_order'], f'unrestored row order: {role}')
        name = role_names[role]
        check(binding['source_store_identity']['role_id_file_sha256'][role]
              == manifest['role_id_sha256'][name], f'wrong stable IDs: {role}')
        check(binding['source_store_identity']['role_store_rows_file_sha256'][role]
              == manifest['role_array_sha256'][name], f'wrong selector: {role}')
        coordinate_checks[role] = {'shape': list(a.shape), 'sha256': record['sha256'], 'finite': True}
    before = json.loads(Path(job['source_snapshot_before']['path']).read_text())['files']
    after = json.loads(Path(job['source_snapshot_after']['path']).read_text())['files']
    dependencies = [p for p in before if p.startswith('basemap/pumap/')]
    dependencies += ['basemap/run_controller.py', 'experiments/benchmark_20261019/parametric_fit.py',
                     'experiments/benchmark_20261019/native_fit.py', 'experiments/benchmark_20261019/source_store.py',
                     'experiments/sandbox/knobs_2m.py', 'experiments/sandbox/image_map_pipeline.py']
    changed_dependencies = [p for p in dependencies if before.get(p) != after.get(p)]
    check(not changed_dependencies, f'execution dependency changed during fit: {changed_dependencies}')
    check(before['experiments/benchmark_20261019/parametric_fit.py'] == binding['runner_source_sha256'], 'runner hash mismatch')
    check(before['basemap/pumap/parametric_umap/core.py'] == binding['core_source_sha256'], 'core hash mismatch')
    freeze_path = Path('/data2/latent-basemap-research/benchmark-20261019/registrations/evaluation-freeze-v1.json')
    freeze = json.loads(freeze_path.read_text())
    check(sha(freeze_path) == '794ea32814debe4713223d4cbd1243ae501900826d30d8354aa374db124dab09',
          'evaluation freeze changed')
    check(datetime.fromisoformat(freeze['frozen_utc']) < datetime.fromisoformat(job['started_utc']),
          'fit started before evaluation freeze')
    frozen_sources = {entry['path']:entry['sha256'] for entry in freeze['recipe_sources']}
    for key in ('source_base_kwargs', 'source_horizon', 'source_recipe'):
        source_path = recipe[key+'_path']; digest = recipe[key+'_sha256']
        file(source_path,digest)
        check(frozen_sources.get(source_path) == digest, f'unfrozen recipe source: {key}')
    check(frozen_sources.get(str(Path(__file__).with_name('parametric_fit.py').resolve()))
          == binding['runner_source_sha256'], 'fit runner differs from registered recipe')
    result = {'schema': 'benchmark-parametric-fit-wikipedia4m-partial-review-v1',
              'status': 'passed' if not errors else 'failed', 'reviewed_utc': datetime.now(timezone.utc).isoformat(),
              'fit_receipt': {'path': str(fit_path), 'sha256': sha(fit_path)},
              'role_audit': {'path': str(role_audit_path), 'sha256': sha(role_audit_path)},
              'job_receipt': {'path': str(job_path), 'sha256': sha(job_path)},
              'binding_sha256': binding_sha, 'expected_updates': expected_updates,
              'expected_epochs': expected_epochs, 'seed': recipe['seed'],
              'frozen_evaluation': {'path': str(freeze_path), 'sha256': sha(freeze_path)},
              'saved_model_state_sha256': state_hash.hexdigest(), 'coordinates': coordinate_checks,
              'checked_files': checked, 'changed_execution_dependencies': changed_dependencies,
              'other_code_changes_during_fit': job['source_files_changed_during_job'],
              'scope': 'Independent saved-artifact/hash/recipe/dose audit. Does not retrain or infer queries; reload witness is separately produced by the fitter.',
              'test_queries_opened': False, 'failures': errors}
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('fit', 'role-audit', 'job', 'graph', 'output'):
        p.add_argument('--' + key, required=True, type=Path)
    a = p.parse_args()
    result = audit(a.fit, a.role_audit, a.job, a.graph, a.output)
    print(json.dumps({'status': result['status'], 'failures': result['failures']}))
    raise SystemExit(0 if result['status'] == 'passed' else 1)


if __name__ == '__main__':
    main()
