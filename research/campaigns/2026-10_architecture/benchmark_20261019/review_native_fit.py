"""Independent manager audit of a completed native fit and saved artifacts.

Loads model/checkpoint tensors on CPU, without reading test vectors or running
inference. A scheduler output-path mismatch is accepted only through a bound
recovery record and a process that otherwise exited successfully.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def audit(fit_path, spec_path, role_audit_path, job_path, graph_path, output,
          path_recovery=None, freeze_path=None):
    if output.exists():
        raise FileExistsError(output)
    import torch
    torch.set_num_threads(2)
    fit, spec, roles, job, graph = (json.loads(p.read_text()) for p in
                                  (fit_path, spec_path, role_audit_path, job_path, graph_path))
    errors, checked = [], []

    def check(value, message):
        if not value:
            errors.append(message)

    def file(path, expected):
        actual = sha(path)
        checked.append({'path': str(Path(path).resolve()), 'sha256': actual})
        check(actual == expected, f'file digest mismatch: {path}')

    binding_path = fit_path.parent / 'fit_binding.json'
    binding = json.loads(binding_path.read_text())
    binding_sha = canonical(binding)
    check(fit['status'] == 'complete', 'fit is incomplete')
    check(binding_sha == fit['binding_sha256'], 'fit binding content mismatch')
    check(roles['status'] == 'passed' and not roles['failures'], 'role audit failed')
    check(roles['manifest_sha256'] == binding['role_manifest_sha256'], 'role audit uses another manifest')
    file(binding['role_manifest_path'], binding['role_manifest_sha256'])
    manifest = json.loads(Path(binding['role_manifest_path']).read_text())
    check(manifest['dataset_id'] == 'openalex-denseon', 'native recipe used outside OpenAlex')
    rows, dimension = int(binding['rows']), int(binding['dimension'])
    expected_updates = round(15000 * rows / 2000000)
    check(expected_updates == spec['updates'] == binding['updates'] == fit['target_updates']
          == fit['successful_updates'], 'incorrect or incomplete native update horizon')
    check(binding['model_seed'] == 20261014 and binding['sampler_seed'] == 2026101401,
          'noncanonical model/sampler seeds')
    expected_recipe = {'a': 1.9328, 'b': .7905, 'batch_size': 16384,
                       'fog_band': [.1, .4], 'hidden_dim': 2048, 'input_dim': 768,
                       'learning_rate': .0003, 'n_layers': 3, 'neck_fraction': .75,
                       'negative_cap': 4., 'positive_pairs': 1638, 'weight_decay': .01}
    for key, value in expected_recipe.items():
        check(binding['recipe'].get(key) == value, f'noncanonical recipe: {key}')
    file(graph_path, binding['graph_receipt_sha256'])
    check(graph['status'] == 'complete' and graph['exact_sample_audit']['gate']['passed'],
          'source graph is not qualified')
    check(graph['source_manifest_id'] == binding['role_manifest_id'] and graph['rows'] == rows,
          'graph role identity/size mismatch')
    file(graph['artifacts']['knn_indices.npy']['path'], binding['graph_indices_sha256'])
    for name in ('model', 'checkpoint'):
        file(fit[f'{name}_path'], fit[f'{name}_sha256'])
    model = torch.load(fit['model_path'], map_location='cpu', weights_only=False)
    checkpoint = torch.load(fit['checkpoint_path'], map_location='cpu', weights_only=False)
    check(model['binding'] == binding and model['binding_sha256'] == binding_sha,
          'saved model does not bind this fit')
    check(checkpoint['binding_sha256'] == binding_sha, 'checkpoint fit binding mismatch')
    check(model['successful_updates'] == checkpoint['successful_updates'] == expected_updates,
          'saved model/checkpoint dose mismatch')
    check(model['dimension'] == dimension, 'saved model dimension mismatch')
    check(set(model['model']) == set(checkpoint['model']), 'checkpoint tensor keys differ')
    state = hashlib.sha256()
    for key, tensor in sorted(model['model'].items()):
        a = tensor.detach().cpu().contiguous().numpy()
        check(np.isfinite(a).all(), f'nonfinite model tensor: {key}')
        check(torch.equal(tensor, checkpoint['model'][key]), f'checkpoint tensor differs: {key}')
        state.update(key.encode()); state.update(str(a.dtype).encode())
        state.update(str(a.shape).encode()); state.update(a.tobytes())
    check(state.hexdigest() == fit['model_state_sha256'], 'trained model state digest mismatch')
    check(all(fit['checkpoint_replay_validation'].values()), 'serialized next-update replay failed')
    role_names = {'train': {524288:'train_512k',2000000:'train_2m',4000000:'train_4m'}[rows],
                  'dev_queries':'dev_queries','ref_heldout':'ref_heldout',
                  'projection':{524288:'proj_1m',2000000:'proj_4m',4000000:'proj_8m'}[rows]}
    check(set(fit['inference_roles']) == set(role_names), 'unexpected inference roles')
    expected_rows = {'train':rows,'dev_queries':4096,'ref_heldout':1000000,'projection':2*rows}
    coordinate_checks = {}
    for role, item in fit['inference_roles'].items():
        record = item['coordinates']; file(record['path'], record['sha256'])
        a = np.load(record['path'], mmap_mode='r', allow_pickle=False)
        check(a.dtype == np.float32 and a.shape == (expected_rows[role],dimension)
              and np.isfinite(a).all(), f'invalid coordinates: {role}')
        name = role_names[role]
        check(item['ids_sha256'] == manifest['role_id_sha256'][name], f'wrong IDs: {role}')
        file(item['ids_path'], item['ids_sha256'])
        check(binding['audited_role_contract']['role_store_rows_file_sha256'][role]
              == manifest['role_array_sha256'][name], f'wrong selector: {role}')
        coordinate_checks[role] = {'shape':list(a.shape),'sha256':record['sha256'],'finite':True}
    before = json.loads(Path(job['source_snapshot_before']['path']).read_text())['files']
    after = json.loads(Path(job['source_snapshot_after']['path']).read_text())['files']
    dependencies = ['experiments/benchmark_20261019/native_fit.py',
                    'experiments/benchmark_20261019/source_store.py', 'experiments/openalex/native.py',
                    'basemap/run_controller.py']
    dependencies += [p for p in before if p.startswith('basemap/pumap/')]
    changed = [p for p in dependencies if before.get(p) != after.get(p)]
    check(not changed, f'fit dependency changed during execution: {changed}')
    check(before[dependencies[0]] == binding['runner_code_sha256'], 'runner source digest mismatch')
    check(before['basemap/pumap/parametric_umap/models/mlp.py'] == binding['model_code_sha256'],
          'model architecture source digest mismatch')
    native_source = Path(__file__).resolve().parents[1] / 'openalex/native.py'
    # The first campaign scheduler snapshot omitted experiments/openalex.
    # Its independent pre-fit freeze and the fit's own hash still bind this
    # unchanged dependency. Record the gap rather than inventing a snapshot.
    freeze = json.loads(freeze_path.read_text())
    frozen_native = [entry for entry in freeze['recipe_sources']
                     if Path(entry['path']).resolve() == native_source]
    check(freeze['status'] == 'frozen' and len(frozen_native) == 1,
          'missing pre-fit native source freeze')
    file(native_source, binding['training_code_sha256'])
    check(frozen_native[0]['sha256'] == binding['training_code_sha256'],
          'native source differs from pre-fit freeze')
    check(datetime.fromisoformat(freeze['frozen_utc']) < datetime.fromisoformat(job['started_utc']),
          'recipe freeze is later than fit start')
    native_snapshot_gap = 'experiments/openalex/native.py' not in before
    if not native_snapshot_gap:
        check(before['experiments/openalex/native.py'] == binding['training_code_sha256'],
              'training source snapshot digest mismatch')
    recovery_binding = None
    if job['status'] != 'complete':
        check(path_recovery is not None, 'scheduler failure lacks a recovery record')
        if path_recovery:
            recovery = json.loads(path_recovery.read_text())
            check(recovery['schema'] == 'completed-native-fit-output-path-recovery-v1'
                  and recovery['status'] == 'verified_complete_model_path_recovery'
                  and recovery['retrained'] is False, 'invalid path recovery record')
            check(job['returncode'] == 0 and job['reason'].startswith('exit_code=0, missing_outputs='),
                  'scheduler failed beyond output path mismatch')
            file(fit_path, recovery['fit']['receipt_sha256'])
            file(spec_path, recovery['fit']['spec_sha256'])
            file(job_path, recovery['scheduler']['receipt_sha256'])
            check(Path(spec['output_dir']).resolve() == fit_path.parent.resolve(),
                  'completed fit differs from actual configured output')
            check((fit_path.parent/'complete.json').is_file(), 'missing actual completion sentinel')
            check(str(fit_path.parent/'complete.json') not in job['expected_outputs'],
                  'scheduler mismatch does not describe the actual output')
            recovery_binding = {'path':str(path_recovery),'sha256':sha(path_recovery)}
    result = {'schema':'benchmark-native-fit-manager-review-v1',
              'status':'passed' if not errors else 'failed',
              'reviewed_utc':datetime.now(timezone.utc).isoformat(),
              'fit_receipt':{'path':str(fit_path),'sha256':sha(fit_path)},
              'fit_spec':{'path':str(spec_path),'sha256':sha(spec_path)},
              'role_audit':{'path':str(role_audit_path),'sha256':sha(role_audit_path)},
              'job_receipt':{'path':str(job_path),'sha256':sha(job_path)},
              'path_recovery':recovery_binding,'expected_updates':expected_updates,
              'freeze':{'path':str(freeze_path),'sha256':sha(freeze_path)},
              'native_source_snapshot_gap':native_snapshot_gap,
              'native_source_evidence':'pre-fit frozen SHA equals fitter binding and current source SHA',
              'binding_sha256':binding_sha,'saved_model_state_sha256':state.hexdigest(),
              'model_matches_terminal_checkpoint':not any('checkpoint tensor' in e for e in errors),
              'coordinates':coordinate_checks,'changed_execution_dependencies':changed,
              'checked_files':checked,'test_queries_opened':False,'failures':errors,
              'scope':'Independent saved artifact, recipe, dose, checkpoint and role binding audit; no query inference.'}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('fit','spec','role-audit','job','graph','output','freeze'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--path-recovery',type=Path)
    a=p.parse_args()
    result=audit(a.fit,a.spec,a.role_audit,a.job,a.graph,a.output,a.path_recovery,a.freeze)
    print(json.dumps({'status':result['status'],'failures':result['failures']}))
    raise SystemExit(0 if result['status']=='passed' else 1)


if __name__=='__main__':
    main()
