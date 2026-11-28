"""Manager audit of immutable UMAP fit artifacts, without fitting or projecting.

Independently reconstructs the graph adapter bytes, checks the frozen recipe,
role identity, source precision, saved fuzzy graph, and scheduler source copies.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse

from .review_native_fit import sha, canonical


def audit(fit_path, role_audit_path, job_path, freeze_path, output):
    if output.exists():
        raise FileExistsError(output)
    fit, role_audit, job, freeze = [json.loads(p.read_text()) for p in
                                   (fit_path, role_audit_path, job_path, freeze_path)]
    spec_path = Path(fit['config_path'])
    spec = json.loads(spec_path.read_text())
    manifest_path = Path(spec['role_manifest_path'])
    manifest = json.loads(manifest_path.read_text())
    errors, checked = [], {}
    def check(condition, message):
        if not condition:
            errors.append(message)
    def file(path, expected):
        path = str(Path(path).resolve())
        digest = checked.get(path)
        if digest is None:
            digest = checked[path] = sha(path)
        check(digest == expected, f'file digest mismatch: {path}')
        return digest
    n, method = fit['training_size'], fit['method']
    dimension = 3 if method == 'U3-d' else 2
    check(method in {'U2-d', 'U2-n60', 'U3-d'}, 'unknown UMAP method')
    check(fit['status'] == job['status'] == 'complete' and job['returncode'] == 0,
          'fit process did not complete successfully')
    check(role_audit['status'] == 'passed' and not role_audit['failures'], 'role audit failed')
    file(manifest_path, role_audit['manifest_sha256'])
    check(role_audit['manifest_sha256'] == fit['role_manifest_sha256'] == spec['role_manifest_sha256'],
          'role manifest file identities disagree')
    check(manifest['manifest_id'] == fit['role_manifest_id'] == spec['role_manifest_id']
          == fit['source_manifest_id'], 'role manifest content identities disagree')
    check(canonical(spec) == fit['config_sha256'], 'fit config digest mismatch')
    check(spec['method'] == method and spec.get('dimension', dimension) == dimension,
          'fit method/dimension mismatch')
    p = fit['parameters']
    expected = {'method':method, 'implementation':'umap-learn', 'version_required':'0.6.0',
                'dimension':dimension, 'n_neighbors':16, 'source_nonself_neighbors':15,
                'metric':'cosine', 'min_dist':.1, 'spread':1.,
                'negative_sample_rate':60 if method == 'U2-n60' else 5,
                'random_state':42, 'transform_seed':42, 'n_epochs':None,
                'init':'spectral', 'graph_contract':'prepend_self_index_and_zero_distance'}
    check(p == expected, 'UMAP recipe differs from frozen parameters')
    check(spec.get('n_epochs') is None and spec.get('seed',42) == 42,
          'fit specification changes frozen epoch/seed policy')
    check({'dataset':manifest['dataset_id'],'method':method,'training_size':n} in freeze['cells'],
          'fit is outside the frozen matrix')
    check(datetime.fromisoformat(freeze['frozen_utc']) < datetime.fromisoformat(job['started_utc']),
          'fit began before recipe freeze')
    role_checks = {}
    for name, role in spec['roles'].items():
        source_name = role['manifest_role']
        check(source_name != 'test_queries', 'fit specification includes sealed test rows')
        for field, arrays_key, hashes_key in [('ids','role_id_arrays','role_id_sha256'),
                                             ('store_rows','role_arrays','role_array_sha256')]:
            expected_path = (manifest_path.parent / manifest[arrays_key][source_name]).resolve()
            check(Path(role[field]).resolve() == expected_path, f'wrong role path: {name}/{field}')
            file(expected_path, manifest[hashes_key][source_name])
        check(role['rows'] == manifest['role_sizes'][source_name], f'wrong row count: {name}')
        role_checks[name] = {'manifest_role':source_name,'rows':role['rows']}
    check(spec['roles']['train']['rows'] == n, 'wrong training size')
    graph_path = Path(fit['graph_receipt_path'])
    file(graph_path, fit['graph_receipt_sha256'])
    graph = json.loads(graph_path.read_text())
    check(graph['status'] == 'complete' and graph['exact_sample_audit']['gate']['passed'],
          'source graph failed qualification')
    check(graph['rows'] == n and graph['source_manifest_id'] == manifest['manifest_id'],
          'source graph training identity mismatch')
    for name, meta in fit['input_artifacts'].items():
        file(meta['path'], meta['sha256'])
        check(Path(meta['path']).resolve() == Path(spec['inputs'][name]).resolve(),
              f'fit input path mismatch: {name}')
    for label, name in [('knn_indices.npy','knn_indices'),('knn_cosine_distances.npy','knn_distances')]:
        meta = graph['artifacts'][label]
        check(meta['sha256'] == fit['input_artifacts'][name]['sha256'], f'graph array mismatch: {name}')
    vectors = np.load(spec['inputs']['train_vectors'], mmap_mode='r', allow_pickle=False)
    check(vectors.shape == (n, manifest['source']['shape'][1]), 'gathered vector shape mismatch')
    check(vectors.dtype == np.dtype(manifest['source']['dtype']), 'stored source precision changed')
    check(graph['source_vectors']['sha256'] == fit['input_artifacts']['train_vectors']['sha256'],
          'graph and fit used different vectors')
    indices = np.load(spec['inputs']['knn_indices'], mmap_mode='r', allow_pickle=False)
    distances = np.load(spec['inputs']['knn_distances'], mmap_mode='r', allow_pickle=False)
    check(indices.shape == distances.shape == (n,15), 'graph shape mismatch')
    hi, hd = hashlib.sha256(), hashlib.sha256()
    for lo in range(0,n,8192):
        end = min(lo+8192,n)
        ind, dist = np.asarray(indices[lo:end]), np.asarray(distances[lo:end])
        check(ind.dtype.kind in 'iu' and np.all((ind >= 0) & (ind < n)), 'invalid graph indices')
        check(not np.any(ind == np.arange(lo,end)[:,None]), 'source graph contains self')
        check(not np.any(np.diff(np.sort(ind,axis=1),axis=1) == 0), 'duplicate source neighbors')
        check(np.isfinite(dist).all() and (dist >= 0).all(), 'invalid graph distances')
        check((np.diff(dist,axis=1) >= -2e-6).all(), 'source neighbors not distance sorted')
        adapted_i = np.empty((end-lo,16),dtype=np.int32)
        adapted_d = np.zeros((end-lo,16),dtype=np.float32)
        adapted_i[:,0] = np.arange(lo,end); adapted_i[:,1:] = ind
        adapted_d[:,1:] = dist
        hi.update(adapted_i.tobytes()); hd.update(adapted_d.tobytes())
    check(hi.hexdigest() == fit['graph_adapter']['indices_sha256'], 'adapted indices differ')
    check(hd.hexdigest() == fit['graph_adapter']['distances_sha256'], 'adapted distances differ')
    train = fit['coordinates']['train']; file(train['path'], train['sha256'])
    coords = np.load(train['path'], mmap_mode='r', allow_pickle=False)
    check(coords.shape == (n,dimension) and coords.dtype == np.float32 and np.isfinite(coords).all(),
          'invalid saved training coordinates')
    state = fit['fit_state']; file(state['path'], state['sha256'])
    fuzzy = sparse.load_npz(state['path']).tocsr()
    check(fuzzy.shape == (n,n) and fuzzy.nnz == state['nnz'], 'saved fuzzy graph shape mismatch')
    check(np.isfinite(fuzzy.data).all() and (fuzzy.data > 0).all() and (fuzzy.data <= 1).all(),
          'invalid saved fuzzy graph weights')
    check(not np.any(fuzzy.diagonal()), 'saved fuzzy graph contains self edges')
    before = json.loads(Path(job['source_snapshot_before']['path']).read_text())['files']
    after = json.loads(Path(job['source_snapshot_after']['path']).read_text())['files']
    dependencies = ['experiments/benchmark_20261019/'+x+'.py' for x in
                    ('run','methods','native_fit','schema','source_store')]
    check(all(before.get(k) and before[k] == after.get(k) for k in dependencies),
          'fit dependency changed during job')
    methods = str(Path(__file__).with_name('methods.py').resolve())
    frozen_methods = [x['sha256'] for x in freeze['recipe_sources'] if x['path'] == methods]
    check(frozen_methods == [fit['graph_adapter_code_sha256']]
          and before[dependencies[1]] == fit['graph_adapter_code_sha256'], 'recipe code is not frozen code')
    source = fit['umap_source_identity']; package = Path(source['package']).parent
    tree = hashlib.sha256()
    for path in sorted(package.rglob('*.py')):
        tree.update(str(path.relative_to(package)).encode()); tree.update(path.read_bytes())
    check(source['version'] == '0.6.0' and tree.hexdigest() == source['all_python_sources_sha256'],
          'UMAP package source changed')
    file(package/'umap_.py',source['umap_module_sha256'])
    file(package/'layouts.py',source['layout_module_sha256'])
    implementation = (package/'umap_.py').read_text()
    check('if graph.shape[0] <= 10000:\n        default_epochs = 500\n    else:\n        default_epochs = 200' in implementation,
          'unrecognized effective epoch policy')
    result = {'schema':'benchmark-manager-umap-fit-review-v1','status':'failed' if errors else 'passed',
              'failures':errors,'dataset':manifest['dataset_id'],'method':method,'training_size':n,
              'dimension':dimension,'effective_epochs':200,'negative_sample_rate':p['negative_sample_rate'],
              'fit_receipt':{'path':str(fit_path),'sha256':sha(fit_path)},
              'fit_spec':{'path':str(spec_path),'sha256':sha(spec_path)},
              'role_audit':{'path':str(role_audit_path),'sha256':sha(role_audit_path)},
              'scheduler_receipt':{'path':str(job_path),'sha256':sha(job_path)},
              'frozen_recipe':{'path':str(freeze_path),'sha256':sha(freeze_path)},
              'roles':role_checks,'source_precision':str(vectors.dtype),
              'independent_graph_adapter_digest_match':hi.hexdigest()==fit['graph_adapter']['indices_sha256'] and hd.hexdigest()==fit['graph_adapter']['distances_sha256'],
              'saved_train_coordinate_sha256':train['sha256'],'fuzzy_directed_edges':fuzzy.nnz,
              'frozen_recipe_and_unchanged_runner_reviewed':True,'checked_files':checked,
              'sealed_test_values_read':False,'reviewer_code_sha256':sha(__file__)}
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x') as f:json.dump(result,f,indent=2,sort_keys=True);f.write('\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('fit','role-audit','job','freeze','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    args = parser.parse_args()
    result = audit(args.fit,args.role_audit,args.job,args.freeze,args.output)
    print(json.dumps({k:result[k] for k in ('status','failures','method','training_size')}))
    raise SystemExit(0 if result['status']=='passed' else 1)
