"""Publish reviewed fixed-model inference, including non-test coordinate digests."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from .publish_first_test_gate import binding, read, sha, write
from .test_gate import require_test_gate


FREEZE_SHA='794ea32814debe4713223d4cbd1243ae501900826d30d8354aa374db124dab09'


def verify_job_code(job_path, code, repo):
    job=read(job_path)
    assert job['status']=='complete' and job['returncode']==0
    before,after=[read(job[k]['path'])['files'] for k in ('source_snapshot_before','source_snapshot_after')]
    for item in code:
        p=Path(item['path'])
        if not p.is_relative_to(repo):
            assert sha(p)==item['sha256']
            continue
        name=str(p.relative_to(repo))
        assert before.get(name)==after.get(name)==item['sha256'],name
    return {'job':binding(job_path),'bound_dependencies_unchanged':True,
            'other_source_changes':job['source_files_changed_during_job']}



def validate_public_training_coordinates(spec, fit):
    """Check the insertion-only content binding before creating a test grant."""
    import numpy as np
    from .run import _array_digest
    path = Path(spec['train_coordinates_path'])
    assert sha(path) == spec['train_coordinates_sha256']
    train = np.load(path, mmap_mode='r', allow_pickle=False)
    assert train.dtype == np.float32
    assert train.shape == (int(fit['training_size']), int(spec['dimension']))
    assert np.isfinite(train).all()
    assert _array_digest(train) == spec.get('train_coordinate_content_sha256'), 'frozen training-coordinate content digest mismatch'


def publish(root,request_path,output):
    if output.exists():
        raise FileExistsError(output)
    request=read(request_path);repo=Path(__file__).resolve().parents[2]
    for key in ('inference_spec','role_manifest','role_audit','fit_review'):
        assert binding(request[key]['path'])==request[key]
    spec=read(request['inference_spec']['path'])
    manifest_path=Path(request['role_manifest']['path']);manifest=read(manifest_path)
    role_audit,fit_review=[read(request[k]['path']) for k in ('role_audit','fit_review')]
    assert role_audit['status']==fit_review['status']=='passed'
    assert not role_audit['failures'] and not fit_review['failures']
    assert role_audit['manifest_sha256']==request['role_manifest']['sha256']
    assert fit_review['role_audit']==request['role_audit']
    assert fit_review['fit_receipt']==binding(spec['fit_receipt_path'])
    assert spec['role_manifest_path']==str(manifest_path)
    assert spec['role_manifest_id']==manifest['manifest_id']
    assert spec['role_manifest_sha256']==request['role_manifest']['sha256']
    dataset,method,n=request['dataset'],request['method'],int(request['training_size'])
    assert dataset==spec['dataset']==manifest['dataset_id']
    assert method==spec['method']
    assert spec['test_gate_context']=={'method':method,'training_size':n}
    freeze_path=root/'registrations/evaluation-freeze-v1.json'
    assert sha(freeze_path)==FREEZE_SHA
    freeze=read(freeze_path)
    assert {'dataset':dataset,'method':method,'training_size':n} in freeze['cells']
    assert not Path(spec['output_dir']).exists()
    common_code=[repo/'experiments/benchmark_20261019'/(name+'.py') for name in
                 ('gated_test_inference','test_gate','source_store','schema')]
    evidence=[]
    if method in {'N2', 'N3'} and dataset == 'openalex-denseon':
        import torch
        from .gated_test_inference import _validate_native_fit_links
        from .native_fit import audit_spec_contract
        from experiments.openalex import native
        torch.set_num_threads(2)
        assert fit_review['schema'] == 'benchmark-native-fit-manager-review-v1'
        assert fit_review['freeze'] == binding(freeze_path)
        assert fit_review['fit_spec'] == binding(spec['fit_spec_path'])
        fit, cfg, graph = [read(spec[k+'_path']) for k in ('fit_receipt', 'fit_spec', 'graph_receipt')]
        assert fit['rows'] == n and fit['dimension'] == int(method[1:])
        assert fit['target_updates'] == fit['successful_updates'] == fit_review['expected_updates'] == round(15000*n/2000000)
        assert not spec.get('completion_attestation_path') and not spec.get('recovery_receipt_path')
        assert spec['inference_batch_size'] == cfg['inference_batch_size'] == 8192
        assert spec.get('torch_threads', 4) == 4
        artifacts = {name: binding(spec[name+'_path']) for name in
                     ('fit_receipt', 'fit_spec', 'model', 'graph_receipt')}
        for name, item in artifacts.items():
            assert item['sha256'] == spec[name+'_sha256']
        assert spec.get('artifact_map', artifacts) == artifacts
        assert fit['model_path'] == spec['model_path'] and fit['model_sha256'] == spec['model_sha256']
        payload = torch.load(spec['model_path'], map_location='cpu', weights_only=False)
        _validate_native_fit_links(spec=spec, fit_receipt=fit, fit_spec=cfg,
            fit_spec_path=Path(spec['fit_spec_path']), fit_binding=payload['binding'],
            model_payload=payload, graph_receipt=graph,
            graph_receipt_path=Path(spec['graph_receipt_path']), role_contract=audit_spec_contract(cfg))
        model = native.make_model(fit['dimension'], seed=payload['binding']['model_seed'], device='cpu')
        model.load_state_dict(payload['model'])
        assert native.state_hash(model) == fit['model_state_sha256'] == fit_review['saved_model_state_sha256']
        del model, payload
        code_paths = common_code + [repo/'experiments/benchmark_20261019/native_fit.py',
            repo/'experiments/openalex/native.py', repo/'basemap/pumap/parametric_umap/models/mlp.py',
            repo/'basemap/run_controller.py']
        code = [binding(p) for p in sorted(set(code_paths))]
        assert binding(fit_review['job_receipt']['path']) == fit_review['job_receipt']
        evidence.append(verify_job_code(Path(fit_review['job_receipt']['path']), code, repo))
        module = 'gated_test_inference'; python = str(repo/'.venv/bin/python'); gpu = True
        expected = Path(spec['output_dir'])/'complete.json'
    elif method in {'N2','N3'} and dataset!='openalex-denseon':
        from .gated_parametric_test_inference_v2 import preflight
        links=preflight(spec);cfg=links['fit_spec'];fit=links['fit']
        assert links['context']['training_size']==n
        assert fit_review['expected_updates']==fit['target_updates']==fit['realized_positive_lr_updates']
        assert fit_review['saved_model_state_sha256']==fit['trained_state_sha256']
        assert fit_review['frozen_evaluation']==binding(freeze_path)
        fit_job_path=Path(fit_review['job_receipt']['path'])
        assert binding(fit_job_path)==fit_review['job_receipt']
        fit_job=read(fit_job_path.parent/'spec.json')
        assert str(Path(spec['fit_spec_path']).resolve()) in fit_job['argv']
        assert int(spec.get('torch_threads',cfg.get('torch_threads',4)))==4
        assert float(spec.get('memory_fraction',cfg.get('memory_fraction',.8)))==float(cfg.get('memory_fraction',.8))
        artifacts={name:binding(spec[name+'_path']) for name in
                   ('fit_receipt','fit_spec','fit_binding','model','graph_receipt')}
        artifacts.update(train_coordinates=binding(links['train_coordinates_path']),
                         fuzzy_edges=binding(links['edges_path']),fuzzy_receipt=binding(links['edges_receipt_path']))
        names=('gated_parametric_test_inference_v2','gated_parametric_test_inference','parametric_fit','native_fit')
        code_paths=common_code+[repo/'experiments/benchmark_20261019'/(x+'.py') for x in names]
        code_paths+=list((repo/'basemap/pumap/parametric_umap').rglob('*.py'))
        code_paths += [repo/'basemap/run_controller.py',repo/'experiments/openalex/native.py',
                       repo/'experiments/sandbox/knobs_2m.py',repo/'experiments/sandbox/image_map_pipeline.py']
        code=[binding(p) for p in sorted(set(code_paths))]
        for key in ('dev_replay','dev_replay_job'):
            assert binding(request[key]['path'])==request[key]
        replay=read(request['dev_replay']['path'])
        assert replay['status']=='passed' and replay['byte_exact_match'] is True
        assert replay['dataset']==dataset and replay['fit_dataset']==spec['fit_dataset']
        assert replay['method']==method and replay['training_rows']==n
        assert replay['role']=='dev_queries' and replay['rows']==4096
        assert replay['model_sha256']==spec['model_sha256'] and replay['model_path']==spec['model_path']
        assert replay['model_state_sha256']==fit['trained_state_sha256']
        assert replay['source_identity']==links['fit_binding']['source_store_identity']['source_vector_store_identity']
        saved=fit['inference_roles']['dev_queries']['coordinates']
        assert replay['coordinates_path']==saved['path'] and replay['coordinates_sha256']==saved['sha256']
        assert sha(saved['path'])==saved['sha256']
        assert replay['fit_runtime']['deterministic_algorithms'] is True
        assert replay['fit_runtime']['cuda_matmul_allow_tf32'] is False
        assert replay['fit_runtime']['cudnn_allow_tf32'] is False
        assert replay['fit_runtime']['inference_batch_size']==cfg['inference_batch_size']
        evidence.append(verify_job_code(Path(request['dev_replay_job']['path']),code,repo))
        module='gated_parametric_test_inference_v2';python=str(repo/'.venv/bin/python');gpu=True
        expected=Path(spec['output_dir'])/'complete.json'
    elif method in {'U2-d','U2-n60','U3-d'}:
        from .gated_umap_test_insertion_v2 import preflight
        links=preflight(spec);fit=links['fit'];cfg=links['fit_spec'];search=links['search']
        validate_public_training_coordinates(spec, fit)
        assert links['context']['training_size']==n
        assert fit_review['training_size']==n and fit_review['method']==method
        assert fit_review['fit_spec']==binding(spec['fit_spec_path'])
        assert fit_review['frozen_recipe']==binding(freeze_path)
        assert spec.get('projection_threads',4)==4
        artifacts={name:binding(spec[name+'_path']) for name in
                   ('fit_receipt','fit_spec','train_coordinates','graph_receipt','nearest_indices','cosine_similarities')}
        artifacts.update(source_search_receipt=binding(spec['search_receipt_path']),
                         projection_qualification=binding(spec['projection_qualification_receipt_path']))
        qualification=links['qualification']
        assert qualification['saved_train_coordinates']['unchanged_after_insertion'] is True
        assert qualification['umap_source_identity']==fit['umap_source_identity']
        for meta in qualification['projection_roles'].values():
            assert sha(meta['path'])==meta['sha256']
            proj=meta['projection']
            assert proj['fixed_reference_unchanged'] is True and proj['query_batch_size']==128
            assert proj['frozen_insert_source_sha256']==sha(repo/'experiments/hierarchy/umap_frozen_transform.py')
            assert proj['parallel_query_source_sha256']==sha(repo/'experiments/hierarchy/umap_query_parallel.py')
            assert sha(proj['vendor_source_manifest_path'])==proj['vendor_source_manifest_sha256']
        train_role=cfg['roles']['train']['manifest_role']
        for cfg_key,section,hashes in [('ids','role_id_arrays','role_id_sha256'),('store_rows','role_arrays','role_array_sha256')]:
            p=(manifest_path.parent/manifest[section][train_role]).resolve()
            assert Path(cfg['roles']['train'][cfg_key]).resolve()==p
            assert sha(p)==manifest[hashes][train_role]
        search_gate_meta=search['test_gate'];search_gate=read(search_gate_meta['path'])
        assert sha(search_gate_meta['path'])==search_gate_meta['sha256']
        assert search_gate_meta['purpose']=='source_search'
        assert search_gate_meta['test_query_ids_sha256']==manifest['role_id_sha256']['test_queries']
        assert search_gate_meta['test_query_selector_sha256']==manifest['role_array_sha256']['test_queries']
        sg=next(g for g in search_gate['grants'] if g['id']==search_gate_meta['grant_id'])
        search_job=root/'jobs'/search['gpu_lease_controller_id'].removeprefix('benchmark-')/'receipt.json'
        evidence.append(verify_job_code(search_job,sg['code'],repo))
        qa=search['query_results']['test_queries']['exact_sample_audit']
        assert qa['queries']==128 and qa['gate']['passed'] is True
        assert qa['mean_recall_at_15']>=.95 and qa['p10_recall_at_15']>=.9
        sc=search['search_config']
        assert sc['candidate_count']==128 and sc['itopk_size']==256 and sc['search_width']==8
        assert sc['query_batch_rows']==128 and sc['index_params']['nn_descent_niter']==20
        names=('gated_umap_test_insertion_v2','gated_umap_test_insertion','run','methods')
        code_paths=common_code+[repo/'experiments/benchmark_20261019'/(x+'.py') for x in names]
        code_paths += [repo/'experiments/hierarchy/umap_frozen_transform.py',repo/'experiments/hierarchy/umap_query_parallel.py']
        code=[binding(p) for p in sorted(set(code_paths))]
        module='gated_umap_test_insertion_v2';python='/data/latent-basemap/umap06dev-env/bin/python';gpu=False
        expected=Path(spec['output_dir'])/'receipt.json'
    else:
        raise ValueError('unsupported inference adapter')
    def role_file(section):
        return (manifest_path.parent/manifest[section]['test_queries']).resolve()
    grant={'id':request['operation_id'],'purpose':'inference','dataset':dataset,
           'context':spec['test_gate_context'],'role_manifest':request['role_manifest'],
           'role_audit':request['role_audit'],'query_selector':binding(role_file('role_arrays')),
           'query_ids':binding(role_file('role_id_arrays')),'artifacts':artifacts,'code':code}
    review={'status':'passed','failures':[],'fit_review':request['fit_review'],
            'request':binding(request_path),'preflight':'actual consumer passed',
            'execution_qualification':evidence,'test_values_opened':False,'reviewer':binding(__file__)}
    output.mkdir(parents=True);write(output/'input-review.json',review)
    gate={'schema':'benchmark-sealed-test-gate-v1','status':'authorized','issued_by':'/root',
          'issued_utc':datetime.now(timezone.utc).isoformat(),'stage':'frozen_evaluation',
          'policy':{'prior_sealed_roles_remain_excluded':True,'no_recipe_selection_from_test':True,
                    'report_all_registered_completed':True},'freeze':binding(freeze_path),'grants':[grant],
          'manager_input_review':binding(output/'input-review.json'),'publisher':binding(__file__)}
    gate_path=output/'gate.json';write(gate_path,gate)
    spec.update(test_gate_path=str(gate_path),test_gate_sha256=sha(gate_path),test_gate_grant=grant['id'])
    spec_path=output/'inference.spec.json';write(spec_path,spec)
    require_test_gate(spec,purpose='inference',dataset=dataset,role_manifest_path=manifest_path,
                      context=grant['context'],artifacts={k:v['path'] for k,v in artifacts.items()})
    job={'id':grant['id'],'argv':[python,'-m','experiments.benchmark_20261019.'+module,str(spec_path)],
         'threads':4,'memory_gib':4,'disk_gib':.1,'seconds':180,'gpu':gpu,'is_fit':False,
         'env':{'CUBLAS_WORKSPACE_CONFIG':':4096:8'} if gpu else {},'expected_outputs':[str(expected)]}
    job_path=output/'inference.job.json';write(job_path,job)
    result={'status':'published','gate':binding(gate_path),'job':binding(job_path),
            'input_review':binding(output/'input-review.json')}
    write(output/'publication.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','request','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();print(json.dumps(publish(a.root,a.request,a.output)))
