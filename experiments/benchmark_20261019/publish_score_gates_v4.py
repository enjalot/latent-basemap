"""Manager review of completed test artifacts and publication of score jobs.

Checks actual CLI inputs, saved-model coordinates, truth CSR contents, query
order, independent truth witnesses, and execution snapshots before publishing.
It does not read source vectors or calculate map-quality outcomes.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from .publish_first_test_gate import binding, read, sha, write
from .test_gate import require_test_gate
from .truth import array_sha256
from .metrics import _registered_reference_roles, _validate_test_inference_receipt


def publish(root, request_path, output):
    if output.exists():
        raise FileExistsError(output)
    request = read(request_path)
    repo = Path(__file__).resolve().parents[2]
    freeze_path = root/'registrations/evaluation-freeze-v1.json'
    assert sha(freeze_path) == '794ea32814debe4713223d4cbd1243ae501900826d30d8354aa374db124dab09'
    freeze = read(freeze_path)
    checked = {}

    def verify(item):
        path = Path(item['path']).resolve()
        if str(path) not in checked:
            checked[str(path)] = sha(path)
        assert checked[str(path)] == item['sha256'], str(path)
        return path

    for key in ('role_manifest','role_audit','fit_receipt','fit_review',
                'inference_receipt','truth_receipt','test_query_selector','test_query_ids'):
        verify(request[key])
    manifest_path = Path(request['role_manifest']['path'])
    manifest = read(manifest_path)
    audit, review, fit, inference, truth_receipt = [read(request[k]['path']) for k in
        ('role_audit','fit_review','fit_receipt','inference_receipt','truth_receipt')]
    assert audit['status'] == review['status'] == 'passed'
    assert not audit['failures'] and not review['failures']
    assert audit['manifest_sha256'] == request['role_manifest']['sha256']
    verify(review['fit_receipt'])
    # Native emits byte-identical complete.json and fit_receipt.json aliases.
    assert review['fit_receipt']['sha256'] == request['fit_receipt']['sha256']
    dataset, method, n = request['dataset'], request['method'], request['training_rows']
    assert dataset == manifest['dataset_id']
    assert {'dataset':dataset,'method':method,'training_size':n} in freeze['cells']
    assert method in {'N2','N3','U2-d','U2-n60','U3-d'}
    assert inference['status'] == fit['status'] == 'complete'
    projection = None
    if method.startswith('N'):
        for key in ('model_path','model_sha256'):
            assert inference[key] == fit[key], key
        verify({'path':inference['model_path'],'sha256':inference['model_sha256']})
        if 'successful_updates' in fit:
            assert inference['model_state_sha256'] == fit['model_state_sha256']
            assert inference['successful_updates'] == fit['successful_updates'] == fit['target_updates']
        else:
            assert inference['model_state_sha256'] == fit['trained_state_sha256']
            assert inference['realized_positive_lr_updates'] == fit['realized_positive_lr_updates'] == fit['target_updates']
            assert inference['target_updates'] == fit['target_updates']
            assert inference['full_dose_verified_before_test_role_load'] is True
            assert inference['train_coordinates']['unchanged_after_inference'] is True
    else:
        verify(request['projection_receipt']); projection=read(request['projection_receipt']['path'])
        assert inference['fit_receipt_sha256'] == request['fit_receipt']['sha256']
        assert inference['train_coordinates']['unchanged_after_insertion'] is True
        assert inference['train_coordinates']['sha256'] == fit['coordinates']['train']['sha256']
        assert inference['batch_permutation_qualification']['passed'] is True
        assert inference['projection_qualification_receipt_sha256'] == request['projection_receipt']['sha256']
        assert projection['fit_receipt_sha256'] == request['fit_receipt']['sha256']
        assert projection['status']=='complete' and projection['projection_only'] is True
        assert projection['role_manifest_id']==manifest['manifest_id'] and projection['method']==method
        assert projection['saved_train_coordinates']['unchanged_after_insertion'] is True
        assert projection['insertion_batch_permutation_qualification']['passed'] is True
    assert inference['training_size'] == n
    assert inference['test_ids_sha256'] == request['test_query_ids']['sha256']
    assert inference['test_selector_sha256'] == request['test_query_selector']['sha256']
    coordinate = inference.get('coordinates') or inference['inference_roles']['test_queries']['coordinates']; verify(coordinate)
    qm = np.load(coordinate['path'], mmap_mode='r', allow_pickle=False)
    qi = np.load(request['test_query_ids']['path'], allow_pickle=False).astype(np.int64)
    dimension = 3 if method in {'N3','U3-d'} else 2
    assert qm.shape == (4096,dimension) and qm.dtype == np.float32 and np.isfinite(qm).all()
    assert len(qi) == len(np.unique(qi)) == 4096
    _validate_test_inference_receipt(inference,dataset=dataset,method=method,training_rows=n,
        query_coordinates=coordinate['path'],query_ids=request['test_query_ids']['path'])
    original_gate_path = Path(inference['test_gate']['path'])
    verify({'path':str(original_gate_path),'sha256':inference['test_gate']['sha256']})
    original_gate = read(original_gate_path)
    assert datetime.fromisoformat(freeze['frozen_utc']) < datetime.fromisoformat(original_gate['issued_utc'])
    def execution_review(job_path, gate_path, grant_ids):
        gate=read(gate_path)
        grants_by_id={g['id']:g for g in gate['grants']}
        job = read(job_path)
        assert job['status'] == 'complete' and job['returncode'] == 0
        assert datetime.fromisoformat(freeze['frozen_utc']) < datetime.fromisoformat(gate['issued_utc'])
        assert datetime.fromisoformat(gate['issued_utc']) < datetime.fromisoformat(job['started_utc'])
        before = read(job['source_snapshot_before']['path'])['files']
        after = read(job['source_snapshot_after']['path'])['files']
        for grant_id in grant_ids:
            for code in grants_by_id[grant_id]['code']:
                name = str(Path(code['path']).relative_to(repo))
                assert before.get(name) == after.get(name) == code['sha256'], name
        return {'receipt':binding(job_path),'unrelated_files_changed':job['source_files_changed_during_job']}

    if request.get('inference_job'):
        inference_job=verify(request['inference_job'])
        assert str(Path(request['inference_receipt']['path']).resolve()) in read(inference_job)['expected_outputs']
    else:
        inference_job=root/'jobs'/inference['gpu_lease_controller_id'].removeprefix('benchmark-')/'receipt.json'
    execution = [execution_review(inference_job,original_gate_path,[inference['test_gate']['grant_id']])]
    truth_panels = {p['reference_role']:p for p in truth_receipt['pairs']}
    assert len(truth_panels) == len(request['contexts']) == len(request['spec_drafts']) == 3
    assert len({entry['grant_id'] for entry in request['contexts']}) == 3
    assert len({entry['context']['reference_panel'] for entry in request['contexts']}) == 3
    def role_path(role, ids=False):
        path = Path(manifest['role_id_arrays' if ids else 'role_arrays'][role])
        return path if path.is_absolute() else manifest_path.parent/path
    grants, jobs, panels = [], [], []
    common = {'dataset':dataset,'role_manifest':request['role_manifest'],
              'role_audit':request['role_audit'],'query_selector':request['test_query_selector'],
              'query_ids':request['test_query_ids']}
    for entry, draft_name in zip(request['contexts'],request['spec_drafts']):
        draft_path = request_path.parent/(draft_name+'.json')
        draft = read(draft_path)
        argv = draft['argv'].copy()
        assert argv[:3] == [str(repo/'.venv/bin/python'),'-m','experiments.benchmark_20261019.metrics']
        flags = {}
        assert len(argv[3:]) % 2 == 0
        for flag,value in zip(argv[3::2],argv[4::2]):
            assert flag.startswith('--')
            flags.setdefault(flag,[]).append(value)
        assert all(len(v)==1 or k=='--reference-source-role' for k,v in flags.items())
        def arg(name): return flags['--'+name][0]
        config = json.loads(arg('config'))
        panel = config['reference_panel']; roles = _registered_reference_roles(panel)
        panel_n = 0 if panel=='ref_heldout_1000000' else n
        assert entry['context'] == {'method':method,'reference_panel':panel,'training_size':panel_n}
        assert config['method'] == method and config['training_rows'] == n and config['dataset_id'] == dataset
        assert config['role_manifest_id'] == manifest['manifest_id'] and config['query_role'] == 'test_queries'
        assert Path(arg('role-manifest')).resolve() == manifest_path.resolve()
        assert arg('query-source-role') == 'test_queries' and flags['--reference-source-role'] == roles
        assert arg('map-device') == 'tree' and not Path(arg('out')).exists()
        assert '--eligible-mask' not in flags and '--query-source-prefix-rows' not in flags
        assert '--query-source' not in flags and '--reference-source' not in flags
        assert flags.get('--k',['15']) == ['15']
        assert flags.get('--source-metric',['cosine']) == ['cosine']
        assert flags.get('--source-truth-device',['cpu']) == ['cpu']
        assert Path(arg('out')).resolve().is_relative_to(root/'scores-test-v2'/dataset)
        template = draft['scheduler_template']
        assert template['threads'] == 1 and template['gpu'] is False
        assert 0 < template['memory_gib'] <= 2 and 0 < template['disk_gib'] <= 1
        max_seconds = 2700 if (n == 4_000_000 and method == 'N2' and panel == 'train_union_proj_3x_4m') else 1800
        if (dataset == 'openalex-denseon' and n == 2_000_000 and method == 'U2-n60'
                and panel == 'train_union_proj_3x_2m'
                and sha(request_path) == '8faeecdd7ab038b62f0bb1e1290d2cd5ebec5a0078b5283f48e7da4c5e1e089d'):
            max_seconds = 3600
        assert 0 < template['seconds'] <= max_seconds
        assert Path(template['expected_output']).resolve() == Path(arg('out')).resolve()/'summary.json'
        assert flags.get('--budgets',['15,250,2000']) == ['15,250,2000']
        assert flags.get('--scaled-fractions',['0.0001,0.001,0.01']) == ['0.0001,0.001,0.01']
        actual = {name:arg(flag) for name,flag in [('coordinate_receipt','coordinate-receipt'),
            ('query_coordinates','query-map'),('reference_coordinates','reference-map'),
            ('query_ids','query-ids'),('reference_ids','reference-ids')]}
        truth_dir = Path(arg('truth-dir'))
        for key,name in [('manifest','truth.json'),('offsets','offsets.i64.npy'),('ids','ids.i64.npy'),
                         ('weights','weights.f64.npy'),('eligible_counts','eligible-counts.i64.npy'),
                         ('source_cutoff','source-cutoff.f32.npy')]:
            actual['truth_'+key] = str(truth_dir/name)
        for role in ['test_queries',*roles]:
            for ids,key in [(False,'selector'),(True,'ids')]:
                actual['source_'+key+'_'+role] = str(role_path(role,ids))
        actual['source_verification_receipt'] = (manifest['source']['vector_receipt_path']
            if manifest['source'].get('vector_receipt_path') else manifest['source_store_identity']['verification_receipt_path'])
        assert set(actual) == set(entry['artifacts'])
        for key,path in actual.items():
            assert Path(path).resolve() == verify(entry['artifacts'][key])
        assert entry['artifacts']['query_coordinates']['sha256'] == coordinate['sha256']
        assert entry['artifacts']['coordinate_receipt'] == request['inference_receipt']
        assert entry['artifacts']['query_ids'] == request['test_query_ids']
        rm = np.load(arg('reference-map'),mmap_mode='r',allow_pickle=False)
        ri = np.load(arg('reference-ids'),allow_pickle=False).astype(np.int64)
        expected_ids = np.concatenate([np.load(role_path(role,True),allow_pickle=False).astype(np.int64) for role in roles])
        assert np.array_equal(ri,expected_ids) and len(np.unique(ri)) == len(ri)
        assert rm.shape == (len(ri),dimension) and rm.dtype == np.float32 and np.isfinite(rm).all()
        offset = 0
        for role in roles:
            fit_role = 'train' if role.startswith('train_') else 'projection' if role.startswith('proj_') else role
            if method.startswith('N'):
                saved = fit['inference_roles'][fit_role]['coordinates']
            else:
                saved = fit['coordinates']['train'] if fit_role=='train' else projection['projection_roles'][fit_role]
            verify(saved)
            arr = np.load(saved['path'],mmap_mode='r',allow_pickle=False)
            assert np.array_equal(rm[offset:offset+len(arr)],arr)
            offset += len(arr)
        assert offset == len(rm)
        truth = read(truth_dir/'truth.json')
        pair = truth_panels[truth['reference_role']]
        assert pair['truth_metadata_sha256'] == sha(truth_dir/'truth.json')
        assert truth['manifest_file_sha256'] == request['role_manifest']['sha256']
        assert truth['query_ids_sha256'] == array_sha256(qi)
        assert truth['reference_ids_set_sha256'] == array_sha256(np.sort(ri))
        assert truth['query_role'] == 'test_queries' and truth['reference_component_roles'] == roles
        assert truth['reference_count'] == len(ri) and truth['training_size'] == panel_n
        assert truth['metric'] == 'cosine' and truth['k'] == 15 and truth['test_query_vectors_opened'] is True
        expected_truth_context = {k:v for k,v in entry['context'].items() if k!='method'}
        assert truth['test_gate']['context'] == expected_truth_context
        assert truth['test_gate']['test_query_ids_sha256'] == inference['test_ids_sha256']
        assert truth['test_gate']['test_query_selector_sha256'] == inference['test_selector_sha256']
        arrays = {}
        for name,digest in truth['files_sha256'].items():
            verify({'path':str(truth_dir/name),'sha256':digest})
            arrays[name] = np.load(truth_dir/name,allow_pickle=False)
        offsets,ids,weights = [arrays[k] for k in ('offsets.i64.npy','ids.i64.npy','weights.f64.npy')]
        assert offsets.shape==(4097,) and offsets[0]==0 and offsets[-1]==len(ids)==len(weights)
        assert (np.diff(offsets)>=15).all() and np.isfinite(weights).all() and (weights>0).all() and (weights<=1).all()
        assert np.allclose(np.add.reduceat(weights,offsets[:-1]),15,rtol=0,atol=1e-10)
        assert np.isin(ids,ri).all()
        assert all(not np.any(ids[offsets[i]:offsets[i+1]]==qi[i]) for i in range(len(qi)))
        assert np.all(arrays['eligible-counts.i64.npy']==len(ri))
        assert np.isfinite(arrays['source-cutoff.f32.npy']).all()
        witness = truth['cuda_receipt']['global_scalar_witnesses']
        assert witness == pair['global_scalar_witnesses'] and witness['passed'] is True
        assert witness['exact_id_witnesses']==4 and witness['max_fractional_weight_l1']==0
        assert truth['cuda_receipt']['tf32'] is False
        assert truth['cuda_receipt']['scalar_audit']['cpu_fp64_subset_topk_id_exact'] is True
        code = {item['path']:item for item in entry['code']}
        for item in code.values(): verify(item)
        for name in ('metrics','map_rank_tree','source_views','source_store','test_gate',
                     'truth','truth_roles','schema','map_rank_gpu','truth_gpu'):
            item = binding(repo/'experiments/benchmark_20261019'/(name+'.py')); code[item['path']] = item
        grant = {**common,'id':entry['grant_id'],'purpose':'score','context':entry['context'],
                 'artifacts':entry['artifacts'],'code':list(code.values())}
        grants.append(grant)
        jobs.append((draft_path,draft,argv,actual,grant))
        panels.append({'panel':panel,'references':len(ri),'queries':len(qi),
            'truth':binding(truth_dir/'truth.json'),'full_scalar_witnesses':4,
            'all_query_truth_mass':15,'reference_coordinate_union_exact':True,
            'actual_cli_artifact_bindings_verified':True})
    truth_controller = next(iter(truth_panels.values()))['cuda_receipt']['lease_controller_id']
    truth_gates={p['test_gate']['path'] for p in truth_panels.values()}
    assert len(truth_gates)==1
    truth_gate_path=Path(next(iter(truth_gates)))
    for p in truth_panels.values():
        verify({'path':p['test_gate']['path'],'sha256':p['test_gate']['sha256']})
    execution.append(execution_review(root/'jobs'/truth_controller.removeprefix('benchmark-')/'receipt.json',
        truth_gate_path,[p['test_gate']['grant_id'] for p in truth_panels.values()]))
    output.mkdir(parents=True)
    audit_result = {'status':'passed','failures':[],'schema':'benchmark-manager-test-output-review-v1',
        'inference_receipt':request['inference_receipt'],'fit_review':request['fit_review'],
        'truth_receipt':request['truth_receipt'],'dataset':dataset,'method':method,'training_size':n,
        'finite_test_coordinates':[4096,dimension],'panels':panels,'execution':execution,
        'source_vectors_read':False,'quality_outcomes_used_for_selection':False,
        'checked_files':checked,'reviewer':binding(__file__)}
    write(output/'input-review.json',audit_result)
    gate = {'schema':'benchmark-sealed-test-gate-v1','status':'authorized','issued_by':'/root',
        'issued_utc':datetime.now(timezone.utc).isoformat(),'stage':'frozen_evaluation',
        'policy':{'prior_sealed_roles_remain_excluded':True,'no_recipe_selection_from_test':True,
                  'report_all_registered_completed':True},'freeze':binding(freeze_path),
        'request':binding(request_path),'manager_input_review':binding(output/'input-review.json'),
        'grants':grants,'publisher':binding(__file__)}
    gate_path = output/'gate.json'; write(gate_path,gate)
    gate_sha = sha(gate_path); published = []
    for draft_path,draft,argv,actual,grant in jobs:
        fields = {'test_gate_path':str(gate_path),'test_gate_sha256':gate_sha,'test_gate_grant':grant['id']}
        for key,value in fields.items(): argv[argv.index('--'+key.replace('_','-'))+1]=value
        require_test_gate(fields,purpose='score',dataset=dataset,role_manifest_path=manifest_path,
                          context=grant['context'],artifacts=actual)
        template = draft['scheduler_template']
        job = {k:template[k] for k in ('threads','memory_gib','disk_gib','seconds','gpu')}
        job.update({'id':grant['id']+'-v1','argv':argv,'is_fit':False,'env':{},
                    'expected_outputs':[template['expected_output']],'draft_spec':binding(draft_path)})
        job_path = output/(grant['id']+'.job.json'); write(job_path,job); published.append(binding(job_path))
    result = {'status':'published','gate':binding(gate_path),'input_review':binding(output/'input-review.json'),
              'jobs':published,'test_scores_computed':False}
    write(output/'publication.json',result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','request','output'): p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args(); print(json.dumps(publish(a.root.resolve(),a.request.resolve(),a.output.resolve())))
