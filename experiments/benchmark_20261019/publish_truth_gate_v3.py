"""Manager truth publication with the admitted OpenAlex 4M memory plan."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .publish_first_test_gate import binding,read,sha,write
from .publish_inference_gate import FREEZE_SHA
from .schema import validate_manifest
from .source_store import open_verified_store
from .test_gate import require_test_gate
from . import truth_roles


def publish(root,request_path,output):
    if output.exists():
        raise FileExistsError(output)
    request=read(request_path);repo=Path(__file__).resolve().parents[2]
    def verify(item):
        actual=binding(item['path']);assert actual['sha256']==item['sha256'];return Path(actual['path'])
    manifest_path=verify(request['role_manifest']);manifest=read(manifest_path)
    audit_path=verify(request['role_audit']);audit=read(audit_path)
    freeze_path=verify(request['freeze']);freeze=read(freeze_path)
    assert request['freeze']['sha256']==FREEZE_SHA
    assert audit['status']=='passed' and not audit['failures']
    assert audit['manifest_sha256']==sha(manifest_path)
    assert request['dataset']==manifest['dataset_id']
    assert request['role_manifest']['manifest_id']==manifest['manifest_id']
    validate_manifest(manifest,require_verified=True)
    recipe=request['frozen_recipe'];n=int(recipe['training_size'])
    assert n in (524288,2000000,4000000)
    assert {'dataset':request['dataset'],'method':'N2','training_size':n} in freeze['cells']
    scale={524288:'512k',2000000:'2m',4000000:'4m'}[n]
    train_role='train_'+scale;proj_role={524288:'proj_1m',2000000:'proj_4m',4000000:'proj_8m'}[n]
    assert manifest['role_sizes'][train_role]==n
    assert manifest['role_sizes'][proj_role]==2*n
    assert manifest['role_sizes']['ref_heldout']==1000000 and manifest['role_sizes']['test_queries']==4096
    assert n not in audit.get('unavailable_training_sizes',[])
    public_truth_admission = None
    if n == 4000000:
        assert request['dataset'] == 'openalex-denseon'
        public_truth_admission = request['public_truth_admission']
        admission_path = verify(public_truth_admission)
        assert public_truth_admission['sha256'] == '763211ac1956fb98773accded5afc20ea97ae26e55abb526c9e0d5f7f6a95069'
        admitted = read(admission_path)
        assert admitted['status'] == 'admitted' and not admitted['failures']
        assert len(admitted['jobs']) == 2
        for item in admitted['jobs']:
            assert item['dataset'] == request['dataset']
            assert item['manifest'] == binding(manifest_path)
            assert item['role_audit'] == binding(audit_path)
            assert item['reference_populations'] == [n, 1000000, 3*n]
            job = read(verify(item['job']))
            assert job['memory_gib'] == 32 and job['seconds'] == 2400
        memory_gib, seconds, stage_bytes = 32, 2400, 40*1024**3
    elif n == 2000000:
        # Match the independently admitted public 2M execution plan. This
        # changes source-dtype host staging only; all numerical tile sizes,
        # FP32 arithmetic, exclusions and exact-boundary rules remain frozen.
        from .review_2m_truth_jobs import RESOURCE_CAPS
        memory_gib, seconds = RESOURCE_CAPS[request['dataset']]
        stage_bytes = (24 if request['dataset'] == 'monet-dino-full' else 20)*1024**3
    else:
        memory_gib = 16 if manifest['source']['shape'][1] > 1024 else 12
        seconds = 1800 if n > 524288 or manifest['source']['shape'][1] > 1024 else 900
        stage_bytes = 6*1024**3
    for key,value in {'query_role':'test_queries','query_count':4096,'source_metric':'cosine',
                      'query_batch':128,'reference_tile':262144,'resident_reference_bytes':4*1024**3,
                      'stage_reference_bytes':stage_bytes,'staging_chunk_rows':8192,
                      'audit_queries':4,'global_audit_queries':4}.items():
        assert recipe[key]==value,key
    assert np.dtype(recipe['source_dtype'])==np.dtype(manifest['source']['dtype'])
    assert recipe.get('tf32',False) is False and recipe.get('allow_tf32',False) is False
    assert recipe.get('source_compute_dtype','float32')=='float32'
    if n in (2000000, 4000000):
        row_bytes = int(manifest['source']['shape'][1])*np.dtype(manifest['source']['dtype']).itemsize
        planning_bytes = (3*n+1000000)*row_bytes + 4*(3*n)*8 + 2*262144*int(manifest['source']['shape'][1])*4 + 2*1024**3
        assert (3*n)*row_bytes <= stage_bytes and planning_bytes < memory_gib*1024**3
    panels=['ref-train-'+scale,'ref-heldout','3x-train-'+scale]
    assert recipe['panels']==panels
    contexts=[{'reference_panel':truth_roles._canonical_panel(panel),
               'training_size':0 if truth_roles._canonical_panel(panel)=='ref_heldout_1000000' else n}
              for panel in panels]
    assert [x['context'] for x in request['contexts']]==contexts
    def role_file(role,ids=False):
        section='role_id_arrays' if ids else 'role_arrays'
        p=(manifest_path.parent/manifest[section][role]).resolve()
        expected=manifest['role_id_sha256' if ids else 'role_array_sha256'][role]
        assert sha(p)==expected
        return p
    assert binding(role_file('test_queries'))==request['test_query_selector']
    assert binding(role_file('test_queries',True))==request['test_query_ids']
    source=manifest['source']
    if source.get('vector_receipt_path'):
        verification_path=source['vector_receipt_path']
        source_identity=manifest['source_vector_identity']
    else:
        source_identity=manifest['source_store_identity']
        verification_path=source_identity['verification_receipt_path']
    expected={'source_verification_receipt':binding(verification_path)}
    for label,role in [('train',train_role),('heldout','ref_heldout'),('projection',proj_role)]:
        expected[label+'_selector']=binding(role_file(role))
        expected[label+'_ids']=binding(role_file(role,True))
    assert expected==request['artifacts']
    assert request['source_vector_store']['identity']==source_identity
    assert request['source_vector_store']['shape']==source['shape']
    assert np.dtype(request['source_vector_store']['dtype'])==np.dtype(source['dtype'])
    for item in request['code']:verify(item)
    code_paths=[repo/'experiments/benchmark_20261019'/(name+'.py') for name in
                ('truth_roles','truth_gpu','truth','source_store','schema','test_gate')]
    code_paths.append(repo/'basemap/run_controller.py')
    code=[binding(p) for p in code_paths]
    # Only verified source metadata and headers are touched before publication.
    source_contract=dict(source)
    if manifest.get('source_store_identity'):
        source_contract['source_store_identity']=manifest['source_store_identity']
    with open_verified_store(source_contract) as store:
        assert store.identity==source_identity
        assert list(store.shape)==source['shape']
    common={'dataset':request['dataset'],'role_manifest':binding(manifest_path),
            'role_audit':binding(audit_path),'query_selector':request['test_query_selector'],
            'query_ids':request['test_query_ids'],'artifacts':expected,'code':code}
    grants=[{**common,'id':entry['grant_id'],'purpose':'truth','context':entry['context']}
            for entry in request['contexts']]
    out=(root/request.get('truth_output_relative',
                         'truth-test-v2/'+request['dataset']+'-'+scale+'-core')).resolve()
    assert out.is_relative_to(root.resolve()) and out != root.resolve()
    assert not out.exists()
    output.mkdir(parents=True)
    review={'status':'passed','failures':[],'request':binding(request_path),
            'role_manifest':binding(manifest_path),'role_audit':binding(audit_path),
            'references':[n,1000000,3*n],'queries':4096,'source_shape':source['shape'],
            'source_dtype':source['dtype'],'source_vectors_read':False,'publisher':binding(__file__),
            'public_truth_admission': public_truth_admission,
            'execution_resources':{'stage_reference_bytes':stage_bytes,'memory_gib':memory_gib,'seconds':seconds}}
    write(output/'input-review.json',review)
    gate={'schema':'benchmark-sealed-test-gate-v1','status':'authorized','issued_by':'/root',
          'issued_utc':datetime.now(timezone.utc).isoformat(),'stage':'frozen_evaluation',
          'policy':{'prior_sealed_roles_remain_excluded':True,'no_recipe_selection_from_test':True,
                    'report_all_registered_completed':True},'freeze':binding(freeze_path),'grants':grants,
          'manager_input_review':binding(output/'input-review.json'),'publisher':binding(__file__)}
    gate_path=output/'gate.json';write(gate_path,gate)
    argv=[str(repo/'.venv/bin/python'),'-m','experiments.benchmark_20261019.truth_roles',
          '--manifest',str(manifest_path),'--out',str(out),'--query-role','test_queries','--training-size',str(n),
          '--query-batch','128','--reference-tile','262144','--resident-reference-bytes',str(4*1024**3),
          '--stage-reference-bytes',str(stage_bytes),'--staging-chunk-rows','8192',
          '--audit-queries','4','--global-audit-queries','4']
    gate_specs={}
    for panel,grant in zip(panels,grants):
        spec={'test_gate_path':str(gate_path),'test_gate_sha256':sha(gate_path),'test_gate_grant':grant['id']}
        gate_specs[panel]=spec
        p=output/(panel+'.gate-spec.json');write(p,spec)
        require_test_gate(spec,purpose='truth',dataset=request['dataset'],role_manifest_path=manifest_path,
                          context=grant['context'],artifacts={k:v['path'] for k,v in expected.items()})
        argv+=['--reference-panel',panel,'--test-gate-spec',panel+'='+str(p)]
    # Exercise the actual frozen consumer's canonical context construction,
    # stopping before its first source-store open or any vector/role reads.
    class SourceBoundary(Exception):
        pass
    def stop_source(*args,**kwargs):
        raise SourceBoundary()
    with patch.object(truth_roles,'_open_verified_source_store',stop_source):
        try:
            truth_roles.build_density_truth(manifest_path,out,only_panels=panels,
                query_role='test_queries',training_size=n,test_gate_specs=gate_specs,
                test_artifacts={k:v['path'] for k,v in expected.items()})
        except SourceBoundary:
            pass
        else:
            raise AssertionError('Frozen truth consumer did not reach expected source-open boundary')
    for key,value in expected.items():argv+=['--test-artifact',key+'='+value['path']]
    job={'id':request.get('job_id',request['dataset']+'-'+scale+'-test-core-truth-v2'),'argv':argv,'threads':4,
         'memory_gib':memory_gib,'disk_gib':1,'seconds':seconds,
         'gpu':True,'is_fit':False,'expected_outputs':[str(out/request['dataset']/'density_truth_receipt.json')]}
    job_path=output/'truth.job.json';write(job_path,job)
    result={'status':'published','gate':binding(gate_path),'job':binding(job_path),'input_review':binding(output/'input-review.json'),
            'consumer_metadata_preflight':{'status':'passed','contexts':contexts,
                'source_and_test_values_read':False,'boundary':'truth_roles._open_verified_source_store'}}
    write(output/'publication.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','request','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();print(json.dumps(publish(a.root,a.request,a.output)))
