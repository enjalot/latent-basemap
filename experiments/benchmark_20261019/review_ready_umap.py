"""Review CPU UMAP fit inputs, frozen recipe, and optional qualified runtime."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from .native_fit import audit_spec_contract, validate_graph_role_binding
from .methods import recipe
from .publish_first_test_gate import binding, read, sha, write
from .review_ready_neural import execution


def review(root, request):
    jp=Path(request['job']); job=read(jp)
    assert job['argv'][0]=='/data/latent-basemap/umap06dev-env/bin/python'
    assert job['gpu'] is False and job['is_fit'] is True and job['threads']==4
    assert job['environment_role']=='umap_cpu' and job['disk_gib']<=4
    cp=Path(job['argv'][-1]); cfg=read(cp)
    assert not Path(cfg['output_dir']).exists()
    n=cfg['roles']['train']['rows']; method=cfg['method']; dim=cfg['dimension']
    assert n in (524288,2000000) and method in ('U2-d','U2-n60','U3-d')
    assert dim==(3 if method=='U3-d' else 2)
    assert set(cfg)<=set('dataset dimension gather_receipt_path graph_identity graph_receipt_path inputs method n_jobs output_dir projection_threads role_ids role_manifest_id role_manifest_path role_manifest_sha256 roles seed source_manifest_id source_vector_store_identity verbose n_epochs'.split())
    assert cfg['n_jobs']==cfg['projection_threads']==4 and cfg['seed']==42 and cfg.get('n_epochs') is None
    parameters=recipe(method,dimension=dim,seed=42,n_epochs=None)
    assert parameters['init']=='spectral' and parameters['n_epochs'] is None
    assert parameters['negative_sample_rate']==(60 if method=='U2-n60' else 5)
    freeze_path=root/'registrations/evaluation-freeze-v1.json'
    assert sha(freeze_path)=='794ea32814debe4713223d4cbd1243ae501900826d30d8354aa374db124dab09'
    freeze=read(freeze_path)
    for x in freeze['recipe_sources']:assert sha(x['path'])==x['sha256']
    mp=Path(cfg['role_manifest_path']); m=read(mp); ap=Path(request['role_audit']);a=read(ap)
    assert a['status']=='passed' and not a['failures']
    assert sha(mp)==a['manifest_sha256']==cfg['role_manifest_sha256']
    assert cfg['role_manifest_id']==cfg['source_manifest_id']==m['manifest_id']
    if n == 524288:
        assert job['memory_gib'] <= 12 and job['seconds'] <= 2400
    elif m['dataset_id'] == 'monet-dino-full':
        assert job['memory_gib'] == 40
        assert job['seconds'] <= (7200 if method == 'U2-n60' else 6000)
    else:
        assert 24 <= job['memory_gib'] <= 26 and job['seconds'] <= 6000
    if n == 2000000:
        assert 'runtime_contract' in request
    assert {'dataset':m['dataset_id'],'method':method,'training_size':n} in freeze['cells']
    expected={'train':('train_512k' if n==524288 else 'train_2m',n),
              'projection':('proj_1m' if n==524288 else 'proj_4m',2*n),
              'dev_queries':('dev_queries',4096),'ref_heldout':('ref_heldout',1000000)}
    assert set(cfg['roles'])==set(expected)
    for alias,(role,count) in expected.items():
        q=cfg['roles'][alias]; assert q['manifest_role']==role and q['rows']==m['role_sizes'][role]==count
        for key,section,hashes in [('ids','role_id_arrays','role_id_sha256'),('store_rows','role_arrays','role_array_sha256')]:
            p=(mp.parent/m[section][role]).resolve()
            assert Path(q[key]).resolve()==p and sha(p)==m[hashes][role]
    contract=audit_spec_contract(cfg)
    gp=Path(cfg['gather_receipt_path']);g=read(gp)
    rp=Path(cfg['graph_receipt_path']);gr=read(rp)
    assert g['status']==gr['status']=='complete' and g['rows']==gr['rows']==n
    assert g['role_manifest_id']==gr['source_manifest_id']==m['manifest_id']
    assert g['role_identity']==gr['role_identity'] and gr['gather_receipt']['sha256']==sha(gp)
    assert g['output_cast']=='none'
    assert Path(cfg['inputs']['train_vectors']).resolve()==Path(g['output']['path']).resolve()
    assert sha(g['output']['path'])==g['output']['sha256']==gr['source_vectors']['sha256']
    vectors=np.load(g['output']['path'],mmap_mode='r',allow_pickle=False)
    assert vectors.shape==(n,m['source']['shape'][1]) and vectors.dtype==np.dtype(m['source']['dtype'])
    assert cfg['inputs']['distance_kind']=='cosine'
    for key,name in [('knn_indices','knn_indices.npy'),('knn_distances','knn_cosine_distances.npy')]:
        x=gr['artifacts'][name]
        assert Path(cfg['inputs'][key]).resolve()==Path(x['path']).resolve()
        assert sha(x['path'])==x['sha256']
        assert np.load(x['path'],mmap_mode='r',allow_pickle=False).shape==(n,15)
    qa=gr['exact_sample_audit']; assert gr['k']==15 and qa['queries']==256 and qa['gate']['passed']
    assert qa['mean_recall_at_15']>=.95 and qa['p10_recall_at_15']>=.9
    validate_graph_role_binding(gr,role_manifest_id=m['manifest_id'],
        train_ids_manifest_sha256=m['role_id_sha256'][expected['train'][0]],
        train_store_rows_manifest_sha256=m['role_array_sha256'][expected['train'][0]])
    runtime=None
    repo=Path(__file__).resolve().parents[2]
    if 'runtime_contract' in request:
        rp2=Path(request['runtime_contract']);rt=read(rp2)
        wrappers={
            'umap-scipy-ilp64-runtime-contract-v2':('run_umap_scipy_ilp64','7cfe50f347fd6555f1fc83daa32c8cb598c2fbb7e8b4321e1ec7cf2d40607676'),
            'umap-scipy-ilp64-runtime-contract-v3':('run_umap_scipy_ilp64_v3','8057d1420843436e99182f1d4c5ce3eadd74c35295e3743ba7e95cfd0f22a4ff'),
        }
        module,wrapper_sha=wrappers[rt['schema']]
        assert job['argv'][1:4]==[str(repo/'experiments/benchmark_20261019'/(module+'.py')),'--contract',str(rp2)]
        assert sha(job['argv'][1])==rt['wrapper_sha256']==wrapper_sha
        assert sha(cp)==rt['fit_spec_sha256'] and str(cp)==rt['fit_spec_path']
        assert rt['umap_run_path']==str(repo/'experiments/benchmark_20261019/run.py')
        assert rt['umap_run_sha256']==sha(rt['umap_run_path'])=='1f61d1c0756a94d3c36a01153579baa86fa6ceaff9047ac143ec21391a916c1e'
        oldp=Path(request['original_fit_spec']);old=read(oldp)
        assert {k:v for k,v in cfg.items() if k!='output_dir'}=={k:v for k,v in old.items() if k!='output_dir'}
        rebinding = None
        if m['dataset_id'] == 'monet-dino-full' and n == 2000000:
            template_path = Path(request['prior_fit_template']); template = read(template_path)
            corrected = dict(template, graph_receipt_path=cfg['graph_receipt_path'])
            corrected['inputs'] = dict(template['inputs'], knn_indices=cfg['inputs']['knn_indices'],
                                        knn_distances=cfg['inputs']['knn_distances'])
            assert corrected == old
            rebinding = {'original_template': binding(template_path),
                         'changed_fields': ['graph_receipt_path', 'inputs.knn_indices', 'inputs.knn_distances'],
                         'verified_graph': binding(rp)}
        build_review_path=root/'reports/scipy118-ilp64-mkl-v2-build-manager-review-v1.json'
        br=read(build_review_path)
        assert sha(build_review_path)=='688d76cd3616919ffe42f58c486b76892c7a0751f347314985add2560033d428'
        assert br['status']=='passed' and not br['failures']
        assert br['build_receipt']==binding(rt['build_receipt_path'])
        assert job['expected_outputs']==[str(Path(cfg['output_dir'])/'receipt.json'),rt['runtime_receipt_path']]
        assert not Path(rt['runtime_receipt_path']).exists()
        env=os.environ.copy();env.update(job['env'])
        for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMBA_NUM_THREADS'):env[key]='4'
        env['PYTHONDONTWRITEBYTECODE']='1'
        code='import sys,json;from pathlib import Path;sys.path.insert(0,'+repr(str(repo))+');from experiments.benchmark_20261019.'+module+' import verify_contract;v=verify_contract(Path(sys.argv[1]),Path(sys.argv[2]));print(json.dumps(v[-1]))'
        proc=subprocess.run([job['argv'][0],'-c',code,str(rp2),str(cp)],env=env,capture_output=True,text=True,timeout=60)
        assert proc.returncode==0,proc.stderr
        imported=json.loads(proc.stdout.strip().splitlines()[-1])
        assert imported['numpy']['version']=='2.5.2'
        runtime={'contract':binding(rp2),'wrapper':binding(job['argv'][1]),'build_review':binding(build_review_path),
                 'original_fit_spec':binding(oldp),'only_fit_spec_change':'output_dir','actual_runtime_preflight':imported,
                 'upstream_graph_rebinding': rebinding}
    else:
        assert len(job['argv'])==3 and job['argv'][1]==str(repo/'experiments/benchmark_20261019/run.py')
        assert not job.get('env') and job['expected_outputs']==[str(Path(cfg['output_dir'])/'receipt.json')]
    return {'dataset':m['dataset_id'],'method':method,'training_rows':n,'scheduler_spec':binding(jp),
            'fit_spec':binding(cp),'role_audit':binding(ap),'manifest':binding(mp),
            'gather':binding(gp),'graph':binding(rp),'gather_execution':execution(root,gp),'graph_execution':execution(root,rp),
            'parameters':parameters,'role_contract':contract,'runtime_qualification':runtime,
            'host_memory_gib':job['memory_gib'],'watchdog_seconds':job['seconds']}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('root','request','output'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();assert not a.output.exists()
    result={'schema':'manager-ready-umap-admission-v1','status':'admitted','failures':[],
            'issued_utc':datetime.now(timezone.utc).isoformat(),'request':binding(a.request),
            'reviewer':binding(__file__),'cells':[review(a.root,x) for x in read(a.request)['cells']],
            'source_values_read':'Gathered vector bytes hashed; original sources checked by header/stat/receipt identity only.',
            'test_values_read':False,'completed_fit_review_required':True}
    write(a.output,result);print(json.dumps({'status':'admitted','output':binding(a.output)}))
