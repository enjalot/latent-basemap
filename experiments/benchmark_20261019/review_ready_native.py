"""Manager admission for the corrected OpenAlex full-dose2M native recipe."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

from .native_fit import audit_spec_contract, validate_graph_role_binding
from .publish_first_test_gate import binding, read, sha, write
from .review_ready_neural import execution


def review(root, job_path, output):
    job=read(job_path); cfg_path=Path(job['argv'][2]);cfg=read(cfg_path)
    assert sha(job_path)=='87f42eaaa498f3a555ba90b5aab37ddc23aaf1a3d6c6d4970b3296743c58c9f4'
    assert sha(cfg_path)=='aafb5f17b4c195958721dd772144f895e13eb0fd8441bd919410ad3fc2a91183'
    assert job['argv'][:2]==['/home/enjalot/code/latent-basemap/.venv/bin/python',
                            '/home/enjalot/code/latent-basemap/experiments/benchmark_20261019/native_fit.py']
    assert len(job['argv'])==3 and job['environment_role']=='native_torch'
    assert (job['threads'],job['memory_gib'],job['disk_gib'],job['seconds'])==(4,20,4,1200)
    assert job['gpu'] is True and job['is_fit'] is True and not job.get('env')
    out=Path(cfg['output_dir']);assert not out.exists()
    assert job['expected_outputs']==[str(out/'complete.json')]
    freeze_path=root/'registrations/evaluation-freeze-v1.json'
    assert sha(freeze_path)=='794ea32814debe4713223d4cbd1243ae501900826d30d8354aa374db124dab09'
    freeze=read(freeze_path)
    assert {'dataset':'openalex-denseon','method':'N2','training_size':2000000} in freeze['cells']
    for item in freeze['recipe_sources']:assert sha(item['path'])==item['sha256']
    pilot=read(root/'reports/openalex-rowwise512k-N2-manager-fit-review-v2.json')
    assert pilot['status']=='passed' and not pilot['failures']
    assert binding(pilot['fit_receipt']['path'])==pilot['fit_receipt']
    fit=read(pilot['fit_receipt']['path'])
    assert sha(job['argv'][1])==fit['runner_code_sha256']
    pilot_cfg=read(pilot['fit_spec']['path'])
    route={'dataset','roles','inputs','output_dir','graph','gather_receipt_path','updates'}
    assert {k:v for k,v in cfg.items()if k not in route}=={k:v for k,v in pilot_cfg.items()if k not in route}
    assert cfg['updates']==15000 and cfg['dimension']==2 and cfg['torch_threads']==4
    mp=Path(cfg['role_manifest_path']);m=read(mp);assert m['dataset_id']=='openalex-denseon'
    ap=root/'reports/openalex-rowwise-role-independent-audit-v1.json';a=read(ap)
    assert a['status']=='passed'and not a['failures']
    assert a['manifest_sha256']==cfg['role_manifest_sha256']==sha(mp)
    assert cfg['role_manifest_id']==cfg['source_manifest_id']==m['manifest_id']
    assert cfg['inputs']['source_vector_store']==pilot_cfg['inputs']['source_vector_store']
    expected={'train':('train_2m',2000000),'projection':('proj_4m',4000000),
              'dev_queries':('dev_queries',4096),'ref_heldout':('ref_heldout',1000000)}
    assert set(cfg['roles'])==set(expected)
    for alias,(role,count)in expected.items():
        x=cfg['roles'][alias];assert x['manifest_role']==role and x['rows']==m['role_sizes'][role]==count
        for key,section,hashes in [('ids','role_id_arrays','role_id_sha256'),('store_rows','role_arrays','role_array_sha256')]:
            p=Path(m[section][role]);p=p if p.is_absolute()else mp.parent/p
            assert Path(x[key]).resolve()==p.resolve() and sha(p)==m[hashes][role]
    contract=audit_spec_contract(cfg)
    gp=Path(cfg['gather_receipt_path']);g=read(gp)
    assert sha(gp)=='f24954b8933ad9edfcc7085eaac452432ebe4afaea71c27e5bef999491370120'
    graph_path=Path(cfg['graph']['directory'])/'graph_receipt.json';gr=read(graph_path)
    assert sha(graph_path)=='1f45fbef3f2856992f0431e0a9ce51b480735f2605e2d12baf1dfff9122137ce'
    assert g['status']==gr['status']=='complete'and g['rows']==gr['rows']==2000000
    assert gr['gather_receipt']['sha256']==sha(gp)
    assert g['output_cast']=='none'and Path(cfg['inputs']['train_vectors']).resolve()==Path(g['output']['path']).resolve()
    assert sha(g['output']['path'])==g['output']['sha256']==gr['source_vectors']['sha256']
    assert g['role_identity']==gr['role_identity']
    assert gr['exact_sample_audit']['gate']['passed'] and gr['k']==15
    assert gr['exact_sample_audit']['queries']==256
    assert gr['exact_sample_audit']['mean_recall_at_15']>=.95 and gr['exact_sample_audit']['p10_recall_at_15']>=.9
    validate_graph_role_binding(gr,role_manifest_id=m['manifest_id'],train_ids_manifest_sha256=m['role_id_sha256']['train_2m'],train_store_rows_manifest_sha256=m['role_array_sha256']['train_2m'])
    for item in gr['artifacts'].values():assert sha(item['path'])==item['sha256']
    result={'schema':'benchmark-native-fit-manager-admission-v1','status':'admitted','failures':[],
            'job':binding(job_path),'fit_spec':binding(cfg_path),'freeze':binding(freeze_path),
            'role_audit':binding(ap),'role_contract':contract,'prior_same_recipe_review':binding(root/'reports/openalex-rowwise512k-N2-manager-fit-review-v2.json'),
            'gather':binding(gp),'graph':binding(graph_path),'gather_execution':execution(root,gp),
            'graph_execution':execution(root,graph_path),'successful_updates_required':15000,
            'source_values_read':'gather payload hash only; original source header/stat/verification identity checked',
            'test_role_values_read':False,'reviewer':binding(__file__)}
    write(output,result);print(json.dumps({'status':'admitted','output':binding(output)}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--job',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    assert not a.output.exists();review(a.root,a.job,a.output)
