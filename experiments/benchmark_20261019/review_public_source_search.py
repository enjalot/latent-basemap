"""Admit the frozen public source-search recipe against audited production roles."""
import argparse
from datetime import datetime, timezone
from pathlib import Path

from . import projection_search as producer
from .publish_first_test_gate import binding, read, sha, write


def review(root, job_path, audit_path):
    repo=Path(__file__).resolve().parents[2]
    job=read(job_path)
    assert job['argv'][:2]==['/data/latent-basemap/cuml-env/bin/python',str(repo/'experiments/benchmark_20261019/projection_search.py')]
    assert len(job['argv'])==3 and sha(producer.__file__)=='b1445c3fbc489717dfaab62972ce2d1accefd1d74378ff8c723581415fca75aa'
    spec_path=Path(job['argv'][2]);spec=read(spec_path)
    manifest_path=Path(spec['role_manifest_path']);manifest=read(manifest_path);audit=read(audit_path)
    assert audit['status']=='passed' and not audit['failures']
    assert audit['manifest_sha256']==sha(manifest_path)==spec['role_manifest_sha256']
    assert audit['manifest_id']==manifest['manifest_id']==spec['role_manifest_id']
    assert spec['query_roles']==['dev_queries','ref_heldout','projection']
    n=spec['roles']['train']['rows'];assert n in (524288,2000000)
    expected={'train':('train_512k' if n==524288 else 'train_2m',n),
              'projection':('proj_1m' if n==524288 else 'proj_4m',2*n),
              'dev_queries':('dev_queries',4096),'ref_heldout':('ref_heldout',1000000)}
    assert set(spec['roles'])==set(expected)
    for key,(role,count) in expected.items():
        v=spec['roles'][key];assert v['manifest_role']==role and v['rows']==manifest['role_sizes'][role]==count
    settings={'audit_queries':128,'audit_seed':20261019,'build_algo':'nn_descent',
              'candidate_count':128,'gate_mean_recall':.95,'gate_p10_recall':.9,
              'gpu_memory_cap_bytes':14*1024**3,'graph_degree':64,'intermediate_graph_degree':128,
              'itopk_size':256,'load_batch_rows':16384,'nn_descent_niter':20,
              'query_batch_rows':128,'search_width':8}
    for key,value in settings.items():assert spec[key]==value,(key,spec[key])
    allowed=set(settings)|set('dataset gather_receipt_path gather_receipt_sha256 graph_receipt_path graph_receipt_sha256 inputs output_dir query_roles role_manifest_id role_manifest_path role_manifest_sha256 roles source_vector_store_identity'.split())
    assert set(spec)==allowed
    out=Path(spec['output_dir']);assert out.is_relative_to(root) and not out.exists()
    assert job['threads']==4 and job['memory_gib']<=20 and job['disk_gib']<=3 and job['seconds']<=2400
    assert job['gpu'] is True and job['is_fit'] is False and not job.get('env')
    assert job['environment_role']=='graph' and job['expected_outputs']==[str(out/'search_receipt.json')]
    freeze=root/'registrations/evaluation-freeze-v1.json'
    assert sha(freeze)=='794ea32814debe4713223d4cbd1243ae501900826d30d8354aa374db124dab09'
    for x in read(freeze)['recipe_sources']:assert sha(x['path'])==x['sha256']
    graph=read(spec['graph_receipt_path']);gather=read(spec['gather_receipt_path'])
    assert graph['status']==gather['status']=='complete' and graph['rows']==gather['rows']==n and graph['k']==15
    qa=graph['exact_sample_audit'];assert qa['queries']==256 and qa['gate']['passed']
    assert qa['mean_recall_at_15']>=.95 and qa['p10_recall_at_15']>=.9
    contract=producer.audit_manifest(spec)
    return {'schema':'manager-public-source-search-admission-v1','status':'admitted','failures':[],
            'reviewed_utc':datetime.now(timezone.utc).isoformat(),'reviewer':binding(__file__),
            'job':binding(job_path),'config':binding(spec_path),'role_audit':binding(audit_path),
            'manifest':binding(manifest_path),'freeze':binding(freeze),'producer':binding(producer.__file__),
            'actual_producer_contract':contract,'frozen_search_settings':settings,
            'query_vectors_read':False,'test_values_read':False,
            'completed_search_and_projection_review_required':True}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','job','role-audit','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();assert not a.output.exists()
    write(a.output,review(a.root,a.job,a.role_audit))
