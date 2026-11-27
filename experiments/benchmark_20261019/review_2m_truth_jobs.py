"""Admit public 2M exact-truth jobs with fixed arithmetic and larger host staging."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import truth_roles as producer
from .publish_first_test_gate import binding, read, sha, write
from .review_public_preparation import options
from .schema import validate_manifest


AUDITS={'openalex-denseon':'openalex-rowwise-role-independent-audit-v1.json',
        'minilm-wikipedia-en':'wiki-rowwise-partial-role-independent-audit-v1.json',
        'jina-fineweb-en':'fineweb-rowwise-role-independent-audit-v1.json',
        'monet-dino-pca768':'monet-dino-pca768-paired-role-derivative-manager-audit-v1.json',
        'minilm-mix':'minilm-mix-role-independent-audit-v5d.json',
        'monet-clip':'monet-clip-source-receipt-derivative-audit-v1.json',
        'jina-multilingual':'jina-multilingual-rowwise-role-independent-audit-v3.json',
        'monet-dino-full':'dino-paired-rowwise-role-independent-audit-v1.json'}
ORIGINAL_DATASETS=('openalex-denseon','minilm-wikipedia-en','jina-fineweb-en','monet-dino-pca768')
RESOURCE_CAPS={'openalex-denseon':(16,1800),'minilm-wikipedia-en':(12,1200),
               'jina-fineweb-en':(16,1800),'monet-dino-pca768':(16,1800),
               'minilm-mix':(16,2400),'monet-clip':(20,600),
               'jina-multilingual':(20,900),'monet-dino-full':(28,3600)}


def review(root,job_path,training_rows=2000000):
    repo=Path(__file__).resolve().parents[2];job=read(job_path)
    assert job['argv'][:3]==[str(repo/'.venv/bin/python'),'-m','experiments.benchmark_20261019.truth_roles']
    opts=options(job['argv']);mp=Path(opts['--manifest'][0]);m=read(mp)
    validate_manifest(m,require_verified=True)
    dataset=m['dataset_id'];ap=root/'reports'/AUDITS[dataset];audit=read(ap)
    assert training_rows in (2000000,4000000)
    assert training_rows!=4000000 or dataset=='openalex-denseon'
    size='2m' if training_rows==2000000 else '4m'
    assert audit['status']=='passed' and not audit['failures']
    assert audit['manifest_sha256']==sha(mp)
    stage_cap=(40 if training_rows==4000000 else 24 if dataset=='monet-dino-full' else 20)*1024**3
    expected={'--manifest':[str(mp)],'--out':opts['--out'],'--query-role':opts['--query-role'],
              '--query-batch':['128'],'--reference-tile':['262144'],'--resident-reference-bytes':[str(4*1024**3)],
              '--stage-reference-bytes':[str(stage_cap)],'--staging-chunk-rows':['8192'],
              '--audit-queries':['4'],'--global-audit-queries':['4'],
              '--reference-panel':[f'ref-train-{size}','ref-heldout',f'3x-train-{size}']}
    query=opts['--query-role'][0];assert query in ('dev_queries','train_512k')
    if query=='train_512k':expected['--query-prefix-rows']=['4096']
    assert opts==expected
    out=Path(opts['--out'][0]);assert out.is_relative_to(root) and not out.exists()
    assert job['gpu'] and not job['is_fit'] and not job.get('env')
    assert (job['threads'],job['disk_gib'])==(4,1)
    assert (job['memory_gib'],job['seconds'])==((32,2400) if training_rows==4000000 else RESOURCE_CAPS[dataset])
    assert job['expected_outputs']==[str(out/dataset/'density_truth_receipt.json')]
    train_role='train_'+size
    projection_role='proj_4m' if training_rows==2000000 else 'proj_8m'
    counts={'dev_queries':4096,'train_512k':524288,train_role:training_rows,
            'ref_heldout':1000000,projection_role:2*training_rows}
    roles={}
    for role,count in counts.items():
        assert m['role_sizes'][role]==count
        rows,ids,rp,ip=producer._role_arrays(mp,m,role)
        assert rows.shape==ids.shape==(count,) and rows.dtype.kind in 'iu' and ids.dtype.kind in 'iu'
        assert np.all(rows>=0) and np.all(rows<m['source']['shape'][0])
        roles[role]={'selectors':binding(rp),'ids':binding(ip),'rows':count}
    for section in ('role_arrays','role_id_arrays'):
        a=np.load((mp.parent/m[section]['train_512k']).resolve(),mmap_mode='r',allow_pickle=False)
        b=np.load((mp.parent/m[section][train_role]).resolve(),mmap_mode='r',allow_pickle=False)
        assert np.array_equal(a[:4096],b[:4096]),'fitted diagnostic IDs are not a shared nested prefix'
    source,identity,_=producer._open_verified_source_store(mp,m['source']);source.close()
    class BeforeValues(Exception):pass
    def stop(*args,**kwargs):raise BeforeValues()
    original_open=producer._open_verified_source_store;opened=[]
    def track(*args,**kwargs):
        v=original_open(*args,**kwargs);opened.append(v[0]);return v
    try:
        with patch.object(producer,'_open_verified_source_store',track),patch.object(producer.IndexedEmbeddingRole,'__getitem__',stop):
            try:producer.build_density_truth(mp,out,query_batch=128,reference_chunk_rows=262144,
                max_resident_reference_bytes=4*1024**3,max_staged_reference_bytes=stage_cap,
                staging_chunk_rows=8192,audit_query_count=4,global_audit_query_count=4,
                only_panels=expected['--reference-panel'],query_role=query,
                query_prefix_rows=4096 if query=='train_512k' else None)
            except BeforeValues:pass
            else:raise AssertionError('actual producer did not stop at its query-vector boundary')
    finally:
        for x in opened:x.close()
    assert not out.exists()
    row_bytes=int(m['source']['shape'][1])*np.dtype(m['source']['dtype']).itemsize
    stage_union=3*training_rows*row_bytes
    assert stage_union<=stage_cap
    # The prior heldout staging allocation can overlap construction of the
    # final union. Add conservative selector/sort and float32 tile allowances.
    stage_overlap=(3*training_rows+1000000)*row_bytes
    numerical_allowance=2*262144*int(m['source']['shape'][1])*4
    planning_bytes=stage_overlap+4*(3*training_rows)*8+numerical_allowance+2*1024**3
    assert planning_bytes<job['memory_gib']*1024**3
    return {'dataset':dataset,'query_role':query,'query_count':4096,'job':binding(job_path),
            'manifest':binding(mp),'role_audit':binding(ap),'roles':roles,'source_identity':identity,
            'actual_producer_preflight':'passed before source-vector read or GPU access',
            'fixed_fitted_cohort':f'first 4096 ordered train_512k IDs; also verified equal to {train_role} prefix',
            'memory':{'union_source_dtype_bytes':stage_union,'stage_overlap_bytes':stage_overlap,
                      'planning_bytes_including_tiles_selectors_and_2GiB_runtime':planning_bytes,
                      'reservation_bytes':job['memory_gib']*1024**3},
            'reference_populations':[training_rows,1000000,3*training_rows]}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','jobs-dir','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--dataset',action='append',choices=sorted(AUDITS))
    p.add_argument('--training-rows',type=int,choices=(2000000,4000000),default=2000000)
    a=p.parse_args();assert not a.output.exists()
    freeze=a.root/'registrations/evaluation-freeze-v1.json'
    assert sha(freeze)=='794ea32814debe4713223d4cbd1243ae501900826d30d8354aa374db124dab09'
    for x in read(freeze)['recipe_sources']:assert sha(x['path'])==x['sha256']
    assert sha(producer.__file__)=='f88f2764f057ac7068007db2c32a0b364c2ef5148c4774cc0137147cc138675f'
    datasets=a.dataset or list(ORIGINAL_DATASETS)
    assert a.training_rows!=4000000 or datasets==['openalex-denseon']
    assert all({'dataset':d,'method':'N2','training_size':a.training_rows} in read(freeze)['cells'] for d in datasets)
    assert len(datasets)==len(set(datasets))
    jobs=sorted(a.jobs_dir.glob('*.job.json'));assert len(jobs)==2*len(datasets)
    cells=[review(a.root,path,a.training_rows)for path in jobs]
    assert {(x['dataset'],x['query_role'])for x in cells}=={(d,q)for d in datasets for q in ('dev_queries','train_512k')}
    write(a.output,{'schema':f'manager-{a.training_rows//1000000}m-public-truth-admission-v1','status':'admitted','failures':[],
                    'reviewed_utc':datetime.now(timezone.utc).isoformat(),'reviewer':binding(__file__),
                    'freeze':binding(freeze),'jobs':cells,'source_vector_values_read':False,
                    'arithmetic_policy':'Unchanged FP32 cosine, TF32 off, query128/reference262144 tiles, exact top15/all ties, four scalar witnesses. Only host source-dtype staging cap increased.',
                    'completed_truth_review_required':True})
