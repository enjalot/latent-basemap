"""Fitted-query diagnostics against family-disjoint unseen references."""
from __future__ import annotations
import os
os.environ.setdefault('NVIDIA_TF32_OVERRIDE','0')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import sys
import time
import numpy as np
from .common import *
from .sources import Source,catalog
from .truth import population
from .score import load_ids,panel_coordinates,select_truth
from .project import coordinates
from experiments.benchmark_20261019 import truth_roles,metrics,map_rank_tree
from experiments.benchmark_20261019.truth_gpu import build_truth_gpu
from experiments.benchmark_20261019.truth import save_truth,array_sha256
from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel

def validate_query(dataset):
    c=catalog()[dataset];f=c['query_roles']['fitted_train_prefix4096']
    for key in ('groups','ids','rows'):assert bind(f[key]['path'])==f[key]
    ids=np.asarray(load_ids(dataset,'train_2m')[:4096],np.int64)
    np.testing.assert_array_equal(ids,np.load(f['ids']['path'])[:4096])
    audit=read(c['role_audit']['path']);assert audit['status']=='passed' and not audit['failures']
    return ids,f

def truth(dataset,panel):
    from basemap.run_controller import require_active_lease
    require_active_lease();start=time.monotonic()
    assert panel in ('heldout-65536','heldout-262144','projection-8000000')
    source=Source(dataset);qi,query_binding=validate_query(dataset)
    q=source.vectors('train_2m',slice(0,4096));rows,ids=population(source,panel)
    assert not np.isin(qi,ids).any()
    rows,ids=truth_roles._physical_reference_order(rows,ids)
    staged,staging=truth_roles._stage_reference_vectors(source.store,rows,max_bytes=16*1024**3,chunk_rows=8192)
    value=build_truth_gpu(q,staged,qi,ids,'cosine',k=15,query_batch=128,reference_chunk_rows=131072,
        max_resident_reference_bytes=0,audit_query_count=4,global_audit_query_count=4)
    assert value['cuda_receipt']['global_scalar_witnesses']['passed']
    value.update(dataset_id=dataset,query_role='fitted_train_prefix4096',query_count=4096,query_binding=query_binding,
        reference_panel=panel,reference_count=len(ids),role_manifest=source.record['role_manifest'],
        role_audit=source.record['role_audit'],source_store=source.store_binding,staging=staging,
        family_policy='registered training and unseen reference roles are component-disjoint; stable-ID self excluded by exact backend',
        sealed_test_opened=False,elapsed_seconds=time.monotonic()-start)
    out=ROOT/'truth'/dataset/f'fitted-{panel}';assert not out.exists();out.mkdir(parents=True)
    save_truth(value,out)
    _,arrays=_load_truth_panel(out)
    for a,b in zip(arrays['offsets'][:-1],arrays['offsets'][1:]):assert abs(arrays['weights'][a:b].sum()-15)<1e-10
    write(out/'review.json',dict(status='passed',metadata=bind(out/'truth.json'),global_scalar_witnesses_passed=True,
        all_arrays_rehashed=True,all_query_mass_sums_15=True,query_binding=query_binding,completed_utc=now()))
    source.close();print('fitted truth complete',dataset,panel)

def score(key,dataset,panel,level):
    level=int(level);start=time.monotonic();fp=ROOT/'fits'/key/'fit_receipt.json';fit=read(fp)
    assert fit['status']=='complete';qi,qbinding=validate_query(dataset)
    tp=ROOT/'truth'/dataset/f'fitted-{panel}';assert read(tp/'review.json')['status']=='passed'
    metadata,arrays=_load_truth_panel(tp);truth={**metadata,**arrays}
    q=coordinates(fit,'train_2m',level)[:4096];refs,ri=panel_coordinates(fit,dataset,panel,level)
    rank=map_rank_tree.exact_map_rank_tree(q,refs,qi,ri,truth)
    result=metrics.score_exact(q,refs,qi,ri,truth,budgets=metrics.PRIMARY_BUDGETS,scaled_fractions=metrics.SCALED_FRACTIONS,rank_result=rank)
    # Full-reference arithmetic replay on eight deterministic fitted queries.
    order=np.argsort(ri,kind='stable');sortids=ri[order]
    for row in np.linspace(0,4095,8,dtype=int):
        d=np.zeros(len(refs),np.float64)
        for col in range(q.shape[1]):d+=(np.asarray(refs[:,col],np.float64)-np.float64(q[row,col]))**2
        a,b=arrays['offsets'][row:row+2];pos=order[np.searchsorted(sortids,arrays['ids'][a:b])]
        for j,p in enumerate(pos):
            assert (d<d[p]).sum()==result['rank_strictly_closer'][a+j]
            assert (d==d[p]).sum()==result['rank_tie_count'][a+j]
    out=ROOT/'scores'/key/f'z{level}'/f'fitted-{panel}';assert not out.exists();out.mkdir(parents=True)
    records={}
    for name,value in result.items():
        if isinstance(value,np.ndarray):
            p=out/f'{name}.npy';np.save(p,value,allow_pickle=False);records[name]=bind(p)
    write(out/'summary.json',dict(status='complete',fit=bind(fp),truth=bind(tp/'truth.json'),query_binding=qbinding,
        query_role='fitted_train_prefix4096',query_count=4096,reference_panel=panel,reference_count=len(ri),
        arrays=records,score=metrics._summary(result),full_reference_rank_witnesses=8,
        elapsed_seconds=time.monotonic()-start,completed_utc=now(),sealed_test_opened=False))
    print('fitted score complete',key,panel,level,result['recall'].mean(axis=0).tolist())

if __name__=='__main__':
    if sys.argv[1]=='truth':truth(*sys.argv[2:])
    elif sys.argv[1]=='score':score(*sys.argv[2:])
    else:raise SystemExit('truth|score required')
