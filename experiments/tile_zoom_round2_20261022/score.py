"""Global exact map ranks, retained per-query arrays and scalar replay."""
from __future__ import annotations
import sys
import time
import numpy as np
from .common import *
from .sources import catalog
from .project import coordinates
from experiments.benchmark_20261019 import metrics,map_rank_tree
from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
from experiments.benchmark_20261019.truth import array_sha256

def load_ids(dataset,role):
    from experiments.benchmark_20261019.truth_roles import _role_arrays
    from .sources import ALLOWED
    assert role in ALLOWED
    mp=Path(catalog()[dataset]['role_manifest']['path'])
    return _role_arrays(mp,read(mp),role)[1]

def select_truth(metadata,arrays,selection,qi):
    pieces=[np.arange(arrays['offsets'][i],arrays['offsets'][i+1]) for i in selection]
    take=np.concatenate(pieces)
    offsets=np.r_[0,np.cumsum([len(p) for p in pieces])].astype(np.int64)
    return {**metadata,'offsets':offsets,'ids':arrays['ids'][take],'weights':arrays['weights'][take],
        'eligible_counts':arrays['eligible_counts'][selection],'cutoff':arrays['cutoff'][selection],
        'query_ids_sha256':array_sha256(np.asarray(qi,np.int64))}

def panel_coordinates(fit,dataset,panel,level):
    if panel.startswith('projection-'):
        n=int(panel.split('-')[1]);role='proj_8m'
        return coordinates(fit,role,level)[:n],load_ids(dataset,role)[:n]
    if panel.startswith('heldout-'):
        n=int(panel.split('-')[1]);role='ref_heldout'
        return coordinates(fit,role,level)[:n],load_ids(dataset,role)[:n]
    if panel=='mixed-10000000':
        roles=('train_2m','proj_8m')
        return np.concatenate([coordinates(fit,r,level) for r in roles]),np.concatenate([load_ids(dataset,r) for r in roles])
    raise ValueError(panel)

def run(key,dataset,panel,level):
    level=int(level);start=time.monotonic()
    fp=ROOT/'fits'/key/'fit_receipt.json';fit=read(fp);assert fit['status']=='complete'
    tp=(ROOT/'truth'/dataset/panel).resolve();review=read(tp/'review.json');assert review['status']=='passed'
    metadata,arrays=_load_truth_panel(tp)
    assert bind(tp/'truth.json')==review['metadata']
    n=fit['binding']['train_rows']
    selection=np.load(ROOT/'data'/dataset/'screen-query-rows.npy') if n==65536 else np.arange(4096)
    qi=load_ids(dataset,'dev_queries')[selection]
    q=coordinates(fit,'dev_queries',level)[selection]
    refs,ri=panel_coordinates(fit,dataset,panel,level)
    assert len(ri)==metadata['reference_count']
    truth=select_truth(metadata,arrays,selection,qi)
    ranks=map_rank_tree.exact_map_rank_tree(q,refs,qi,ri,truth,k=15,
        dense_candidate_fraction=.5,dense_chunk_rows=65536)
    identity=dict(dataset=dataset,model=key,training_rows=n,level=level,reference_panel=panel,
        query_role='dev_queries',query_ids_sha256=array_sha256(np.asarray(qi,np.int64)),
        reference_ids_set_sha256=array_sha256(np.sort(np.asarray(ri,np.int64))),
        fit=bind(fp),truth=bind(tp/'truth.json'))
    result=metrics.score_exact(q,refs,qi,ri,truth,budgets=metrics.PRIMARY_BUDGETS,
        scaled_fractions=metrics.SCALED_FRACTIONS,k=15,rank_result=ranks,comparison_identity=identity)
    # Independent full-population FP64 subtraction witnesses; no tree reuse.
    order=np.argsort(ri,kind='stable');sorted_ids=ri[order]
    witnesses=np.linspace(0,len(q)-1,8,dtype=int)
    for row in witnesses:
        distance=np.zeros(len(refs),np.float64)
        for col in range(q.shape[1]):
            delta=np.asarray(refs[:,col],np.float64)-np.float64(q[row,col]);distance+=delta*delta
        a,b=truth['offsets'][row:row+2]
        positions=order[np.searchsorted(sorted_ids,truth['ids'][a:b])]
        for ix,pos in enumerate(positions):
            assert int((distance<distance[pos]).sum())==result['rank_strictly_closer'][a+ix]
            assert int((distance==distance[pos]).sum())==result['rank_tie_count'][a+ix]
        cutoff=np.partition(distance,14)[14];eligible=np.flatnonzero(distance<=cutoff)
        top=eligible[np.lexsort((ri[eligible],distance[eligible]))][:15]
        np.testing.assert_array_equal(ri[top],result['map_top15_reference_ids'][row])
    out=ROOT/'scores'/key/f'z{level}'/panel;assert not out.exists();out.mkdir(parents=True)
    records={}
    for name,value in result.items():
        if isinstance(value,np.ndarray):
            p=out/f'{name}.npy';np.save(p,value,allow_pickle=False);records[name]=bind(p)
    p=out/'query_selection.npy';np.save(p,selection,allow_pickle=False)
    summary=dict(status='complete',identity=identity,arrays=records,query_selection=bind(p),
        score=metrics._summary(result),query_count=len(q),full_reference_scalar_witnesses=witnesses.tolist(),
        scalar_ranks_and_top15_passed=True,global_eligibility=True,coverage_equals_one=bool((result['coverage']==1).all()),
        elapsed_seconds=time.monotonic()-start,sealed_test_opened=False,completed_utc=now())
    write(out/'summary.json',summary)
    print('score complete',key,panel,level,result['recall'].mean(axis=0).tolist(),flush=True)

if __name__=='__main__':run(*sys.argv[1:])
