"""Exact all-query global ranks and separately labeled owner-restricted recovery."""
from .common import *
import numpy as np
import sys
import time
from experiments.benchmark_20261019 import metrics,map_rank_tree
from experiments.benchmark_20261019.truth import array_sha256


def truth_panel():
    folder=LEGACY/'validation/source-truth'
    ids=np.load(ROOT/'data/legacy255k/stable_ids.u32.npy').astype(np.int64)
    ri,qi=ids[:250000],ids[250000:]
    off=np.load(folder/'offsets.u64.npy');ix=np.load(folder/'reference_indices.u32.npy');mass=np.load(folder/'mass.f64.npy')
    truth=dict(offsets=off,ids=ri[ix],weights=mass,query_ids_sha256=array_sha256(qi),
               reference_ids_set_sha256=array_sha256(np.sort(ri)))
    return truth,qi,ri,ix


def owner_scores(y,owner,truth,truth_indices):
    # Independent simple full-leaf arithmetic; denominator is global top15 mass.
    off=truth['offsets'];mass=truth['weights'];result=np.zeros((5000,3));loaded=np.zeros(5000,np.int64)
    for cell in np.unique(owner[250000:]):
        refs=np.flatnonzero(owner[:250000]==cell)
        qs=np.flatnonzero(owner[250000:]==cell)
        sorted_refs=np.sort(refs)
        for q in qs:
            a,b=off[q:q+2];tr=truth_indices[a:b];weights=mass[a:b]
            valid=np.isin(tr,sorted_refs);tr=tr[valid];weights=weights[valid]
            dist=metrics._map_distance(y[250000+q],y[refs]);loaded[q]=len(refs)
            td=metrics._map_distance(y[250000+q],y[tr])
            for col,budget in enumerate((15,250,2000)):
                if budget>=len(refs):result[q,col]=weights.sum()/15;continue
                cutoff=np.partition(dist,budget-1)[budget-1]
                before=int(np.sum(dist<cutoff));ties=int(np.sum(dist==cutoff))
                result[q,col]=(weights[td<cutoff].sum()+weights[td==cutoff].sum()*(budget-before)/ties)/15
    return result,loaded


def run(name):
    start=time.monotonic();folder=ROOT/'fits'/name
    if (folder/'fit.json').exists():
        fit=read(folder/'fit.json');cp=Path(fit['coordinates']['path']);assert bind(cp)==fit['coordinates']
        partition=Path(fit['partition']['path']);owner=np.load(read(partition)['owner']['path'])
    else:
        cp=ROOT/'data/legacy255k'/f'{name}.npy';fit=None;owner=None
    y=np.load(cp);assert y.shape[0]==255000
    truth,qi,ri,tix=truth_panel();q=y[250000:];refs=y[:250000]
    rank=map_rank_tree.exact_map_rank_tree(q,refs,qi,ri,truth,k=15)
    result=metrics.score_exact(q,refs,qi,ri,truth,budgets=(15,250,2000),rank_result=rank)
    witnesses=[]
    for row in [0,777,1777,2999,3999,4999]:
        dist=metrics._map_distance(q[row],refs);a,b=truth['offsets'][row:row+2]
        for j,pos in enumerate(tix[a:b]):
            assert int(np.sum(dist<dist[pos]))==result['rank_strictly_closer'][a+j]
            assert int(np.sum(dist==dist[pos]))==result['rank_tie_count'][a+j]
        witnesses.append(row)
    out=ROOT/'scores'/name/'v2';assert not out.exists();out.mkdir(parents=True)
    for key in ['recall','rank_strictly_closer','rank_tie_count','map_top15_reference_ids']:
        np.save(out/f'{key}.npy',result[key])
    local=None
    if owner is not None:
        local,loaded=owner_scores(y,owner,truth,tix);np.save(out/'owner_recall.npy',local);np.save(out/'loaded.npy',loaded)
    fields=read(ROOT/'data/legacy255k/cohorts.json')
    cohorts={}
    for field in ['field','decade','type']:
        vals=np.array(['<missing>' if v.get(field) is None else str(v[field]) for v in fields]);cohorts[field]={}
        for value in np.unique(vals):
            mask=vals==value
            cohorts[field][str(value)]=dict(n=int(mask.sum()),recall=result['recall'][mask].mean(axis=0).tolist())
    write(out/'summary.json',dict(status='complete',name=name,coordinates=bind(cp),
        fit=bind(folder/'fit.json') if fit else None,mode='transductive development',queries=5000,references=250000,
        budgets=[15,250,2000],global_recall=result['recall'].mean(axis=0).tolist(),
        owner_recall=local.mean(axis=0).tolist() if local is not None else None,
        zero_B15=float((result['recall'][:,0]==0).mean()),zero_B250=float((result['recall'][:,1]==0).mean()),
        cohorts=cohorts,arrays={p.name:bind(p) for p in out.glob('*.npy')},
        exhaustive_scalar_witnesses=witnesses,truth_panel=bind(ROOT/'data/legacy255k/manifest.json'),
        elapsed_seconds=time.monotonic()-start,source=bind(Path(__file__)),completed_utc=now()))
    print('SCORE',name,result['recall'].mean(axis=0).tolist(),'owner',None if local is None else local.mean(axis=0).tolist(),flush=True)


if __name__=='__main__':run(*sys.argv[1:])
