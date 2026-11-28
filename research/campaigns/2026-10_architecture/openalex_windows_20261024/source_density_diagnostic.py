"""Post-fit exposed-panel calibration check; never consumed by an optimizer."""
from .common import *
import numpy as np
import sys
from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
from experiments.tile_zoom_round2_20261022.score import load_ids,select_truth


def run(panel):
    reg=read(ROOT/'registrations/round49-v1.json')
    dp=ROOT/'data/source-density'/reg['names'][panel]/'complete.json';density=read(dp)
    fit=read(density['parent_fit']['path']);part=read(fit['partition']['path']);n=fit['reference_count']
    ids=np.load(part['ids']['path']);qi=load_ids('openalex-denseon','dev_queries')
    ri=load_ids('openalex-denseon',fit['reference_role'])
    np.testing.assert_array_equal(ids[:n],ri);np.testing.assert_array_equal(ids[n:],qi)
    positive=np.empty((4096,15),np.int64);seen=np.zeros(4096,bool)
    graph=read(density['source_graph']['path'])
    for binding in graph['files']:
        a=np.load(binding['path']);rows=a['rows'];take=np.flatnonzero(rows>=n)
        if not len(take):continue
        query=rows[take]-n;assert not seen[query].any();seen[query]=True
        positive[query]=ids[rows[a['indices'][take,1:16]]]
    assert seen.all()
    tp=(PRIOR/'truth/openalex-denseon'/panel).resolve();review=read(tp/'review.json')
    assert review['status']=='passed' and review['metadata']==bind(tp/'truth.json')
    metadata,raw=_load_truth_panel(tp);truth=select_truth(metadata,raw,np.arange(4096),qi)
    observed=np.zeros((4096,15))
    for row in range(4096):
        a,b=truth['offsets'][row:row+2];target={int(k):float(v) for k,v in zip(truth['ids'][a:b],truth['weights'][a:b])}
        observed[row]=[target.get(int(i),0.) for i in positive[row]]
    probability=np.load(density['weights']['path'],mmap_mode='r')[n:]
    bins=[]
    for lo,hi in zip(np.arange(0,1,.1),np.arange(.1,1.01,.1)):
        mask=(probability>=lo)&(probability<hi if hi<.999 else probability<=1)
        if mask.any():bins.append(dict(lower=float(lo),upper=float(hi),edges=int(mask.sum()),predicted=float(probability[mask].mean()),observed=float(observed[mask].mean())))
    out=ROOT/'reports'/f'round49-source-membership-{panel}.json'
    assert not out.exists()
    write(out,dict(status='complete',panel=panel,queries=4096,condition='Exposed post-fit diagnostic, not used for fitting or tuning.',
        mean_predicted_positive_mass=float(probability.sum(axis=1).mean()),mean_exact_captured_global15_mass=float(observed.sum(axis=1).mean()),
        expected_weight_square_error=float(np.mean((probability-observed)**2)),uniform_weight_square_error=float(np.mean((1-observed)**2)),
        bins=bins,source_density=bind(dp),truth=bind(tp/'truth.json'),source=bind(Path(__file__)),completed_utc=now()))
    print('SOURCE MEMBERSHIP DIAGNOSTIC',panel,float(probability.mean()),float(observed.mean()),flush=True)


if __name__=='__main__':run(*sys.argv[1:])
