"""Exact within-window source15 retention for jointly fitted development queries."""
from .common import *
import numpy as np
import sys
import time
from experiments.benchmark_20261019.review_development_reports import bootstrap


def run(panel,tag,parent,candidate):
    start=time.monotonic();fp=ROOT/'fits'/parent/'fit.json';fit=read(fp)
    cp=ROOT/'fits'/candidate/'fit.json';other=read(cp)
    assert fit['partition']==other['partition'] and fit['reference_count']==other['reference_count']
    n=fit['reference_count'];g=read(fit['local_graph']['path'])
    worlds=[np.load(z['coordinates']['path'],mmap_mode='r') for z in [fit,other]]
    recalls=np.empty((4096,2));seen=np.zeros(4096,bool)
    for b in g['files']:
        assert bind(b['path'])==b
        a=np.load(b['path']);rows=a['rows'];q=np.flatnonzero(rows>=n)
        if not len(q):continue
        assert not seen[rows[q]-n].any();seen[rows[q]-n]=True
        for arm,world in enumerate(worlds):
            local=np.asarray(world[rows],np.float64)
            for i in q:
                distance=np.zeros(len(rows))
                for j in range(local.shape[1]):
                    difference=local[:,j]-local[i,j];distance+=difference*difference
                distance[i]=np.inf
                boundary=np.partition(distance,14)[14]
                strict=int((distance<boundary).sum());ties=int((distance==boundary).sum())
                assert strict<15 and ties>=15-strict
                positive=distance[a['indices'][i,1:16]]
                credit=(positive<boundary).astype(float)+(positive==boundary)*(15-strict)/ties
                recalls[rows[i]-n,arm]=credit.sum()/15
    assert seen.all();delta=recalls[:,1]-recalls[:,0]
    path=ROOT/'reports'/f'{tag}-joint-source-probe.npy';assert not path.exists();np.save(path,recalls)
    write(ROOT/'reports'/f'{tag}-joint-source-probe.json',dict(status='complete',panel=panel,queries=4096,
        condition='All queries already fitted. Exact within-owner source15 diagnostic, not global benchmark truth and not unseen insertion.',
        parent=bind(fp),candidate=bind(cp),source_graph=fit['local_graph'],recalls=bind(path),
        mean_parent=float(recalls[:,0].mean()),mean_candidate=float(recalls[:,1].mean()),difference=float(delta.mean()),
        ci95=bootstrap(delta,np.arange(4096)).tolist(),fractional_cutoff_ties=True,global_truth_not_read=True,
        source=bind(Path(__file__)),elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('JOINT SOURCE PROBE',panel,recalls.mean(axis=0),flush=True)


if __name__=='__main__':run(*sys.argv[1:])
