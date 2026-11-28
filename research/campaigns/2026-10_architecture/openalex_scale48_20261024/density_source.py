"""Shared source-only density radii; maps cannot influence eligibility."""
from .common import *
from .public_source import Source,ReferenceView
from experiments.metrics.density_v3 import draw_anchor_pool,high_d_radii
import numpy as np
import sys
import time


def run(dataset,role,count):
    start=time.monotonic();n=int(count);source=Source(dataset);view=ReferenceView(source,role,n)
    reg=ROOT/'registrations/density-metric-contract-v1.json';r=read(reg)
    ids=draw_anchor_pool(n,r['n_anchors'],r['seed'],r['pool_factor'])
    out=ROOT/'data/density'/dataset/f'{role}-prefix{n}';out.mkdir(parents=True)
    def progress(done,total):
        write(out/'progress.json',dict(done=done,total=total,elapsed_seconds=time.monotonic()-start,updated_utc=now()))
    hd=high_d_radii(view,ids,k=15,corpus_chunk=100000,anchor_tile=256,threads=8,progress=progress)
    # Independent full-substrate component-distance witnesses. Source radii
    # never use the cancellation-prone sqrt(2-2*dot) approximation.
    witnesses=[]
    for i in [0,len(ids)//2,len(ids)-1]:
        q=view[np.array([ids[i]])][0];best=np.full(15,np.inf,np.float64)
        for begin in range(0,n,32768):
            end=min(begin+32768,n);x=view[slice(begin,end)]
            diff=x-q;d2=np.einsum('ij,ij->i',diff,diff,dtype=np.float32)
            if begin<=ids[i]<end:d2[ids[i]-begin]=np.inf
            d=np.sqrt(d2.astype(np.float64));best=np.sort(np.r_[best,np.partition(d,14)[:15]])[:15]
        error=abs(best.mean()-hd[i]);assert error<2e-6,(ids[i],error)
        witnesses.append(dict(anchor=int(ids[i]),mean_radius=float(best.mean()),abs_error=float(error)))
    np.save(out/'anchor_pool.i64.npy',ids);np.save(out/'source_radius.f64.npy',hd)
    source.close()
    write(out/'complete.json',dict(status='complete',dataset=dataset,role=role,reference_count=n,
        ids=bind(out/'anchor_pool.i64.npy'),radii=bind(out/'source_radius.f64.npy'),role_manifest=source.record['role_manifest'],
        registration=bind(reg),quantiles=np.quantile(hd,[0,.001,.01,.05,.5,.95,.99,1]).tolist(),smallest_values=np.sort(hd)[:32].tolist(),
        source_only_exclusions={str(e):int((hd<=e).sum()) for e in r['sensitivity_eps']},
        full_source_component_distance_witnesses=witnesses,source=bind(Path(__file__)),
        core=bind(REPO/'experiments/metrics/density_v3.py'),elapsed_seconds=time.monotonic()-start,completed_utc=now()))


if __name__=='__main__':run(*sys.argv[1:])
