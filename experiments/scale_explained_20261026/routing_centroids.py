"""Source-space fine-cell centroids for a development-only router study."""
from .common import *
from .jobs import enqueue,spec
from . import composition_routing
import numpy as np
import sys
import time

REG=ROOT/'registrations/routing-source-centroids-v1.json'
OUT=ROOT/'data/routing-source-centroids/receipt.json'


def load(b):return np.load(checked(b),mmap_mode='r')


def register():
    from experiments.openalex_scale48_20261024 import public_source
    c=next(v for v in read(composition_routing.REG)['cases'] if v['key']=='support4m-ref4m')
    immutable(REG,dict(status='registered',source=bind(__file__),source_reader=bind(public_source.__file__),
        fit=c['native_fit'],index=c['native_index'],input_bindings=c['inputs'],
        scope='Source-only reference feature construction and development query features. No global-neighbor evaluation truth, fresh-primary query vectors or reserve vectors are read.',
        purpose='Test whether semantic cell summaries can improve the deployable source-mass prediction within the matched-cost oracle headroom. This cache does not train or select a router.',
        recipe='Read the exact4M reference source rows in increasing physical order, normalize each vector in FP32 as in the original source reader, accumulate cell sums in FP64 with stable cell grouping inside fixed8192-row chunks. Save normalized centroids, mean-vector norms and counts. Fixed64-row padded FP64 GEMM provides independent development query cosine features.',
        qualifications='Counts must match every frozen fine-cell population. Three complete cell means recomputed directly must agree within1e-12. Three query features replay alone and reversed bitwise under the fixed batch rule; explicit FP64 component sums validate representative cells.',
        timing='Record reference construction, batched development feature generation, and warmed independent query features. This is extra router preparation/request cost, not free information.',registered_utc=now()))
    enqueue(spec('routing-source-centroids-v1',MODULE+'.routing_centroids',['run'],threads=4,memory=20,
        seconds=1800,disk=.5,outputs=[OUT]),dependencies=[{**bind(REG),'status':'registered'}])


def run():
    from threadpoolctl import threadpool_limits
    from experiments.openalex_scale48_20261024 import public_source
    threadpool_limits(4);start=time.monotonic();reg=read(REG)
    assert reg['source']==bind(__file__) and reg['source_reader']==bind(public_source.__file__)
    index=read(checked(reg['index']));fit=read(checked(reg['fit']));p=read(checked(fit['partition']))
    n=fit['reference_count'];assert n==4000000
    cell=load(index['arrays']['reference_cell']);counts=load(index['arrays']['populations']);nf=len(counts)
    assert len(cell)==n and (counts>0).all();np.testing.assert_array_equal(np.bincount(cell,minlength=nf),counts)
    source=public_source.Source('openalex-denseon');rows,ids,_,_=source.arrays('proj_8m')
    np.testing.assert_array_equal(ids[:n],load(p['ids'])[:n])
    np.testing.assert_array_equal(ids[:n],load(reg['input_bindings']['reference_anchor_ids'])[:n])
    physical=np.argsort(rows[:n],kind='stable');sums=np.zeros((nf,source.store.shape[1]),np.float64);seen=np.zeros(nf,np.int64)
    for first in range(0,n,8192):
        positions=physical[first:first+8192];x=source.vectors('proj_8m',positions,normalize=True)
        labels=cell[positions];order=np.argsort(labels,kind='stable');labels=labels[order]
        starts=np.r_[0,np.flatnonzero(labels[1:]!=labels[:-1])+1];groups=labels[starts]
        sums[groups]+=np.add.reduceat(x[order].astype(np.float64),starts,axis=0)
        seen[groups]+=np.diff(np.r_[starts,len(labels)])
        if first and first%1048576==0:print('Centroid reference rows',first,flush=True)
    np.testing.assert_array_equal(seen,counts);means=sums/counts[:,None]
    witnesses=np.unique([0,nf//2,nf-1]);audit=[]
    for label in witnesses:
        x=source.vectors('proj_8m',np.flatnonzero(cell==label),normalize=True).astype(np.float64)
        expected=x.mean(0);np.testing.assert_allclose(expected,means[label],rtol=0,atol=1e-12)
        audit.append(dict(cell=int(label),count=len(x),maximum_component_error=float(abs(expected-means[label]).max())))
    cohesion=np.linalg.norm(means,axis=1);assert (cohesion>0).all() and np.isfinite(cohesion).all()
    centers=means/cohesion[:,None];construction=time.monotonic()-start
    q=source.vectors('dev_queries',normalize=True).astype(np.float64);source.close()
    def feature(x):
        assert 0<len(x)<=64
        padded=np.ascontiguousarray(x[np.minimum(np.arange(64),len(x)-1)])
        return (padded@centers.T)[:len(x)].copy()
    tick=time.monotonic();features=np.empty((len(q),nf))
    for first in range(0,len(q),64):features[first:first+64]=feature(q[first:first+64])
    feature_seconds=time.monotonic()-tick;warm=[]
    for rows in [np.array([0]),np.array([2048]),np.array([4095]),np.array([4095,2048,0])]:
        tick=time.monotonic();v=feature(q[rows]);seconds=time.monotonic()-tick
        np.testing.assert_array_equal(v,features[rows]);warm.append(dict(rows=rows.tolist(),seconds=seconds))
        for i,row in enumerate(rows):
            direct=np.sum(q[row]*centers[witnesses],axis=1)
            np.testing.assert_allclose(direct,v[i,witnesses],atol=2e-14,rtol=0)
    arrays=composition_routing.save_arrays(OUT.parent,dict(centroids=centers,mean_vector_norm=cohesion,
        counts=counts,development_cosine=features))
    immutable(OUT,dict(status='complete',registration=bind(REG),fit=reg['fit'],index=reg['index'],arrays=arrays,
        reference_count=n,cell_count=nf,development_query_count=len(q),cell_mean_witnesses=audit,
        independent_queries_bitwise=True,reference_construction_seconds=construction,
        development_feature_seconds=feature_seconds,warm_feature_requests=warm,
        evaluation_truth_opened=False,fresh_primary_vectors_opened=False,reserve_opened=False,
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('Source centroid features qualified and complete',flush=True)


if __name__=='__main__':globals()[sys.argv[1]]()
