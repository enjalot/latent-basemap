"""Frozen source-only features for supervised development routing."""
from .common import *
from .jobs import enqueue,spec
from . import composition_routing as parent,routing_pipeline as core,routing_centroids
import numpy as np
import sys
import time

REG=ROOT/'registrations/learned-router-source-features-v1.json'
OUT=ROOT/'data/learned-router-features/receipt.json'
NAMES=['log_kernel_mass','unit_centroid_cosine','log_population_fraction','mean_vector_dot']


def load(b):return np.load(checked(b),mmap_mode='r')


def register():
    c=next(v for v in read(parent.REG)['cases'] if v['key']=='support4m-ref4m')
    immutable(REG,dict(status='registered',source=bind(__file__),numerical_sources=parent.sources(),case=c,
        centroids=bind(routing_centroids.OUT),features=NAMES,kernel_floor=1e-12,
        query_role='dev_queries',source_only=True,
        scope='Reconstruct the inherited source-distance kernel without running its allocator. Replay selected kernel mass on every historical query. Add source centroid/population features; do not read any global source-neighbor labels or fresh queries.',registered_utc=now()))
    enqueue(spec('learned-router-source-features-v1',MODULE+'.router_features',['run'],threads=2,memory=8,
        seconds=900,disk=1.2,outputs=[OUT]),dependencies=[{**bind(REG),'status':'registered'}])


def run():
    from threadpoolctl import threadpool_limits
    threadpool_limits(1);start=time.monotonic();reg=read(REG)
    assert reg['source']==bind(__file__) and reg['numerical_sources']==parent.sources()
    c=reg['case'];cent=read(checked(reg['centroids']));assert cent['index']==c['native_index']
    _,fine=parent.old_index(c['native_index']);p=read(checked(read(checked(c['native_fit']))['partition']))
    owner=load(p['owner']);n=c['references'];train_owner=load(c['inputs']['training_owner']);anchors=load(c['inputs']['anchors'])
    weights=read(checked(c['source_weights']));w=load(weights['arrays']['weights']);diag=load(weights['arrays']['diagnostics'])
    np.testing.assert_array_equal(load(weights['query_ids']),load(p['ids'])[n:])
    before=read(checked(c['source_routes']))['arms']['distance_kernel'];mask=load(before['loaded_leaves']);expected=load(before['selected_score_mass'])
    nq=len(anchors);nf=len(fine['populations']);folder=OUT.parent;folder.mkdir(parents=True,exist_ok=True)
    kp=folder/'kernel.npy';fp=folder/'features.npy';assert not kp.exists() and not fp.exists()
    kernel=np.lib.format.open_memmap(kp,mode='w+',dtype=np.float64,shape=(nq,nf))
    features=np.lib.format.open_memmap(fp,mode='w+',dtype=np.float64,shape=(nq,nf,4));timing=np.empty(nq)
    for row in range(nq):
        tick=time.monotonic();a=anchors[row]
        p0,h,_=core.fine_core.source_context(fine,a,train_owner,fine['cell_owner'],fine['populations'])
        hist=core.prediction.anchor_histograms(fine,a,train_owner,fine['cell_owner'],fine['populations'])
        distribution,_=core.prediction.distributions(fine,hist,fine['anchor_degrees'][a],train_owner[a],p0,h,
            int(owner[n+row]),weight_state=(w[row],diag[row]))
        kernel[row]=distribution['distance_kernel'];timing[row]=time.monotonic()-tick
        observed=core.fine_core.parent.budget.canonical_utility(np.flatnonzero(mask[row]),kernel[row])
        assert observed==expected[row],(row,observed,expected[row])
    kernel.flush();features[:,:,0]=np.log(kernel+reg['kernel_floor'])
    cosine=load(cent['arrays']['development_cosine']);cohesion=load(cent['arrays']['mean_vector_norm'])
    assert cosine.shape==kernel.shape
    features[:,:,1]=cosine;features[:,:,2]=np.log(fine['populations']/n)[None,:]
    features[:,:,3]=cosine*cohesion[None,:];features.flush()
    assert np.isfinite(features).all()
    tp=folder/'kernel_prediction_seconds.npy';np.save(tp,timing)
    immutable(OUT,dict(status='complete',registration=bind(REG),source=bind(__file__),case=c['key'],
        index=c['native_index'],centroids=reg['centroids'],arrays=dict(kernel=bind(kp),features=bind(fp),kernel_prediction_seconds=bind(tp)),
        feature_names=NAMES,query_ids=c['inputs']['anchor_query_ids'],query_count=nq,cell_count=nf,
        all_historical_kernel_masses_replayed_bitwise=True,evaluation_truth_opened=False,fresh_primary_opened=False,reserve_opened=False,
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('Router source features complete',nq,nf,flush=True)


if __name__=='__main__':globals()[sys.argv[1]]()
