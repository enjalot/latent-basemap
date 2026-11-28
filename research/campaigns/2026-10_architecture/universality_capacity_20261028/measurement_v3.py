"""Heldout similarity alignment and inherited exact scorer qualification."""
from .common import *
from .jobs import spec,enqueue
import numpy as np
import sys,time

REG=ROOT/'registrations/U0-measurements-v3.json'


def similarity_fit(reference,candidate):
    x=np.asarray(reference,np.float64);y=np.asarray(candidate,np.float64)
    assert x.shape==y.shape and x.ndim==2
    xm=x.mean(0);ym=y.mean(0);xc=x-xm;yc=y-ym
    u,s,vt=np.linalg.svd(yc.T@xc);rotation=u@vt;den=float(np.sum(yc*yc));assert den>0
    return dict(reference_mean=xm,candidate_mean=ym,rotation=rotation,scale=float(s.sum()/den),reflection=bool(np.linalg.det(rotation)<0))


def alignment_check(reference,candidate,fit):
    x=np.asarray(reference,np.float64);y=np.asarray(candidate,np.float64)
    aligned=(y-fit['candidate_mean'])@fit['rotation']*fit['scale']+fit['reference_mean']
    radius=float(np.sqrt(np.mean(np.sum((x-x.mean(0))**2,axis=1))));assert radius>0
    raw=np.linalg.norm(y-x,axis=1)/radius;drift=np.linalg.norm(aligned-x,axis=1)/radius
    return dict(reference_rms_radius=radius,normalized_rms=float(np.sqrt(np.mean(drift**2))),
                normalized_drift=drift,native_normalized_drift=raw,reflection=fit['reflection'])


def register():
    from experiments.benchmark_20261019 import metrics,truth,map_rank_tree
    sources=[__file__,metrics.__file__,truth.__file__,map_rank_tree.__file__]
    immutable(REG,dict(status='registered',experiment_id='UC-U0-measurements-v3',source=bind(__file__),campaign=bind(ROOT/'campaign.json'),created_utc=now(),
        serialization_repair='v2completedallnumericalchecksbutusedaJSONdefaultadapterasarecursiveconverter;thealready-nativefloat/list/dictrecordisnowpassedtoimmutablewriterdirectly.',
        repair='The original fixture passed a two-column array to a vector-only bootstrap API; use one fixed column. Original failed attempt and cost retained. No measurement definition or gate changes.',
        question='Are normalized geometry and exact rank/tie measurements sensitive to real differences and invariant to declared similarity transforms?',
        fixtures=['heldouttranslationrotationuniformscale','reflectionflag','panel_size_normalization','random_and_permuted_maps','identicalmapneighbors','collisions_and_full_boundary_ties','spatial_tree_vs_exhaustive','family_paired_bootstrap'],
        source_arithmetic='Retain inheritedFP32source distance and exact complete ties; full productionGPUtruth gets its own scalar qualification. Map ranks use orderedFP64coordinate subtraction; allties fractional. Never use averaged tied ranks as thresholds.',
        forecast=dict(cpu_core_hours=.25,ram_gib=2,disk_gib=.01)))
    enqueue(spec('03-measurement-fixtures-v3',MODULE+'.measurement_v3',['run'],threads=2,memory=2,seconds=300,disk=.01,outputs=[ROOT/'reports/measurements-v3.json'],card='U0',experiment='UC-U0-measurements-v3',registration=REG,sources=sources,category='preparation'))


def run():
    from experiments.benchmark_20261019 import metrics,truth,map_rank_tree
    t=time.monotonic();r=read(REG);rng=np.random.default_rng(271028);records={}
    x=rng.normal(size=(2048,2));q=np.array([[.6,-.8],[.8,.6]]);y=3.7*x@q+np.array([9.,-3.])
    fit=similarity_fit(x[:1024],y[:1024]);check=alignment_check(x[1024:],y[1024:],fit)
    assert check['normalized_rms']<1e-12
    records['similarity_heldout_residual']=check['normalized_rms']
    reflected=x*np.array([-1.,1.]);f=similarity_fit(x[:1024],reflected[:1024]);assert f['reflection'];assert alignment_check(x[1024:],reflected[1024:],f)['normalized_rms']<1e-12
    bad=x[rng.permutation(len(x))];f=similarity_fit(x[:1024],bad[:1024]);badres=alignment_check(x[1024:],bad[1024:],f)['normalized_rms'];assert badres>.8
    records['permuted_normalized_rms']=badres
    noise=rng.normal(size=x.shape)*.2;distorted=x+noise;f=similarity_fit(x[:1024],distorted[:1024]);a=alignment_check(x[1024:],distorted[1024:],f)['normalized_rms']
    b=alignment_check(np.tile(x[1024:],(4,1)),np.tile(distorted[1024:],(4,1)),f)['normalized_rms'];assert abs(a-b)<1e-14
    records['panel_replication_invariance']=[a,b]
    # Repeated source and map positions exercise complete source/map boundary ties.
    source=np.tile(np.eye(4,dtype=np.float32),(8,1));ids=np.arange(len(source),dtype=np.int64);qs=source[:4];qids=ids[:4]
    tr=truth.build_truth(qs,source,qids,ids,'cosine',k=15,chunk_rows=7)
    maps=np.repeat(np.array([[0.,0.],[1.,0.],[0.,1.],[1.,1.]]),8,axis=0)
    qm=maps[:4]
    direct=metrics.score_exact(qm,maps,qids,ids,tr,budgets=[15,250,2000],scaled_fractions=(.0001,.001,.01),chunk_rows=7)
    ranks=map_rank_tree.exact_map_rank_tree(qm,maps,qids,ids,tr,dense_candidate_fraction=.5,dense_chunk_rows=7)
    fast=metrics.score_exact(qm,maps,qids,ids,tr,budgets=[15,250,2000],scaled_fractions=(.0001,.001,.01),rank_result=ranks,chunk_rows=7)
    for key in direct:
        if isinstance(direct[key],np.ndarray) and direct[key].dtype.kind in 'iufb' and key in fast:
            np.testing.assert_allclose(direct[key],fast[key],rtol=0,atol=0,equal_nan=True)
    records['exact_tree_and_ties']=True
    from scipy.spatial import cKDTree
    neighbors=cKDTree(x).query(x,k=16)[1][:,1:]
    assert np.array_equal(neighbors,cKDTree(x.copy()).query(x,k=16)[1][:,1:])
    groups=np.repeat(np.arange(32),4);v=rng.normal(size=(128,2));bootstrap=metrics.paired_query_bootstrap(v[:,0],v[:,0],n_boot=200,seed=4,groups=groups)
    records['family_bootstrap_identity_control']=bootstrap
    immutable(ROOT/'reports/measurements-v3.json',dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),records=records,elapsed_seconds=time.monotonic()-t,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
