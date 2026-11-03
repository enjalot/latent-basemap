"""CPU density-cost pilot: exhaustive streaming truth and neural inference."""
from .common import *
from .jobs import spec,enqueue
from . import sources
import numpy as np
import sys,time

REG=ROOT/'registrations/U6-cpu-density-cost-v1.json'


def merge_nearest(old_d,old_i,d,ids,k=15):
    d=np.asarray(d);good=np.isfinite(d)
    if good.sum()>k:
        cutoff=np.partition(d[good],k-1)[k-1]
        good &= d<=min(cutoff,float(old_d.max()) if len(old_d)>=k else np.inf)
    dd=np.r_[old_d,d[good]];ii=np.r_[old_i,np.asarray(ids)[good]]
    if len(dd)>=k:
        cutoff=np.partition(dd,k-1)[k-1];keep=dd<=cutoff;dd,ii=dd[keep],ii[keep]
    return dd,ii


def finish(states,query_ids,reference_count,k=15):
    offsets=[0];ids=[];weights=[];cutoffs=[]
    for d,i in states:
        assert len(d)>=k and np.isfinite(d).all();cutoff=float(d.max());strict=d<cutoff;tie=d==cutoff
        assert strict.sum()<k and tie.sum()>0
        w=np.ones(len(d),np.float64);w[tie]=(k-strict.sum())/tie.sum();assert abs(w.sum()-k)<1e-10
        order=np.argsort(i,kind='stable');ids.append(i[order]);weights.append(w[order]);cutoffs.append(cutoff);offsets.append(offsets[-1]+len(d))
    return dict(offsets=np.asarray(offsets,np.int64),ids=np.concatenate(ids),weights=np.concatenate(weights),
        cutoff=np.asarray(cutoffs,np.float64),query_ids=np.asarray(query_ids,np.int64),reference_count=int(reference_count),k=k)


def stream_truth(q,qi,blocks,reference_count,*,witness_count=4):
    q=np.asarray(q,np.float64);qi=np.asarray(qi,np.int64);qn=np.linalg.norm(q,axis=1)
    assert np.all(qn>0)
    states=[(np.empty(0,np.float64),np.empty(0,np.int64)) for _ in q]
    witness_rows=np.unique(np.linspace(0,len(q)-1,min(witness_count,len(q))).astype(np.int64))
    witness=[(np.empty(0,np.float64),np.empty(0,np.int64)) for _ in witness_rows]
    seen=0;read_seconds=0.;math_seconds=0.;iterator=iter(blocks)
    while True:
        t=time.monotonic()
        try:ids,x=next(iterator)
        except StopIteration:break
        read_seconds+=time.monotonic()-t;t=time.monotonic();x=np.asarray(x,np.float64);ids=np.asarray(ids,np.int64)
        rn=np.linalg.norm(x,axis=1);assert np.all(rn>0) and np.isfinite(x).all()
        distance=1-np.clip((q@x.T)/(qn[:,None]*rn[None,:]),-1,1)
        for row in range(len(q)):
            distance[row,ids==qi[row]]=np.inf
            states[row]=merge_nearest(*states[row],distance[row],ids)
        for local,row in enumerate(witness_rows):
            d=1-np.clip(np.sum(x*q[row],axis=1,dtype=np.float64)/(qn[row]*rn),-1,1);d[ids==qi[row]]=np.inf
            witness[local]=merge_nearest(*witness[local],d,ids)
        seen+=len(x);math_seconds+=time.monotonic()-t
    assert seen==reference_count
    result=finish(states,qi,reference_count);wr=finish(witness,qi[witness_rows],reference_count)
    for j,row in enumerate(witness_rows):
        a,b=result['offsets'][row:row+2];c,d=wr['offsets'][j:j+2]
        assert np.array_equal(result['ids'][a:b],wr['ids'][c:d]),'FP64 GEMM differs from independent full-role rowwise witness IDs'
        assert np.array_equal(result['weights'][a:b],wr['weights'][c:d]),'FP64 witness boundary mass differs'
    return result,dict(read_seconds=read_seconds,math_seconds=math_seconds,rows=seen,
        full_reference_scalar_witness_rows=witness_rows.tolist(),witness_ids_weights_exact=True,
        max_witness_cutoff_difference=float(np.max(np.abs(result['cutoff'][witness_rows]-wr['cutoff']))))


def fixture():
    # Large exact tie groups spanning streamed chunks and a self exclusion.
    x=np.tile(np.eye(4,dtype=np.float32),(8,1));ids=np.arange(len(x),dtype=np.int64);q=x[:4];qi=ids[:4]
    def blocks():
        for a in range(0,len(x),7):yield ids[a:a+7],x[a:a+7]
    tr,w=stream_truth(q,qi,blocks(),len(x))
    for row in range(len(q)):
        d=1-np.sum(x.astype(np.float64)*q[row].astype(np.float64),axis=1);d[ids==qi[row]]=np.inf
        cutoff=np.partition(d,14)[14];keep=d<=cutoff;truth_ids=ids[keep]
        a,b=tr['offsets'][row:row+2];assert np.array_equal(tr['ids'][a:b],truth_ids)
        strict=d[keep]<cutoff;mass=np.ones(keep.sum());mass[~strict]=(15-strict.sum())/(~strict).sum()
        assert np.array_equal(tr['weights'][a:b],mass)
    return dict(complete_cross_chunk_ties=True,self_exclusion=True,scalar_witnesses=w)


def register():
    immutable(REG,dict(status='registered',experiment_id='UC-U6-cpu-density-cost-v1',created_utc=now(),
        campaign=bind(ROOT/'campaign.json'),source=bind(__file__),reader=bind(sources.__file__),
        question='Can CPU truth and projection run independently of long GPU training and make a largest-corpus density comparison affordable within36hours?',
        calibration='First256 frozen calibration queries, first1M clean references per space. No dev or confirmation outcomes used to choose the execution method. Time source/PCA reads, exhaustive truth, and warm FP32 CPU model inference for the three registered widths.',
        arithmetic='Prospective distinct source-truth backend: exhaustive CPU FP64 dot/norm cosine on the same qualified FP32 source vectors, retaining complete exact FP64 cutoff ties. Four independent rowwise full-reference witnesses must match IDs and fractional masses. This is not silently interchangeable with the primary CUDA FP32 truth; a later overlap comparison must quantify differences before combined interpretation.',
        calibration_model='Seed271028 random ResidualBottleneckMLP prototypes; no fit, no quality result. Forward timing on all16384 calibration vectors, warm-up then3 repeats. Exact plan parameter counts asserted.',
        forecast=dict(each_wall_bound_hours=1,each_cpu_threads=8,each_host_gib=16,each_disk_gib=.01),
        admission_rule='No larger scan automatically admitted. Use measured source/math/inference rates, declared arithmetic and remaining time/CPU/disk to forecast each larger job; preserve closeout reserves.'))
    for ds in ['openalex','monet']:
        enqueue(spec('08-density-cost-'+ds,MODULE+'.density_cpu',['calibrate',ds],threads=8,memory=16,seconds=3600,disk=.01,
            outputs=[ROOT/'reports'/f'cpu-density-cost-{ds}-v1.json'],card='U6',experiment='UC-U6-cpu-density-cost-v1',registration=REG,
            sources=[__file__,sources.__file__,REPO/'basemap/pumap/parametric_umap/models/mlp.py']),
            [dict(path=str(ROOT/'reports'/f'reader-{ds}-v1.json'),status='complete')])


def calibrate(ds):
    t=time.monotonic();r=read(REG);checked(r['source']);checked(r['reader']);control=fixture()
    from threadpoolctl import threadpool_limits
    import torch
    from basemap.pumap.parametric_umap.models.mlp import ResidualBottleneckMLP
    torch.set_num_threads(8);torch.manual_seed(271028)
    source=sources.Source(ds);cal=source.role('calibration');x=cal.materialize();role=source.role('reference_clean',1000000)
    order=np.argsort(role.rows,kind='stable')
    def blocks():
        for begin in range(0,len(role),20000):
            pos=order[begin:begin+20000];yield role.ids[pos],role[pos]
    with threadpool_limits(limits=8):
        tr,timing=stream_truth(x[:256],cal.ids[:256],blocks(),len(role))
        inference={}
        for width,expected in [(1024,3545346),(2048,12595714),(4096,47211522)]:
            model=ResidualBottleneckMLP(768,width,2,num_layers=3,neck_fraction=.75).eval();assert sum(v.numel() for v in model.parameters())==expected
            xx=torch.from_numpy(x);times=[]
            with torch.inference_mode():
                model(xx[:4096])
                for _ in range(3):
                    a=time.perf_counter()
                    for begin in range(0,len(xx),4096):model(xx[begin:begin+4096])
                    times.append(time.perf_counter()-a)
            inference[str(width)]=dict(rows=len(xx),threads=8,parameters=expected,repetition_seconds=times,median_rows_per_second=float(len(xx)/np.median(times)))
            del model
    path=ROOT/'data'/ds/'cpu-density-calibration-truth-v1.npz';np.savez_compressed(path,**tr)
    immutable(ROOT/'reports'/f'cpu-density-cost-{ds}-v1.json',dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),dataset=ds,
        roles=bind(source.role_path),calibration_queries=256,reference_rows=len(role),truth=bind(path),fixture=control,source_truth_timing=timing,
        cpu_inference=inference,source_pca_verified_rows=source.verified_rows,elapsed_seconds=time.monotonic()-t,completed_utc=now()))
    source.close()


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
