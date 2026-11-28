"""Independent bounded query line search on a frozen reference-only map."""
from .common import *
from .query_lines_core import improve
from .reference_queries import context
from experiments.openalex_windows_20261024.query_geometry_core import full_scores
from experiments.openalex_windows_20261024.scale_geometry import Rectangles
import multiprocessing as mp
import numpy as np
import time
import sys


def single_thread():
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)


def task(args):
    rows,points,positive,initial,center,radius,lower,upper=args
    start=time.monotonic();values=[];scores=[];counts=[]
    for i in range(len(rows)):
        v,s,c=improve(points,positive[i],initial[i],center[i],radius[i],lower[i],upper[i])
        values.append(v);scores.append(s);counts.append(c)
    return rows,np.asarray(values),np.asarray(scores),np.asarray(counts),time.monotonic()-start


def run(registration):
    start=time.monotonic();rp=Path(registration);reg=read(rp);name=reg['parent_name']
    _,_,fp,fit,p,world,anchors=context(name);assert bind(fp)==reg['parent_fit']
    q=read(reg['qualification']['path']);assert bind(reg['qualification']['path'])==reg['qualification']
    assert q['status']=='passed' and q['core']==bind(Path(__file__).with_name('query_lines_core.py'))
    prep_path=ROOT/'data/reference-only-queries'/name/'complete.json';prep=read(prep_path)
    assert prep['fit']==bind(fp)
    arrays={}
    for key in ['lower','upper','scale']:
        b=prep['arrays'][key];assert bind(b['path'])==b;arrays[key]=np.load(b['path'])
    def placement(method):
        p=ROOT/'placements'/name/method/'dev_queries.00000000-4096.json';r=read(p)
        assert r['fit']==bind(fp) and r['bitwise_independent_requests']
        b=r['coordinates'];assert bind(b['path'])==b;return np.load(b['path']),bind(p)
    initial,baseline_binding=placement('querygeometry_source15_r1');center,center_binding=placement('micro_source10')
    n=fit['reference_count'];owners=np.load(p['owner']['path']);qowner=owners[n:];owners=owners[:n]
    order=np.argsort(owners,kind='stable');counts=np.bincount(owners);begins=np.r_[0,np.cumsum(counts)[:-1]]
    tasks=[];before=np.empty(4096);witness_args=[]
    for cell in np.unique(qowner):
        qrows=np.flatnonzero(qowner==cell);refs=order[begins[cell]:begins[cell]+counts[cell]];points=np.asarray(world[refs])
        for begin in range(0,len(qrows),16):
            rows=qrows[begin:begin+16];args=(rows,points,np.asarray(world[anchors[rows]]),initial[rows],center[rows],
                arrays['scale'][rows],arrays['lower'][rows],arrays['upper'][rows]);tasks.append(args)
            for i,row in enumerate(rows):
                before[row]=full_scores(points,initial[row:row+1],np.asarray(world[anchors[row]]))[0]
                if row in [0,2048,4095]:witness_args.append((args,i))
    coords=np.empty((4096,2,2));proxy=np.empty((4096,2));proposal_count=np.empty(4096,np.int64);seen=np.zeros(4096,bool);costs=[]
    with mp.get_context('spawn').Pool(4,initializer=single_thread) as pool:
        for i,(rows,v,s,c,seconds) in enumerate(pool.imap_unordered(task,tasks,chunksize=1)):
            assert not seen[rows].any();seen[rows]=True;coords[rows]=v;proxy[rows]=s;proposal_count[rows]=c;costs.append(seconds)
            if i%64==0:print('QUERY LINE SEARCH',int(seen.sum()),4096,time.monotonic()-start,flush=True)
    assert seen.all() and (proxy[:,0]>=before).all() and (proxy[:,1]>=proxy[:,0]).all()
    for args,i in witness_args[::-1]:
        row=args[0][i];single=(np.array([row]),args[1],*[v[i:i+1] for v in args[2:]])
        result=task(single);np.testing.assert_array_equal(result[1][0],coords[row]);np.testing.assert_array_equal(result[2][0],proxy[row])
    assert bind(fit['coordinates']['path'])==fit['coordinates']
    for stage,method in enumerate(reg['query_methods']):
        result=coords[:,stage];audit=Rectangles(p).audit(initial,result)
        assert audit['finite'] and audit['ownership_violations']==audit['outside_original_bounds']==0
        out=ROOT/'placements'/name/method;out.mkdir(parents=True);path=out/'dev_queries.00000000-4096.npy';assert not path.exists();np.save(path,result)
        ap=out/'source-proxy.f64.npy';np.save(ap,np.c_[before,proxy[:,stage]])
        write(path.with_suffix('.json'),dict(status='complete',fit=bind(fp),coordinates=bind(path),method=method,
            query_interactions=False,all_evaluated_queries_fitted=False,shared_model_parameters_fitted=False,
            bitwise_independent_requests=True,independent_request_witnesses=[0,2048,4095],
            reference_coordinates_unchanged=True,containment=audit,baseline_placement=baseline_binding,trust_center=center_binding,
            directions_per_sweep=8,sweeps=stage+1,proposals_per_line_cap=32,source_proxy=bind(ap),
            source_proxy_before=float(before.mean()),source_proxy_after=float(proxy[:,stage].mean()),
            improved_queries=int((proxy[:,stage]>before).sum()),
            movement_over_trust_radius_quantiles=np.quantile(np.linalg.norm(result-center,axis=1)/arrays['scale'],[0,.5,.95,1]).tolist(),
            full_dense_before_and_after_replay_all_queries=True,selection_uses_global_evaluation_truth=False,
            qualification=reg['qualification'],registration=bind(rp),source=bind(Path(__file__)),
            core=bind(Path(__file__).with_name('query_lines_core.py')),worker_seconds=sum(costs),
            elapsed_seconds=time.monotonic()-start,timing_note='One run computes both checkpoints;reported elapsed and worker time include both sweeps.',completed_utc=now()))
    print('QUERY LINE SEARCH COMPLETE',before.mean(),proxy.mean(axis=0).tolist(),time.monotonic()-start,flush=True)


if __name__=='__main__':run(*sys.argv[1:])
