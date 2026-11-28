"""H31: a fixed local affine insertion function on the existing native atlas."""
from .common import *
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from . import local_support as teacher
from experiments.benchmark_20261019 import truth
import numpy as np
import sys,time,resource

REG=ROOT/'registrations/hierarchy-local-affine-v2.json'
QUAL=ROOT/'reports/hierarchy-local-affine-qualification-v2.json'
ENROLLED=ROOT/'audits/hierarchy-local-affine-enrollment-v2.json'
EXPERIMENT='UC-B2-H31-local-affine-v2'
MODELS=('bary','affine')
POPULATIONS=('1000000','4000000','4000000-fixed1000000')
RIDGE=.001
STAT_NAMES=('weight_l1','minimum_weight','maximum_weight','source_reconstruction_squared',
    'bary_source_reconstruction_squared','regularized_objective_ratio','relative_solve_residual',
    'outside_anchor_coordinate_box')
L1_BINS=np.array([0,1+1e-12,1.01,1.1,1.25,1.5,2,3,5,10,100,np.inf])


def directory(ds):return ROOT/'hierarchy'/ds/'local-affine-v2'


def registry():
    r=read(REG)
    for b in r['sources']:checked(b)
    return r


def bary_weights(distances):
    d=np.asarray(distances,np.float64)
    w=np.exp(-(d-d[:,:1])/np.maximum(d[:,-1]-d[:,0],1e-6)[:,None])
    return w/w.sum(1,keepdims=True)


class LocalAffineMap:
    def __init__(self,x,layout):
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
        import torch
        from basemap.run_controller import require_active_lease
        require_active_lease()
        torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        self.torch=torch
        self.x=torch.as_tensor(np.ascontiguousarray(x),device='cuda',dtype=torch.float64)
        self.z=torch.as_tensor(np.ascontiguousarray(layout),device='cuda',dtype=torch.float64)
        self.layout=np.asarray(layout,np.float64)
        self.eye=torch.eye(15,device='cuda',dtype=torch.float64)[None]
        self.ones=torch.ones((256,15,1),device='cuda',dtype=torch.float64)

    def __call__(self,q,nn,dd):
        t=self.torch
        q=np.asarray(q,np.float32);nn=np.asarray(nn,np.int64)
        assert nn.shape==(len(q),15) and np.asarray(dd).shape==nn.shape
        bw=bary_weights(dd)
        result=dict(bary=teacher.geometry.interpolation(self.layout,nn,dd),affine=np.empty((len(q),3),np.float32))
        statistics=np.empty((len(q),len(STAT_NAMES)),np.float64)
        weights=np.empty((len(q),15),np.float64)
        for begin in range(0,len(q),256):
            n=min(256,len(q)-begin)
            qp=np.zeros((256,q.shape[1]),np.float64);qp[:n]=q[begin:begin+n]
            ip=np.zeros((256,15),np.int64);ip[:n]=nn[begin:begin+n]
            bp=np.full((256,15),1/15,np.float64);bp[:n]=bw[begin:begin+n]
            difference=self.x[t.as_tensor(ip,device='cuda')]-t.as_tensor(qp,device='cuda')[:,None,:]
            gram=t.bmm(difference,difference.transpose(1,2))
            trace=t.diagonal(gram,dim1=1,dim2=2).sum(1)
            ridge=RIDGE*trace
            matrix=gram+t.where(trace>0,ridge,t.ones_like(trace))[:,None,None]*self.eye
            u=t.linalg.solve(matrix,self.ones)
            denominator=u.sum(1,keepdim=True)
            assert bool((denominator[:n]>0).all())
            w=(u/denominator).squeeze(2)
            y=self.z[t.as_tensor(ip,device='cuda')]
            placed=(w[:,:,None]*y).sum(1)
            baseline=t.as_tensor(bp,device='cuda')
            residual=(w[:,:,None]*difference).sum(1)
            bary_residual=(baseline[:,:,None]*difference).sum(1)
            error=residual.square().sum(1);bary_error=bary_residual.square().sum(1)
            obj=error+ridge*w.square().sum(1)
            bobj=bary_error+ridge*baseline.square().sum(1)
            ratio=t.where(bobj>0,obj/bobj,t.ones_like(obj))
            solve_residual=(t.bmm(matrix,u)-self.ones).abs().amax((1,2))
            scale=matrix.abs().sum(2).amax(1)*u.abs().amax((1,2))+1
            relative=solve_residual/scale
            outside=((placed<y.amin(1))|(placed>y.amax(1))).any(1).double()
            assert bool(t.isfinite(placed[:n]).all()) and bool(t.isfinite(w[:n]).all())
            assert float((w[:n].sum(1)-1).abs().max())<1e-12
            assert float(relative[:n].max())<1e-12
            assert bool((obj[:n]<=bobj[:n]+1e-10*(1+bobj[:n])).all())
            vals=t.stack([w.abs().sum(1),w.amin(1),w.amax(1),error,bary_error,ratio,relative,outside],1)
            result['affine'][begin:begin+n]=placed[:n].float().cpu().numpy()
            statistics[begin:begin+n]=vals[:n].cpu().numpy()
            weights[begin:begin+n]=w[:n].cpu().numpy()
        return result,statistics,weights


def cpu_oracle(q,x,layout,nn):
    result=[];weights=[]
    for point,near in zip(q,nn):
        delta=x[near].astype(np.float64)-point.astype(np.float64)
        gram=delta@delta.T;trace=np.trace(gram)
        if trace==0:w=np.full(15,1/15,np.float64)
        else:
            u=np.linalg.solve(gram+RIDGE*trace*np.eye(15),np.ones(15));w=u/u.sum()
        result.append(w@layout[near].astype(np.float64));weights.append(w)
    return np.asarray(result,np.float32),np.asarray(weights)


def qualify():
    start=time.monotonic();r=registry()
    for b in r['inherited_qualifications']:assert read(checked(b))['status']=='passed'
    rng=np.random.default_rng(301031);records=[]
    for dimension in (23,768):
        for kind in ('random','identical','rank_deficient'):
            x=rng.normal(size=(1024,dimension)).astype(np.float32)
            q=rng.normal(size=(65,dimension)).astype(np.float32)
            if kind=='identical':
                x[:]=0;q[:]=0;x[:,0]=1;q[:,0]=1
            if kind=='rank_deficient':
                x[:,1:]=0;q[:,1:]=0
            layout=rng.normal(size=(1024,3)).astype(np.float32)
            ids=rng.permutation(np.arange(1024,dtype=np.int64)*17+9)
            qi=np.arange(65,dtype=np.int64)+1000000
            nn,dd=teacher.fast.nearest(q,x,qi,ids)
            model=LocalAffineMap(x,layout);z,s,w=model(q,nn,dd)
            expected,ew=cpu_oracle(q,x,layout,nn)
            assert np.allclose(z['affine'],expected,atol=2e-6,rtol=2e-6)
            assert np.allclose(w,ew,atol=1e-10,rtol=1e-10)
            assert np.array_equal(z['bary'],teacher.geometry.interpolation(layout,nn,dd))
            for ix in (np.arange(64,-1,-1),np.array([0]),np.r_[32:64,0:32,0]):
                zz,ss,ww=model(q[ix],nn[ix],dd[ix])
                assert all(np.array_equal(zz[k],z[k][ix]) for k in MODELS)
                assert np.array_equal(ss,s[ix]) and np.array_equal(ww,w[ix])
            reloaded=LocalAffineMap(x.copy(),layout.copy());zz,ss,ww=reloaded(q,nn,dd)
            assert all(np.array_equal(zz[k],z[k]) for k in MODELS)
            assert np.array_equal(ss,s) and np.array_equal(ww,w)
            if kind=='identical':assert np.allclose(w,1/15,atol=1e-15,rtol=0)
            records.append(dict(dimension=dimension,kind=kind,cpu_oracle_max_weight_error=float(np.abs(w-ew).max()),
                cpu_coordinate_oracle_tolerance=2e-6,source_reconstruction_objective_no_worse_than_bary=True,
                exact_bary_control=True,singleton_reverse_duplicate_reload_exact=True))
            del model,reloaded
    import torch
    immutable(QUAL,dict(status='passed',registration=bind(REG),cases=records,ridge=RIDGE,torch_version=torch.__version__,numpy_version=np.__version__,
        scope='Canonical padded256FP64 solver qualification and exact unchanged barycentric control; no scientific outcomes.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def context(ds,load_source=False):
    r=registry();inp=r['inputs'][ds];out=directory(ds);out.mkdir(parents=True,exist_ok=True)
    pre=read(checked(inp['prepare']));state=np.load(checked(pre['state']));role=np.load(checked(pre['roles']))
    rp=np.load(checked(read(checked(inp['root_projection']))['arrays']))
    cohort=np.load(checked(read(checked(inp['cohort_projection']))['arrays']))
    q,pos,_=teacher.atlas.query_pack(ds,teacher.atlas.registry())
    assert np.array_equal(q['ids'][pos],role['query_ids'])
    if not load_source:return r,inp,out,pre,state,role,rp,cohort,q,pos
    source,support,x=teacher.native_support.support(ds)
    assert bind(source.role_path)==r['source_roles'][ds]
    assert teacher.atlas.sha_bytes(x)==pre['support_sha256'] and source.source_bindings==pre['source_bindings']
    layout=np.load(checked(inp['coordinates']))
    return r,inp,out,pre,state,role,rp,cohort,q,pos,source,support,x,layout


def unresolved(out,name,reason):
    immutable(out/name,dict(status='complete',scientific_status='unresolved',registration=bind(REG),reason=reason,completed_utc=now()))


def summary_start():
    return dict(rows=0,sum=np.zeros(len(STAT_NAMES)),minimum=np.full(len(STAT_NAMES),np.inf),
        maximum=np.full(len(STAT_NAMES),-np.inf),l1_histogram=np.zeros(len(L1_BINS)-1,np.int64),negative_weight_rows=0)


def summary_add(s,v):
    s['rows']+=len(v);s['sum']+=v.sum(0);s['minimum']=np.minimum(s['minimum'],v.min(0));s['maximum']=np.maximum(s['maximum'],v.max(0))
    s['l1_histogram']+=np.histogram(v[:,0],bins=L1_BINS)[0];s['negative_weight_rows']+=int(np.sum(v[:,1]<0))


def summary_export(s):
    return dict(rows=s['rows'],statistic_order=STAT_NAMES,mean=(s['sum']/s['rows']).tolist(),minimum=s['minimum'].tolist(),maximum=s['maximum'].tolist(),
        l1_histogram_edges=[float(v) if np.isfinite(v) else 'infinity' for v in L1_BINS],l1_histogram=s['l1_histogram'].tolist(),
        negative_weight_fraction=s['negative_weight_rows']/s['rows'],scope='Exact streaming counts/sums/extrema and fixed histogram; no estimated quantiles.')


def project_small(ds):
    start=time.monotonic();r=registry();out=directory(ds);out.mkdir(parents=True,exist_ok=True)
    if not QUAL.exists() or read(QUAL)['status']!='passed':unresolved(out,'small-attempt.json','Numerical qualification did not pass');return
    r,inp,out,pre,state,role,rp,cohort,q,pos,source,support,x,layout=context(ds,True)
    fn=LocalAffineMap(x,layout);qx=q['vectors'][pos];qi=role['query_ids'];qo=rp['query_owner']
    def request(v,ids,owner):
        nn,dd=teacher.base.local_search(x,v,support.ids,ids,state['training_owner'],owner)
        return fn(v,nn,dd)
    # Verify the exact inherited anchor neighborhood and teacher query snapshots.
    nn,dd=teacher.base.local_search(x,qx,support.ids,qi,state['training_owner'],qo)
    tz,_=teacher.kernel.place(layout,nn,dd,qo,state['negative_candidates'],r['kernel']['a'],r['kernel']['b'],0.)
    with np.load(checked(inp['teacher_arrays'])) as old:
        assert np.array_equal(tz,old['queries_dense'])
    z,stats,weights=fn(qx,nn,dd)
    for ix in (np.arange(31,-1,-1),np.array([0]),np.r_[32:64,0:32,0]):
        a,s,w=request(qx[ix],qi[ix],qo[ix])
        assert all(np.array_equal(a[k],z[k][ix]) for k in MODELS) and np.array_equal(s,stats[ix]) and np.array_equal(w,weights[ix])
    bulk=np.tile(np.arange(4096,5120),16);times=[]
    for _ in range(2):
        tick=time.monotonic();request(qx[bulk],qi[bulk],qo[bulk]);times.append(time.monotonic()-tick)
    oldio=read(checked(inp['teacher_projection']))['source_read_seconds']
    forecast=4*times[-1]*1000000/len(bulk)+2*oldio/4+90
    admitted=forecast<1200-(time.monotonic()-start)
    immutable(out/'small-cost.json',dict(status='admitted' if admitted else 'resource_limited',cold_seconds=times[0],warm_seconds=times[1],
        forecast_remaining_seconds=forecast,bound_seconds=1200,formula='4*warm16384bothfunctions*1M/16384+2*inherited4MsourceIO/4+90',created_utc=now()))
    if not admitted:source.close();unresolved(out,'small-attempt.json','Registered1Mconstruction cost gate');return
    ref=source.role('reference_clean',1000000);assert np.array_equal(ref.ids,role['reference_ids'][:1000000])
    arrays={'queries_'+k:v for k,v in z.items()};arrays.update(query_affine_statistics=stats,query_affine_weights=weights)
    arrays.update({'reference_'+k:np.empty((len(ref),3),np.float32) for k in MODELS})
    summary=summary_start();order=np.argsort(ref.rows,kind='stable');load_s=placement_s=0.;digest=hashlib.sha256()
    for begin in range(0,len(ref),20000):
        ix=order[begin:begin+20000];tick=time.monotonic();v=ref[ix];load_s+=time.monotonic()-tick;digest.update(ix.tobytes());digest.update(v.tobytes());tick=time.monotonic()
        got,s,_=request(v,ref.ids[ix],rp['reference_owner'][ix]);placement_s+=time.monotonic()-tick
        for k in MODELS:arrays['reference_'+k][ix]=got[k]
        summary_add(summary,s)
        if begin%200000==0:write(out/'small-live.json',dict(status='running',rows=begin+len(ix),elapsed_seconds=time.monotonic()-start,updated_utc=now()))
    ix=np.array([0,999999,4000,0]);got,_,_=request(ref[ix],ref.ids[ix],rp['reference_owner'][ix])
    assert all(np.array_equal(got[k],arrays['reference_'+k][ix]) for k in MODELS)
    sibling,_,_=request(qx,qi,qo^1)
    arrays.update({'queries_'+k+'_sibling':v for k,v in sibling.items()})
    path=out/'small-projection.npz';np.savez_compressed(path,**arrays)
    with np.load(path) as a:
        for k,v in arrays.items():assert np.array_equal(a[k],v)
    checked(inp['coordinates']);checked(pre['state'])
    immutable(out/'small-projection.json',dict(status='complete',registration=bind(REG),dataset=ds,arrays=bind(path),references=1000000,
        source_stream_sha256=digest.hexdigest(),reference_ids_sha256=truth.array_sha256(np.asarray(ref.ids,np.int64)),
        query_ids_sha256=truth.array_sha256(np.asarray(qi,np.int64)),teacher_query_coordinates_exact=True,
        singleton_reverse_duplicate_reload_exact=True,old_coordinate_arrival_invariance=True,
        reference_affine_statistics=summary_export(summary),source_read_seconds=load_s,placement_seconds=placement_s,
        source_pca_verified_rows=source.verified_rows,elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    immutable(out/'small-attempt.json',dict(status='complete',scientific_status='complete',registration=bind(REG),projection=bind(out/'small-projection.json'),completed_utc=now()))
    source.close()


def project_large(ds):
    from . import local_affine_evaluate_v2 as evaluation
    start=time.monotonic();r=registry();out=directory(ds);out.mkdir(parents=True,exist_ok=True)
    if not (out/'small-projection.json').exists():unresolved(out,'large-attempt.json','No valid1Mprefix after bounded attempt');return
    r,inp,out,pre,state,role,rp,cohort,q,pos,source,support,x,layout=context(ds,True)
    small=read(out/'small-projection.json');a=np.load(checked(small['arrays']));fn=LocalAffineMap(x,layout)
    ref=source.role('reference_clean',4000000);assert np.array_equal(ref.ids,role['reference_ids'])
    def request(v,ids,owner):
        nn,dd=teacher.base.local_search(x,v,support.ids,ids,state['training_owner'],owner)
        return fn(v,nn,dd)
    bulk=np.tile(np.arange(4096,5120),16);qx=q['vectors'][pos];qi=role['query_ids'];times=[]
    for _ in range(2):
        tick=time.monotonic();got,s,w=request(qx[bulk],qi[bulk],rp['query_owner'][bulk]);times.append(time.monotonic()-tick)
    assert all(np.array_equal(got[k],a['queries_'+k][bulk]) for k in MODELS)
    oldio=read(checked(inp['teacher_projection']))['source_read_seconds']
    forecast=4*times[-1]*3000000/len(bulk)+2*oldio*3/4+600
    admitted=forecast<2400-(time.monotonic()-start)
    immutable(out/'large-cost.json',dict(status='admitted' if admitted else 'resource_limited',cold_seconds=times[0],warm_seconds=times[1],
        forecast_remaining_seconds=forecast,bound_seconds=2400,formula='4*warm16384bothfunctions*3M/16384+2*inherited4MsourceIO*3/4+600dependentCPUscore reserve',created_utc=now()))
    if not admitted:source.close();unresolved(out,'large-attempt.json','Registered4Mcontinuation cost gate');return
    coords={k:np.empty((4000000,3),np.float32) for k in MODELS}
    for k in MODELS:coords[k][:1000000]=a['reference_'+k]
    suffix=np.arange(1000000,4000000);order=suffix[np.argsort(ref.rows[suffix],kind='stable')]
    summary=summary_start();load_s=placement_s=0.;digest=hashlib.sha256()
    for begin in range(0,len(order),20000):
        ix=order[begin:begin+20000];tick=time.monotonic();v=ref[ix];load_s+=time.monotonic()-tick;digest.update(ix.tobytes());digest.update(v.tobytes());tick=time.monotonic()
        got,s,_=request(v,ref.ids[ix],rp['reference_owner'][ix]);placement_s+=time.monotonic()-tick
        for k in MODELS:coords[k][ix]=got[k]
        summary_add(summary,s)
        if begin%200000==0:write(out/'large-live.json',dict(status='running',additional_rows=begin+len(ix),elapsed_seconds=time.monotonic()-start,updated_utc=now()))
    ix=np.array([0,999999,1000000,3999999,0]);got,_,_=request(ref[ix],ref.ids[ix],rp['reference_owner'][ix])
    assert all(np.array_equal(got[k],coords[k][ix]) and np.array_equal(coords[k][:1000000],a['reference_'+k]) for k in MODELS)
    manifest=out/'large-projection.json'
    immutable(manifest,dict(status='complete',registration=bind(REG),dataset=ds,references=4000000,
        exact_prefix=bind(out/'small-projection.json'),coordinate_hashes={k:teacher.atlas.sha_bytes(v) for k,v in coords.items()},
        full_coordinates_retained=False,storage_scope='4Marrays ordinary bounded RAM only. Exact1Mprefix and allquery coordinates remain in explicit smallprojection. No missing path is aliased or described as preserved.',
        source_suffix_stream_sha256=digest.hexdigest(),suffix_affine_statistics=summary_export(summary),
        exact_prefix_and_boundary_request_replay=True,source_read_seconds=load_s,placement_seconds=placement_s,
        source_pca_verified_rows=source.verified_rows,elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    done=[]
    for pop in ('4000000','4000000-fixed1000000'):
        for model in MODELS:
            done.append(evaluation.score_arrays(ds,pop,model,a['queries_'+model],coords[model],bind(manifest),2400,start))
    immutable(out/'large-attempt.json',dict(status='complete',scientific_status='complete' if all(done) else 'partial',
        registration=bind(REG),projection=bind(manifest),full_gpu_lease_includes_dependent_cpu_scoring=True,
        reason=None if all(done) else 'One or more registered scoring gates remained resource limited',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()));source.close()


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
