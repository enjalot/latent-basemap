"""H51: immutable resident source-neighbor state for the same window maps."""
import time
ENTRY_TIME=time.monotonic()
from .common import *
from . import tapered_root_bulk as parent
from .reference_identity_cache import clone
from experiments.universality_capacity_20261028 import sources
import numpy as np
import torch
import resource
import sys
from experiments.benchmark_20261019.truth_gpu import _cuda_distance
from basemap.run_controller import require_active_lease

REG=ROOT/'registrations/hierarchy-resident-windows-v1.json'
QUAL=ROOT/'reports/hierarchy-resident-windows-qualification-v1.json'
ENROLLED=ROOT/'audits/hierarchy-resident-windows-enrollment-v1.json'
EXPERIMENT='UC-B2-H51-resident-windows-v1'
MODES=('uncached','root_resident','all_resident')


def directory(ds):return ROOT/'hierarchy'/ds/'resident-windows-v1'


def registry():
    r=read(REG)
    for b in r['sources']:checked(b)
    return r


class ResidentNearest:
    def __init__(self,r,ri):
        require_active_lease();torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        r,ri=np.asarray(r,np.float32),np.asarray(ri,np.int64)
        assert len(np.unique(ri))==len(ri) and len(r)>15
        self.order=np.argsort(ri,kind='stable')
        self.ref=torch.as_tensor(np.ascontiguousarray(r[self.order]),device='cuda')
        self.ids=torch.as_tensor(np.ascontiguousarray(ri[self.order]),device='cuda')
        self.norm=torch.linalg.vector_norm(self.ref,dim=1).clamp_min(1e-30)
        self.width=r.shape[1]

    @property
    def payload_bytes(self):return sum(x.numel()*x.element_size() for x in (self.ref,self.ids,self.norm))

    def __call__(self,q,qi):
        require_active_lease();q,qi=np.asarray(q,np.float32),np.asarray(qi,np.int64)
        ref,ids,norm,order=self.ref,self.ids,self.norm,self.order;k=15
        assert q.shape[1]==self.width
        padded=torch.zeros((256,q.shape[1]),device='cuda',dtype=torch.float32)
        output=np.empty((len(q),k),np.int32);distances=np.empty((len(q),k),np.float32)
        for begin in range(0,len(q),256):
            n=min(256,len(q)-begin)
            padded.zero_();padded[:n]=torch.as_tensor(q[begin:begin+n],device='cuda')
            qnorm=torch.linalg.vector_norm(padded,dim=1).clamp_min(1e-30)
            d=_cuda_distance(torch,padded,ref,'cosine',qnorm,norm)[:n]
            d.masked_fill_(torch.as_tensor(qi[begin:begin+n],device='cuda')[:,None]==ids[None,:],torch.inf)
            values,selected=torch.topk(d,k,dim=1,largest=False,sorted=True)
            cutoff=values[:,-1];assert bool(torch.isfinite(cutoff).all())
            ties=(d==cutoff[:,None]).sum(1);needed=(values==cutoff[:,None]).sum(1)
            ambiguous=torch.nonzero(ties>needed).flatten().cpu().tolist()
            for row in ambiguous:
                strict=selected[row][values[row]<cutoff[row]]
                boundary=torch.nonzero(d[row]==cutoff[row]).flatten()
                selected[row]=torch.cat((strict,boundary[:k-len(strict)]))
            selected=torch.sort(selected,dim=1).values
            local=torch.argsort(torch.gather(d,1,selected),dim=1,stable=True)
            selected=torch.gather(selected,1,local);ds=torch.gather(d,1,selected)
            assert bool(torch.isfinite(ds).all())
            output[begin:begin+n]=order[selected.cpu().numpy()]
            distances[begin:begin+n]=ds.cpu().numpy()
        return output,distances


class Context:
    def __init__(self,ds):
        started=time.monotonic();self.r,self.inp,self.pre,self.states,self.role,self.source,self.support,self.x,self.layouts,self.old,self.oldroot=clone(parent.old.load,registry=registry)(ds)
        self.x.flags.writeable=False
        tick=time.monotonic();before=torch.cuda.memory_allocated();self.root=ResidentNearest(self.x[:65536],self.support.ids[:65536]);root_done=time.monotonic()
        self.local={};self.rows={}
        for n in (16,64):
            self.local[n]={};self.rows[n]={};owner=self.states[n]['training_owner']
            for label in range(n):
                rows=np.flatnonzero(owner==label);self.rows[n][label]=rows
                self.local[n][label]=ResidentNearest(np.ascontiguousarray(self.x[rows]),np.asarray(self.support.ids)[rows])
            assert sum(len(x) for x in self.rows[n].values())==len(self.x)
        torch.cuda.synchronize();self.setup=dict(root_cache_seconds=root_done-tick,local_caches_seconds=time.monotonic()-root_done,
            root_gpu_payload_bytes=self.root.payload_bytes,all_gpu_payload_bytes=self.root.payload_bytes+sum(c.payload_bytes for maps in self.local.values() for c in maps.values()),
            cache_cuda_allocation_delta_bytes=torch.cuda.memory_allocated()-before,context_load_and_cache_seconds=time.monotonic()-started,
            scope='Both16/64 layouts and all their lookup states resident; payload is source/ID/norm tensors, not complete process/encoder/PCA/model memory.')

    def request(self,v,ids,mode,windows=(16,64),taper=False):
        assert mode in MODES;tick=time.monotonic();p=parent.PARENT
        nn,dd=(p.fast.nearest(v,self.x[:65536],ids,self.support.ids[:65536]) if mode=='uncached' else self.root(v,ids))
        original=p.geometry.interpolation(self.states[16]['root_training'][:65536],nn,dd)
        z,w,fallback=parent.cutoff.interpolate(self.states[16]['root_training'][:65536],nn,dd,taper)
        if not taper:assert np.array_equal(z,original)
        rootdone=time.monotonic();owners={n:(p.spatial.route(z,self.states[n],4 if n==16 else 6)-n).astype(np.uint8) for n in windows}
        if len(windows)==2:assert np.array_equal(owners[64]//4,owners[16])
        routed=time.monotonic();result=dict(root=z,old_root=original,fallback=fallback)
        for n in windows:
            result['owner_'+str(n)]=owners[n]
            if mode=='all_resident':
                qo=owners[n];nn=np.empty((len(v),15),np.int32);dd=np.empty((len(v),15),np.float32);filled=np.zeros(len(v),bool)
                for label in np.unique(qo):
                    ix=np.flatnonzero(qo==label);a,b=self.local[n][int(label)](np.ascontiguousarray(v[ix]),np.asarray(ids)[ix]);nn[ix],dd[ix]=self.rows[n][int(label)][a],b;filled[ix]=True
                assert filled.all()
            else:nn,dd=parent.native.fine.local_search(self.x,v,self.support.ids,ids,self.states[n]['training_owner'],owners[n])
            result['local_'+str(n)],_=p.kernel.place(self.layouts[n],nn,dd,owners[n],self.states[n]['negative_candidates'],self.r['kernel']['a'],self.r['kernel']['b'],0.)
        end=time.monotonic()
        return result,dict(root_lookup_and_interpolation_seconds=rootdone-tick,routing_seconds=routed-rootdone,local_insertion_seconds=end-routed,request_compute_seconds=end-tick)


def qualify():
    registry();rng=np.random.default_rng(301051);records=[]
    for kind in ('random','duplicate_groups','all_tied'):
        r=rng.normal(size=(257,768)).astype(np.float32);ri=rng.permutation(np.arange(257,dtype=np.int64)+1000)
        if kind=='duplicate_groups':r=np.repeat(r[:9],32,axis=0)[:257]
        if kind=='all_tied':r[:]=r[0]
        q=r[:65].copy();qi=ri[:65].copy();cache=ResidentNearest(r,ri);expected=parent.PARENT.fast.nearest(q,r,qi,ri)
        for ix in (np.arange(65),np.arange(64,-1,-1),np.array([0]),np.r_[4:12,4]):
            actual=cache(q[ix],qi[ix]);assert all(np.array_equal(a,b[ix]) for a,b in zip(actual,expected))
        records.append(dict(case=kind,nearest_ids_and_distances_bitwise_exact=True,self_exclusion_and_cutoff_ties=True,singleton_reverse_duplicate_exact=True))
    immutable(QUAL,dict(status='passed',registration=bind(REG),fixtures=records,reference_payload_immutable_between_calls=True,scope='Reference sorting/upload/norm moved to context construction; same query padding,FP32distance and tie operators.',completed_utc=now()))


def verify(ds):
    started=time.monotonic();registry();out=directory(ds);out.mkdir(parents=True,exist_ok=True)
    if not QUAL.exists() or read(QUAL)['status']!='passed':
        immutable(out/'verification.json',dict(status='complete',scientific_status='unresolved',registration=bind(REG),reason='Resident-neighbor qualification did not pass',completed_utc=now()));return
    ctx=Context(ds)
    new=dict(np.load(checked(read(checked(ctx.inp['tapered_projection']))['arrays'])));q,pos,_=parent.PARENT.atlas.query_pack(ds,parent.PARENT.atlas.registry());qx=q['vectors'][pos];qi=ctx.role['query_ids']
    def check(value,ix,query,taper):
        prefix='queries_' if query else 'reference_'
        root=new[prefix+'root'][ix] if taper else ctx.oldroot[prefix+'global'][ix]
        assert np.array_equal(value['root'],root) and np.array_equal(value['old_root'],ctx.oldroot[prefix+'global'][ix])
        for n in (16,64):
            local=new[prefix+f'local_{n}'][ix] if taper else ctx.old[n][prefix+'dense'][ix]
            owner=new[prefix+f'owner_{n}'][ix] if taper else ctx.states[n]['query_owner' if query else 'reference_owner'][ix]
            assert np.array_equal(value[f'local_{n}'],local) and np.array_equal(value[f'owner_{n}'],owner)
        if taper:assert np.array_equal(value['fallback'],new[prefix+'fallback'][ix])
    ctx.request(qx[4096:4128],qi[4096:4128],'all_resident')
    reference=ctx.source.role('reference_clean',1000000);assert np.array_equal(reference.ids,ctx.role['reference_ids'][:1000000]);order=np.argsort(reference.rows,kind='stable');timings=[]
    for offset in (0,480000,980000):
        ix=order[offset:offset+20000];tick=time.monotonic();x=reference[ix];loaded=time.monotonic();start=loaded
        for mode in ('root_resident','all_resident'):
            for taper in (False,True):value,_=ctx.request(x,reference.ids[ix],mode,taper=taper);check(value,ix,False,taper)
        timings.append(dict(offset=offset,source_seconds=loaded-tick,four_requests_seconds=time.monotonic()-start))
    inherited_io=read(checked(ctx.inp['tapered_projection']))['source_read_seconds']
    forecast=4*max(x['four_requests_seconds'] for x in timings)/20000*1005120+2*max(inherited_io,max(x['source_seconds'] for x in timings)/20000*1000000)+120
    remaining=1500-(time.monotonic()-started)
    immutable(out/'verification-cost.json',dict(status='admitted' if forecast<remaining else 'resource_limited',registration=bind(REG),timings=timings,forecast_seconds=forecast,remaining_seconds=remaining,bound_seconds=1500,created_utc=now()))
    if forecast>=remaining:
        immutable(out/'verification.json',dict(status='complete',scientific_status='unresolved',registration=bind(REG),reason='Registered full identity-verification cost gate',completed_utc=now()));ctx.source.close();return
    for mode in MODES:
        for taper in (False,True):
            full,_=ctx.request(qx,qi,mode,taper=taper);check(full,np.arange(len(qi)),True,taper)
            for ix in (np.arange(4127,4095,-1),np.array([4096]),np.r_[4096:4128,4096]):
                value,_=ctx.request(qx[ix],qi[ix],mode,taper=taper)
                for k in full:assert np.array_equal(value[k],full[k][ix])
    source_seconds=compute_seconds=0.
    for begin in range(0,1000000,20000):
        ix=order[begin:begin+20000];tick=time.monotonic();x=reference[ix];loaded=time.monotonic();source_seconds+=loaded-tick
        for mode in ('root_resident','all_resident'):
            for taper in (False,True):value,_=ctx.request(x,reference.ids[ix],mode,taper=taper);check(value,ix,False,taper)
        compute_seconds+=time.monotonic()-loaded
        if begin%200000==0:write(out/'verification-live.json',dict(status='running',completed_rows=begin+len(ix),source_seconds=source_seconds,compute_seconds=compute_seconds,updated_utc=now()))
    immutable(out/'verification.json',dict(status='complete',scientific_status='complete',registration=bind(REG),dataset=ds,reference_rows=1000000,query_rows=len(qi),query_modes=list(MODES),reference_execution_modes=['root_resident','all_resident'],uncached_reference_control='Exact retained canonical coordinates',root_versions=['original','tapered'],
        all_original_and_tapered_query_reference_coordinates_owners_bitwise_exact=True,singleton_reverse_duplicate_exact=True,source_pca_verified_rows=ctx.source.verified_rows,
        original_quality_profiles_inherited=True,new_reference_coordinate_cache=False,cache_setup=ctx.setup,source_seconds=source_seconds,compute_seconds=compute_seconds,
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,elapsed_seconds=time.monotonic()-started,completed_utc=now()));ctx.source.close()


def performance(ds):
    out=directory(ds);registry()
    if not (out/'verification.json').exists() or read(out/'verification.json')['scientific_status']!='complete':
        immutable(out/'performance.json',dict(status='complete',scientific_status='unresolved',registration=bind(REG),reason='No complete full coordinate identity proof',completed_utc=now()));return
    ctx=Context(ds);q,pos,_=parent.PARENT.atlas.query_pack(ds,parent.PARENT.atlas.registry());pos=pos[4096:];ids,rows=q['ids'][pos],q['source_rows'][pos];expected_vectors=q['vectors'][pos]
    def request(mode,n,which):
        which=np.asarray(which,np.int64);tick=time.monotonic();v=sources.Role(ctx.source,'H51_calibration_arrivals',rows[which],ids[which]).materialize();loaded=time.monotonic()
        assert np.array_equal(v,expected_vectors[which])
        z,t=ctx.request(v,ids[which],mode,(n,),False);end=time.monotonic()
        assert np.array_equal(z['root'],ctx.oldroot['queries_global'][4096+which]) and np.array_equal(z[f'local_{n}'],ctx.old[n]['queries_dense'][4096+which])
        return z,dict(t,rows=len(which),source_fetch_pca_normalization_seconds=loaded-tick,complete_request_seconds=end-tick)
    _,cold=request('all_resident',16,[0]);ready=time.monotonic()-ENTRY_TIME;records=[]
    orders=[MODES,tuple(reversed(MODES)),('root_resident','uncached','all_resident')]
    for n in (16,64):
        for count in (1,32,256,1024):
            obs={mode:[] for mode in MODES}
            for order in orders:
                for mode in order:_,v=request(mode,n,np.arange(count));obs[mode].append(v)
            for mode,values in obs.items():records.append(dict(windows=n,mode=mode,rows=count,raw=values,summary={k:dict(median=float(np.median([v[k] for v in values])),minimum=min(v[k] for v in values),maximum=max(v[k] for v in values)) for k in values[0] if k.endswith('_seconds')}))
    immutable(out/'performance.json',dict(status='complete',scientific_status='complete',registration=bind(REG),dataset=ds,root_version='original',cold=dict(module_entry_to_first_point_seconds=ready,request=cold,mode='all_resident',windows=16),
        cache_setup=ctx.setup,warm=records,orders=[list(x) for x in orders],all_timed_coordinates_exact=True,source_pca_verified_rows=ctx.source.verified_rows,
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        scope='Original fixed map, source/PCA plus root/routing/local placement. Both layouts and all caches resident in this prototype, including during uncached control timings. Three predeclared ordered observations on one host; no production tails or isolated causal speed ratio. Encoder/index/render/network excluded.',
        elapsed_seconds=time.monotonic()-ENTRY_TIME,completed_utc=now()));ctx.source.close()


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
