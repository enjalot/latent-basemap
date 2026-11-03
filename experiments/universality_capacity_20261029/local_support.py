"""H20: fitted support and anchor density behind the same sixteen windows."""
from .common import *
from . import finer_atlas as base,native_support,window_population_four_million as parent
from experiments.universality_capacity_20261028 import sources
from experiments.benchmark_20261019 import truth
import numpy as np
import sys,time

REG=ROOT/'registrations/hierarchy-local-support-v1.json'
QUAL=ROOT/'reports/hierarchy-local-support-qualification-v1.json'
ENROLLED=ROOT/'audits/hierarchy-local-support-enrollment-v1.json'
EXPERIMENT='UC-B2-H20-local-support-v1'
SMALL,LARGE,REFERENCES=65536,262144,4000000
VARIANTS=('fixed','dense')
MODELS=tuple(f'd{d}_{v}' for d in (2,3) for v in VARIANTS)
POPULATIONS=parent.POPULATIONS
atlas,geometry,spatial,fast,kernel,arrival=base.atlas,base.geometry,base.spatial,base.fast,base.kernel,base.arrival


def directory(ds):return ROOT/'hierarchy'/ds/'local-support-v1'
def registry():
    r=read(REG)
    for b in r['sources']:checked(b)
    return r


def source_state(ds):
    r=registry();out=directory(ds);pre=read(out/'prepare.json');state=np.load(checked(pre['state']))
    source,support,x=native_support.support(ds);assert atlas.sha_bytes(x)==pre['support_sha256'];assert source.source_bindings==pre['source_bindings']
    return r,out,pre,state,source,support,x


def place(x,ids,layout,owner,q,qi,qo,candidates,r):
    nn,dd=base.local_search(x,q,ids,qi,owner,qo)
    return kernel.place(layout,nn,dd,qo,candidates,r['kernel']['a'],r['kernel']['b'],0.)


def qualify():
    r=registry();assert read(checked(r['inherited_qualification']['scoring']))['status']=='passed';assert read(checked(r['inherited_qualification']['search']))['status']=='passed'
    rng=np.random.default_rng(301020);old=16*160;n=old*2;x=rng.normal(size=(n,23)).astype(np.float32);x[old:old+16]=x[:16];x/=np.linalg.norm(x,axis=1,keepdims=True)
    ids=rng.permutation(np.arange(n,dtype=np.int64)*19+3);owner=np.tile(np.repeat(np.arange(16),160),2);rows=np.arange(16)*160;qx=x[rows];qi=ids[rows];qo=owner[rows]
    candidates=np.stack([np.flatnonzero(owner[:old]==i)[:143] for i in range(16)]);checks=[]
    for count in (old,n):
        nn,dd=base.local_search(x[:count],qx,ids[:count],qi,owner[:count],qo)
        other,dist=base.local_search(x[:count],qx,ids[:count],qi,owner[:count],qo,geometry.nearest)
        assert np.array_equal(nn,other) and np.array_equal(dd,dist)
        for dim in (2,3):
            layout=rng.normal(size=(count,dim)).astype(np.float32);z,s=place(x[:count],ids[:count],layout,owner[:count],qx,qi,qo,candidates,r)
            ix=np.r_[15:0:-1,0,4];zz,ss=place(x[:count],ids[:count],layout,owner[:count],qx[ix],qi[ix],qo[ix],candidates,r)
            assert np.array_equal(zz,z[ix]) and np.array_equal(ss,s[ix]);zz,ss=place(x[:count],ids[:count],layout,owner[:count],qx[:1],qi[:1],qo[:1],candidates,r)
            assert np.array_equal(zz,z[:1]) and np.array_equal(ss,s[:1]);checks.append(dict(support_rows=count,dimension=dim,all16owners=True,fullsort_parity=True,reverse_duplicate_singleton_exact=True))
    immutable(QUAL,dict(status='passed',registration=bind(REG),checks=checks,scope='Synthetic implementation qualification; no development outcome or scientific replication.',completed_utc=now()))


def prepare(ds):
    start=time.monotonic();r=registry();assert read(QUAL)['status']=='passed';out=directory(ds);out.mkdir(parents=True,exist_ok=True);inp=r['inputs'][ds]
    source,support,x=native_support.support(ds);oldprep=read(checked(inp['support_prepare']));assert atlas.sha_bytes(x)==oldprep['support_sha256'];assert source.source_bindings==oldprep['source_bindings']
    oldroles=np.load(checked(oldprep['roles']));assert np.array_equal(oldroles['training_ids'],support.ids) and np.array_equal(oldroles['training_rows'],support.rows)
    root=np.load(checked(read(checked(inp['global_fit']))['coordinates']));router=np.load(checked(read(checked(inp['overview_prepare']))['router']));pr=np.load(checked(read(checked(inp['root_projection']))['arrays']));role=np.load(checked(read(checked(inp['roles_prepare']))['roles']))
    components=np.load(PREV/'data'/ds/'components.u32.npy',mmap_mode='r');families=components[support.rows];ref=source.role('reference_clean',REFERENCES);rf=components[ref.rows]
    q,pos,_=atlas.query_pack(ds,atlas.registry());assert np.array_equal(role['query_ids'],q['ids'][pos]) and np.array_equal(role['reference_ids'],ref.ids)
    assert not np.intersect1d(families,rf).size and not np.intersect1d(families,q['families'][pos]).size and not np.intersect1d(rf,q['families'][pos]).size
    count=16384;times=[]
    for repeat in range(2):
        t=time.monotonic();nn,dd=fast.nearest(x[SMALL:SMALL+count],x[:SMALL],support.ids[SMALL:SMALL+count],support.ids[:SMALL]);z=geometry.interpolation(root,nn,dd);times.append(time.monotonic()-t)
        if repeat:assert np.array_equal(z,previous)
        previous=z
    forecast=4*times[-1]*(LARGE-SMALL)/count+120;bound=r['prepare_seconds']
    immutable(out/'prepare-cost.json',dict(status='admitted' if forecast<bound-(time.monotonic()-start) else 'resource_limited',warm_seconds=times[-1],cold_seconds=times[0],forecast_remaining_seconds=forecast,bound_seconds=bound,formula='4*warm16384training-root-placement*(262144-65536)/16384+120; source/support read already charged',created_utc=now()));assert forecast<bound-(time.monotonic()-start)
    root_all=np.empty((LARGE,2),np.float32);root_all[:SMALL]=root
    for begin in range(SMALL,LARGE,20000):
        nn,dd=fast.nearest(x[begin:begin+20000],x[:SMALL],support.ids[begin:begin+20000],support.ids[:SMALL]);root_all[begin:begin+20000]=geometry.interpolation(root,nn,dd)
    ix=np.r_[SMALL+31:SMALL-1:-1,LARGE-1,SMALL];nn,dd=fast.nearest(x[ix],x[:SMALL],support.ids[ix],support.ids[:SMALL]);assert np.array_equal(geometry.interpolation(root,nn,dd),root_all[ix])
    owner=(spatial.route(root_all,router,4)-16).astype(np.uint8);assert np.array_equal(owner[:SMALL],router['training_owner']);assert np.array_equal(root_all[:SMALL],root)
    assert np.array_equal(spatial.route(pr['queries_global'],router,4)-16,pr['query_owner']) and np.array_equal(spatial.route(pr['reference_global'],router,4)-16,pr['reference_owner'])
    candidates=np.stack([np.random.default_rng(301020+i).permutation(np.flatnonzero(owner[:SMALL]==i))[:143] for i in range(16)])
    assert candidates.shape==(16,143) and np.bincount(owner,minlength=16).min()>143
    path=out/'state.npz';np.savez_compressed(path,**{k:router[k] for k in ('axes','cuts','lower','upper','span','counts')},root_training=root_all,training_owner=owner,training_ids=support.ids,negative_candidates=candidates)
    immutable(out/'prepare.json',dict(status='complete',registration=bind(REG),dataset=ds,state=bind(path),roles=read(checked(inp['roles_prepare']))['roles'],support_sha256=atlas.sha_bytes(x),source_bindings=source.source_bindings,source_pca_verified_rows=source.verified_rows,
        training_leaf_counts=np.bincount(owner,minlength=16).tolist(),old_training_leaf_counts=np.bincount(owner[:SMALL],minlength=16).tolist(),old_training_coordinates_and_owners_exact=True,root_and_query_reference_owners_inherited_exact=True,source_family_disjointness=True,added_training_root_coordinates_independent_exact=True,
        scope='One reserved nested262144 support; fixed native2D root/16owner windows. Old65536 fitted-root rows remain exact; added rows use frozen old-root insertion. No map refit on reference/query arrivals.',elapsed_seconds=time.monotonic()-start,completed_utc=now()));source.close()


def graphs(ds):
    start=time.monotonic();r,out,pre,state,source,support,x=source_state(ds);owner=state['training_owner'];labels=sorted(range(16),key=lambda i:(-int(np.sum(owner==i)),i));pilot=labels[0];rows=np.flatnonzero(owner==pilot);times=[]
    for repeat in range(2):
        t=time.monotonic();a,b=fast.nearest(x[rows],x[rows],support.ids[rows],support.ids[rows]);times.append(time.monotonic()-t)
        if repeat:assert np.array_equal(a,pa) and np.array_equal(b,pb)
        pa,pb=a,b
    forecast=4*times[-1]*16+120;bound=r['graph_seconds'];immutable(out/'graph-cost.json',dict(status='admitted' if forecast<bound-(time.monotonic()-start) else 'resource_limited',largest_training_leaf=int(pilot),rows=len(rows),cold_seconds=times[0],warm_seconds=times[-1],forecast_remaining_seconds=forecast,bound_seconds=bound,formula='4*warm largest-leaf exact graph time*16+120; training-only cost witness',created_utc=now()));assert forecast<bound-(time.monotonic()-start)
    nn=np.empty((LARGE,15),np.int32);dd=np.empty((LARGE,15),np.float32);records=[]
    for label in labels:
        rows=np.flatnonzero(owner==label)
        if label!=pilot:a,b=fast.nearest(x[rows],x[rows],support.ids[rows],support.ids[rows])
        witness=geometry.check_search(x[rows],x[rows],support.ids[rows],support.ids[rows],a,b,witnesses=2);nn[rows],dd[rows]=rows[a],b;records.append(dict(owner=int(label),witness=witness))
    path=out/'graphs.npz';np.savez_compressed(path,indices=nn,distances=dd)
    immutable(out/'graphs.json',dict(status='complete',registration=bind(REG),graphs=bind(path),preparation=bind(out/'prepare.json'),witnesses=records,scope='Exact source15 within existing16 windows on262144 support; shared by2D/3D, no new relationships.',elapsed_seconds=time.monotonic()-start,completed_utc=now()));source.close()


def fit(ds,dim):
    from threadpoolctl import threadpool_limits
    from . import hierarchy_fit,hierarchy_detail_fit
    dim=int(dim);r=registry();out=directory(ds)
    if not (out/'graphs.json').exists():immutable(out/f'fit-d{dim}-attempt.json',dict(status='complete',scientific_status='unresolved',registration=bind(REG),reason='No valid graph after bounded attempt',completed_utc=now()));return
    start=time.monotonic();r,out,pre,state,source,support,x=source_state(ds);owner=state['training_owner'];g=np.load(checked(read(out/'graphs.json')['graphs']));z=np.empty((LARGE,dim),np.float32);cells=[]
    for label in range(16):
        rows=np.flatnonzero(owner==label);nn=g['indices'][rows];assert np.all(owner[nn]==label);inverse=np.full(LARGE,-1,np.int32);inverse[rows]=np.arange(len(rows));local=inverse[nn];assert (local>=0).all();folder=out/'fits'/f'd{dim}'/str(label)
        with threadpool_limits(limits=2):coords,record=(hierarchy_fit if dim==2 else hierarchy_detail_fit).fit_layout(x[rows],local,g['distances'][rows],folder)
        z[rows]=coords;cells.append(dict(owner=label,fit=bind(folder/'fit.json')));write(out/f'fit-d{dim}-live.json',dict(status='running',completed_charts=len(cells),updated_utc=now()))
    path=out/f'coordinates-d{dim}.npy';np.save(path,z)
    immutable(out/f'fit-d{dim}.json',dict(status='complete',registration=bind(REG),coordinates=bind(path),cells=cells,graph=bind(out/'graphs.json'),preparation=bind(out/'prepare.json'),unique_training_support=LARGE,dimensions=dim,
        work_scope='Pinned200epochs/seed42/full-leaf-negative-pool recipe. Support changes graph, negative pool, fuzzy work, coordinate scale and optimization. Not equal compute or pure capacity.',elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    immutable(out/f'fit-d{dim}-attempt.json',dict(status='complete',scientific_status='complete',registration=bind(REG),fit=bind(out/f'fit-d{dim}.json'),completed_utc=now()));source.close()


def project(ds,dim):
    start=time.monotonic();dim=int(dim);r=registry();out=directory(ds)
    if not (out/f'fit-d{dim}.json').exists():immutable(out/f'projection-d{dim}-attempt.json',dict(status='complete',scientific_status='unresolved',registration=bind(REG),reason='This dimension has no valid fit; other dimension independent',completed_utc=now()));return
    r,out,pre,state,source,support,x=source_state(ds);role=np.load(checked(pre['roles']));qi=role['query_ids'];ref=source.role('reference_clean',REFERENCES);assert np.array_equal(ref.ids,role['reference_ids'])
    q,pos,_=atlas.query_pack(ds,atlas.registry());qx=q['vectors'][pos];assert np.array_equal(q['ids'][pos],qi);rp=np.load(checked(read(checked(r['inputs'][ds]['root_projection']))['arrays']));qo,ro=rp['query_owner'],rp['reference_owner'];owner=state['training_owner'];layout=np.load(checked(read(out/f'fit-d{dim}.json')['coordinates']));before=atlas.sha_bytes(layout)
    def request(v,ids,labels):
        result={}
        for variant,count in (('fixed',SMALL),('dense',LARGE)):result[variant],result[variant+'_stats']=place(x[:count],support.ids[:count],layout[:count],owner[:count],v,ids,labels,state['negative_candidates'],r)
        return result
    bulk=np.tile(np.arange(4096,5120),16);times=[]
    for repeat in range(2):
        t=time.monotonic();a=request(qx[bulk],qi[bulk],qo[bulk]);times.append(time.monotonic()-t)
        if repeat:
            for k in a:assert np.array_equal(a[k],previous[k])
        previous=a
    load=read(checked(r['inputs'][ds]['root_projection']))['source_read_seconds'];forecast=4*times[-1]*(REFERENCES+len(qi))/len(bulk)+2*load+180;bound=r['projection_seconds']
    immutable(out/f'projection-d{dim}-cost.json',dict(status='admitted' if forecast<bound-(time.monotonic()-start) else 'resource_limited',warm_seconds=times[-1],cold_seconds=times[0],inherited4m_source_read_seconds=load,forecast_remaining_seconds=forecast,bound_seconds=bound,formula='4*warm16384both-variant placement*(4M+5120)/16384+2*inherited4Msource read+180',created_utc=now()));assert forecast<bound-(time.monotonic()-start)
    values=request(qx,qi,qo);arrays={'queries_'+k:v for k,v in values.items()}
    for ix in (np.arange(31,-1,-1),np.array([0]),np.r_[32:64,0:32,0]):
        v=request(qx[ix],qi[ix],qo[ix])
        for k in v:assert np.array_equal(v[k],values[k][ix])
    arrays.update({'reference_'+v:np.empty((REFERENCES,dim),np.float32) for v in VARIANTS});stats={v:np.empty((REFERENCES,9),np.float64) for v in VARIANTS};order=np.argsort(ref.rows,kind='stable');load_s=placement_s=0.;digest=hashlib.sha256()
    for begin in range(0,REFERENCES,20000):
        ix=order[begin:begin+20000];tick=time.monotonic();v=ref[ix];load_s+=time.monotonic()-tick;digest.update(ix.tobytes());digest.update(v.tobytes());tick=time.monotonic();z=request(v,ref.ids[ix],ro[ix]);placement_s+=time.monotonic()-tick
        for k in VARIANTS:arrays['reference_'+k][ix]=z[k];stats[k][ix]=z[k+'_stats']
        if begin%200000==0:write(out/f'projection-d{dim}-live.json',dict(status='running',rows_completed=begin+len(ix),source_read_seconds=load_s,placement_seconds=placement_s,updated_utc=now()))
    ix=np.array([0,999999,1000000,REFERENCES-1,0]);z=request(ref[ix],ref.ids[ix],ro[ix])
    for k in VARIANTS:assert np.array_equal(z[k],arrays['reference_'+k][ix])
    root=state['root_training'][:SMALL];root=root if dim==2 else np.c_[root,np.zeros(SMALL,np.float32)];_,transforms=geometry.align_charts(layout[:SMALL],root,owner[:SMALL]);sibling=request(qx,qi,qo^1)
    for k in VARIANTS:
        arrays['queries_'+k+'_aligned']=base.apply_transform(values[k],qo,transforms);arrays['queries_'+k+'_sibling_aligned']=base.apply_transform(sibling[k],qo^1,transforms)
    arrays.update({'alignment_'+k:v for k,v in transforms.items()});assert before==atlas.sha_bytes(layout);path=out/f'projection-d{dim}.npz';np.savez_compressed(path,**arrays)
    with np.load(path) as loaded:
        for k,v in arrays.items():assert np.array_equal(loaded[k],v)
    immutable(out/f'projection-d{dim}.json',dict(status='complete',registration=bind(REG),dataset=ds,dimensions=dim,arrays=bind(path),fit=bind(out/f'fit-d{dim}.json'),preparation=bind(out/'prepare.json'),reference_ids_sha256=truth.array_sha256(np.asarray(ref.ids,np.int64)),query_ids_sha256=truth.array_sha256(np.asarray(qi,np.int64)),source_stream_sha256=digest.hexdigest(),source_read_seconds=load_s,placement_seconds=placement_s,source_pca_verified_rows=source.verified_rows,
        singleton_reverse_mixed_duplicate_exact=True,saved_reload_exact=True,unchanged_frozen_fit=True,alignment_support='Common original65536 training rows only for both old/new chart gauges.',optimizer_statistics={k:dict(queries=arrival.statistics(values[k+'_stats']),references=arrival.statistics(stats[k])) for k in VARIANTS},
        scope='Two attraction cells from same new geometry: original65536 anchors versus all262144. Same inherited root, routing, reference/query coordinates in overview and candidate windows. No reference-arrival refit.',elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    immutable(out/f'projection-d{dim}-attempt.json',dict(status='complete',scientific_status='complete',registration=bind(REG),projection=bind(out/f'projection-d{dim}.json'),completed_utc=now()));source.close()


def dispatch(action,*args):
    from . import local_support_evaluate as evaluation
    getattr(evaluation,action)(*args)

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
