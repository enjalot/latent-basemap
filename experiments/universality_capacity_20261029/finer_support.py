"""H24 draft: support-by-partition intervention with two new native 3D fits."""
from .common import *
from . import finer_atlas as fine,local_support as coarse
from .reference_identity_cache import clone
from experiments.universality_capacity_20261028 import sources
from experiments.benchmark_20261019 import truth
import numpy as np
import sys,time

REG=ROOT/'registrations/hierarchy-finer-support-v1.json'
QUAL=ROOT/'reports/hierarchy-finer-support-qualification-v1.json'
ENROLLED=ROOT/'audits/hierarchy-finer-support-enrollment-v1.json'
EXPERIMENT='UC-B2-H24-finer-support-v1'
SMALL,LARGE,REFERENCES=65536,262144,4000000
VARIANTS=('fixed','dense')
POPULATIONS=('1000000','4000000','4000000-fixed1000000')
atlas,geometry,spatial,fast,kernel,arrival=fine.atlas,fine.geometry,fine.spatial,fine.fast,fine.kernel,fine.arrival


def directory(ds):return ROOT/'hierarchy'/ds/'finer-support-v1'


def registry():
    r=read(REG)
    for b in r['sources']:checked(b)
    return r


def source_state(ds):
    r=registry();out=directory(ds);pre=read(out/'prepare.json');state=np.load(checked(pre['state']))
    source,support,x=coarse.native_support.support(ds)
    assert bind(source.role_path)==r['source_roles'][ds]
    assert atlas.sha_bytes(x)==pre['support_sha256'] and source.source_bindings==pre['source_bindings']
    assert np.array_equal(support.ids,state['training_ids'])
    return r,out,pre,state,source,support,x,state['root_training'][:SMALL]


def place(x,ids,layout,owner,q,qi,qo,candidates,r):
    nn,dd=fine.local_search(x,q,ids,qi,owner,qo)
    return kernel.place(layout,nn,dd,qo,candidates,r['kernel']['a'],r['kernel']['b'],0.)


def qualify():
    r=registry()
    for b in r['qualifications'].values():assert read(checked(b))['status'] in ('passed','complete')
    rng=np.random.default_rng(301024);old=64*160;n=old*2
    x=rng.normal(size=(n,23)).astype(np.float32);x[old:old+64]=x[:64];x/=np.linalg.norm(x,axis=1,keepdims=True)
    ids=rng.permutation(np.arange(n,dtype=np.int64)*19+3);owner=np.tile(np.repeat(np.arange(64),160),2)
    rows=np.arange(64)*160;qx=x[rows];qi=ids[rows];qo=owner[rows]
    candidates=np.stack([np.flatnonzero(owner[:old]==i)[:143] for i in range(64)]);checks=[]
    for count in (old,n):
        layout=rng.normal(size=(count,3)).astype(np.float32)
        nn,dd=fine.local_search(x[:count],qx,ids[:count],qi,owner[:count],qo)
        other,dist=fine.local_search(x[:count],qx,ids[:count],qi,owner[:count],qo,geometry.nearest)
        assert np.array_equal(nn,other) and np.array_equal(dd,dist)
        z,s=place(x[:count],ids[:count],layout,owner[:count],qx,qi,qo,candidates,r)
        for ix in (np.arange(63,-1,-1),np.array([0]),np.r_[32:64,0:32,0]):
            zz,ss=place(x[:count],ids[:count],layout,owner[:count],qx[ix],qi[ix],qo[ix],candidates,r)
            assert np.array_equal(zz,z[ix]) and np.array_equal(ss,s[ix])
        checks.append(dict(support=count,owners=64,dimension=3,fullsort_self_tie_parity=True,reverse_duplicate_singleton_exact=True))
    immutable(QUAL,dict(status='passed',registration=bind(REG),checks=checks,inherited=r['qualifications'],scope='Synthetic two-support/64-owner insertion qualification. No scientific replicate or outcome.',completed_utc=now()))


def prepare(ds):
    start=time.monotonic();r=registry();assert read(QUAL)['status']=='passed';inp=r['inputs'][ds];out=directory(ds);out.mkdir(parents=True,exist_ok=True)
    oldpre=read(checked(inp['small64_prepare']));bigpre=read(checked(inp['large16_prepare']))
    tree=np.load(checked(oldpre['state']));big=np.load(checked(bigpre['state']));role=np.load(checked(bigpre['roles']))
    assert oldpre['roles']==bigpre['roles']
    source,support,x=coarse.native_support.support(ds)
    assert bind(source.role_path)==r['source_roles'][ds]
    assert atlas.sha_bytes(x)==bigpre['support_sha256'] and source.source_bindings==bigpre['source_bindings']==oldpre['source_bindings']
    assert atlas.sha_bytes(x[:SMALL])==oldpre['support_sha256']
    root=big['root_training'];owner=(spatial.route(root,tree,6)-64).astype(np.uint8)
    assert np.array_equal(owner[:SMALL],tree['training_owner']) and np.array_equal(owner//4,big['training_owner'])
    assert np.bincount(owner,minlength=64).min()>=143
    rp=np.load(checked(read(checked(inp['root_projection']))['arrays']))
    assert np.array_equal(spatial.route(rp['queries_global'],tree,6)-64,tree['query_owner'])
    assert np.array_equal(spatial.route(rp['reference_global'],tree,6)-64,tree['reference_owner'])
    assert np.array_equal(tree['query_owner']//4,rp['query_owner']) and np.array_equal(tree['reference_owner']//4,rp['reference_owner'])
    assert np.array_equal(support.ids,big['training_ids'])
    q,pos,_=atlas.query_pack(ds,atlas.registry());ref=source.role('reference_clean',REFERENCES)
    assert np.array_equal(ref.ids,role['reference_ids']) and np.array_equal(q['ids'][pos],role['query_ids'])
    components=np.load(PREV/'data'/ds/'components.u32.npy',mmap_mode='r');families=components[support.rows]
    assert not np.intersect1d(families,components[ref.rows]).size and not np.intersect1d(families,role['query_families']).size
    state={k:tree[k] for k in tree.files};state.update(root_training=root,training_owner=owner,training_ids=support.ids)
    path=out/'state.npz';np.savez_compressed(path,**state)
    immutable(out/'prepare.json',dict(status='complete',registration=bind(REG),dataset=ds,state=bind(path),roles=bigpre['roles'],support_sha256=atlas.sha_bytes(x),source_bindings=source.source_bindings,
        training_leaf_counts=np.bincount(owner,minlength=64).tolist(),old_training_leaf_counts=np.bincount(owner[:SMALL],minlength=64).tolist(),
        original_root_tree_owners_exact=True,query_reference_fine_owners_exact=True,parent_owners_exact=True,training_family_exclusions=True,source_pca_verified_rows=source.verified_rows,
        inherited_added_training_root_coordinates=inp['large16_prepare'],scope='H18 depth-six tree and H20 nested support/root positions reused exactly. Old65k negative roster retained; attraction coefficient for negative term remains zero. No refit with arrivals.',elapsed_seconds=time.monotonic()-start,completed_utc=now()));source.close()


def graphs(ds):
    def record(path,value):
        if Path(path).name=='graphs.json':value=dict(value,scope='Exact source15 within frozen64 windows on262144 training support; same qualified H18 graph routine and source space, no new relationship type.')
        immutable(path,value)
    clone(fine.graphs,registry=registry,source_state=source_state,REG=REG,GPUQUAL=QUAL,immutable=record)(ds)


def fit(ds):
    clone(fine.fit,registry=registry,directory=directory,source_state=source_state,REG=REG)(ds,3)


def project(ds):
    start=time.monotonic();r=registry();out=directory(ds)
    if not (out/'fit-d3.json').exists():
        immutable(out/'projection-attempt.json',dict(status='complete',scientific_status='unresolved',registration=bind(REG),reason='No valid fit after bounded attempt',completed_utc=now()));return
    r,out,pre,state,source,support,x,root=source_state(ds);role=np.load(checked(pre['roles']));qi=role['query_ids'];ref=source.role('reference_clean',REFERENCES)
    assert np.array_equal(ref.ids,role['reference_ids']);q,pos,_=atlas.query_pack(ds,atlas.registry());qx=q['vectors'][pos];assert np.array_equal(q['ids'][pos],qi)
    qo,ro=state['query_owner'],state['reference_owner'];owner=state['training_owner'];layout=np.load(checked(read(out/'fit-d3.json')['coordinates']));before=atlas.sha_bytes(layout)
    def request(v,ids,owners):
        result={}
        for variant,count in (('fixed',SMALL),('dense',LARGE)):
            result[variant],result[variant+'_stats']=place(x[:count],support.ids[:count],layout[:count],owner[:count],v,ids,owners,state['negative_candidates'],r)
        return result
    bulk=np.tile(np.arange(4096,5120),16);times=[]
    for repeat in range(2):
        tick=time.monotonic();z=request(qx[bulk],qi[bulk],qo[bulk]);times.append(time.monotonic()-tick)
        if repeat:
            for key in z:assert np.array_equal(z[key],previous[key])
        previous=z
    oldio=read(checked(r['inputs'][ds]['root_projection']))['source_read_seconds'];forecast=4*times[-1]*(REFERENCES+len(qi))/len(bulk)+2*oldio+180;remaining=r['projection_seconds']-(time.monotonic()-start)
    immutable(out/'projection-cost.json',dict(status='admitted' if forecast<remaining else 'resource_limited',registration=bind(REG),cold_warm_seconds=times,inherited4m_source_seconds=oldio,forecast_remaining_seconds=forecast,available_seconds=remaining,formula='4*warm16384 both-variant placement*(4M+5120)/16384+2*old4Msource IO+180',created_utc=now()));assert forecast<remaining
    values=request(qx,qi,qo);arrays={'queries_'+k:v for k,v in values.items()}
    for ix in (np.arange(31,-1,-1),np.array([0]),np.r_[32:64,0:32,0]):
        z=request(qx[ix],qi[ix],qo[ix])
        for key in z:assert np.array_equal(z[key],values[key][ix])
    arrays.update({'reference_'+v:np.empty((REFERENCES,3),np.float32) for v in VARIANTS});stats={v:np.empty((REFERENCES,9),np.float64) for v in VARIANTS}
    order=np.argsort(ref.rows,kind='stable');load_s=place_s=0.;digest=hashlib.sha256()
    for begin in range(0,REFERENCES,20000):
        ix=order[begin:begin+20000];tick=time.monotonic();v=ref[ix];load_s+=time.monotonic()-tick;digest.update(ix.tobytes());digest.update(v.tobytes());tick=time.monotonic();z=request(v,ref.ids[ix],ro[ix]);place_s+=time.monotonic()-tick
        for key in VARIANTS:arrays['reference_'+key][ix]=z[key];stats[key][ix]=z[key+'_stats']
        if begin%200000==0:write(out/'projection-live.json',dict(status='running',rows_completed=begin+len(ix),source_read_seconds=load_s,placement_seconds=place_s,updated_utc=now()))
    ix=np.array([0,999999,1000000,REFERENCES-1,0]);z=request(ref[ix],ref.ids[ix],ro[ix])
    for key in VARIANTS:assert np.array_equal(z[key],arrays['reference_'+key][ix])
    _,trans=geometry.align_charts(layout[:SMALL],np.c_[root,np.zeros(SMALL,np.float32)],owner[:SMALL]);sib=request(qx,qi,qo^1)
    for key in VARIANTS:
        arrays['queries_'+key+'_aligned']=fine.apply_transform(values[key],qo,trans);arrays['queries_'+key+'_sibling_aligned']=fine.apply_transform(sib[key],qo^1,trans)
    arrays.update({'alignment_'+k:v for k,v in trans.items()});path=out/'projection.npz';np.savez_compressed(path,**arrays)
    with np.load(path) as loaded:
        for key,v in arrays.items():assert np.array_equal(v,loaded[key])
    assert before==atlas.sha_bytes(layout)
    immutable(out/'projection.json',dict(status='complete',registration=bind(REG),dataset=ds,arrays=bind(path),fit=bind(out/'fit-d3.json'),preparation=bind(out/'prepare.json'),reference_ids_sha256=truth.array_sha256(np.asarray(ref.ids,np.int64)),query_ids_sha256=truth.array_sha256(np.asarray(qi,np.int64)),source_stream_sha256=digest.hexdigest(),source_read_seconds=load_s,placement_seconds=place_s,source_pca_verified_rows=source.verified_rows,
        reverse_singleton_duplicate_reload_reference_witness_exact=True,unchanged_fit=True,alignment_scope='Common old65536 training rows only; fixed rootz0 gauge. All original64-window memberships remain exact.',optimizer_statistics={k:dict(queries=arrival.statistics(values[k+'_stats']),references=arrival.statistics(stats[k])) for k in VARIANTS},elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    immutable(out/'projection-attempt.json',dict(status='complete',scientific_status='complete',registration=bind(REG),projection=bind(out/'projection.json'),completed_utc=now()));source.close()


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
