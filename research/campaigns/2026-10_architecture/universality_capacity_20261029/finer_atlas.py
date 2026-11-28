"""H18: one nested 16→64 owner intervention at fixed overview/support."""
from .common import *
from . import hierarchy_atlas as atlas,hierarchy_math as geometry,hierarchy_windows_v2 as spatial
from . import native_support_fast as fast,anchor_dimension_kernel as kernel,anchor_objective as arrival
from . import window_population_four_million as old
from experiments.universality_capacity_20261028 import sources
from experiments.benchmark_20261019 import truth
import numpy as np
import sys,time

REG=ROOT/'registrations/hierarchy-finer-atlas-v1.json'
QUAL=ROOT/'reports/hierarchy-finer-atlas-qualification-v1.json'
GPUQUAL=ROOT/'reports/hierarchy-finer-atlas-gpu-qualification-v1.json'
ENROLLED=ROOT/'audits/hierarchy-finer-atlas-enrollment-v1.json'
EXPERIMENT='UC-B2-H18-finer-atlas-v1'
MODELS=old.D2+old.D3
POPULATIONS=old.POPULATIONS
KEYS=old.KEYS
SMALL,LARGE=1000000,4000000


def directory(ds):return ROOT/'hierarchy'/ds/'finer-atlas-v1'
def branch(model):return 'root' if model=='overview_window' else 'controls' if model=='local_anchor_overview' else 'd3' if model in old.D3 else 'd2'
def score_seconds(pop):return 600 if pop=='1000000' else 1800

def registry():
    r=read(REG)
    for b in r['sources']:checked(b)
    return r

def source_state(ds):
    r=registry();out=directory(ds);pre=read(out/'prepare.json');state=np.load(checked(pre['state']));source,support,x=atlas.support(ds)
    assert atlas.sha_bytes(x)==pre['support_sha256']
    root=np.load(checked(read(checked(r['inputs'][ds]['global_fit']))['coordinates']))
    return r,out,pre,state,source,support,x,root

def local_search(x,q,ids,qi,owner,qowner,search=fast.nearest):
    assert np.all((qowner>=0)&(qowner<64)) and np.all((owner>=0)&(owner<64))
    nn=np.empty((len(q),15),np.int32);dd=np.empty((len(q),15),np.float32);filled=np.zeros(len(q),bool)
    for label in np.unique(qowner):
        rows=np.flatnonzero(owner==label);ix=np.flatnonzero(qowner==label)
        a,b=search(np.ascontiguousarray(q[ix]),np.ascontiguousarray(x[rows]),np.asarray(qi)[ix],np.asarray(ids)[rows])
        nn[ix],dd[ix]=rows[a],b;filled[ix]=True
    assert filled.all();return nn,dd

def prepare(ds):
    start=time.monotonic();r=registry();assert read(QUAL)['status']=='passed';out=directory(ds);out.mkdir(parents=True,exist_ok=True);inp=r['inputs'][ds]
    source,support,x=atlas.support(ds);root=np.load(checked(read(checked(inp['global_fit']))['coordinates']))
    before=np.load(checked(read(checked(inp['overview_prepare']))['router']));tree=spatial.make_tree(root,6)
    for k in ('axes','cuts'):assert np.array_equal(tree[k][1:16],before[k][1:16]),k
    for k in ('lower','upper','span','counts'):assert np.array_equal(tree[k][1:32],before[k][1:32]),k
    owner=spatial.route(root,tree,6)-64;assert np.array_equal(owner//4,before['training_owner'])
    assert np.bincount(owner,minlength=64).min()>=143
    pr=read(checked(inp['root_projection']));arrays=np.load(checked(pr['arrays']));roles=np.load(checked(read(checked(inp['roles_prepare']))['roles']))
    qo=(spatial.route(arrays['queries_global'],tree,6)-64).astype(np.uint8)
    ro=(spatial.route(arrays['reference_global'],tree,6)-64).astype(np.uint8)
    assert np.array_equal(qo//4,arrays['query_owner']) and np.array_equal(ro//4,arrays['reference_owner'])
    assert len(ro)==LARGE and len(qo)==5120 and len(roles['selected_positions'])==1024
    assert pr['reference_ids_sha256']==truth.array_sha256(np.asarray(roles['reference_ids'],np.int64))
    assert np.array_equal(spatial.route(arrays['queries_global'][::-1],tree,6)[::-1]-64,qo)
    candidates=np.stack([np.random.default_rng(271030+label).permutation(np.flatnonzero(owner==label))[:143] for label in range(64)])
    cal=np.arange(4096,5120);witness=[];missing=[]
    for label in range(64):
        ix=cal[qo[cal]==label]
        if len(ix):witness.append(int(ix[0]))
        else:missing.append(label)
    pilot=np.unique(np.r_[np.arange(4096,4352),witness]).astype(np.int64)
    path=out/'state.npz';np.savez_compressed(path,**tree,training_owner=owner,negative_candidates=candidates,query_owner=qo,reference_owner=ro,calibration_witness=np.asarray(witness,np.int64),calibration_pilot=pilot)
    immutable(out/'prepare.json',dict(status='complete',registration=bind(REG),dataset=ds,state=bind(path),roles=read(checked(inp['roles_prepare']))['roles'],
        support_sha256=atlas.sha_bytes(x),source_bindings=source.source_bindings,root_projection=inp['root_projection'],
        training_leaf_counts=np.bincount(owner,minlength=64).tolist(),calibration_leaf_counts=np.bincount(qo[cal],minlength=64).tolist(),
        descriptive_development_leaf_counts=np.bincount(qo[roles['selected_positions']],minlength=64).tolist(),calibration_unrepresented_leaves=missing,
        exact_depth4_prefix_and_parent_owners=True,all_root_coordinates_inherited_exact=True,source_pca_verified_rows=source.verified_rows,
        role_policy='Exactly H14 source IDs,1024exposed density families,5120totalqueries and1M/4Mreferenceprefixes. Firstcalibrationquery per represented fineowner selected solely by route; missingowners disclosed, no outcome-dependent replacement.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()));source.close()

def qualify_gpu():
    r=registry();assert read(checked(r['inherited_qualification']['search']))['status']=='passed';rng=np.random.default_rng(301018)
    x=rng.normal(size=(64*160,23)).astype(np.float32);x/=np.linalg.norm(x,axis=1,keepdims=True);ids=rng.permutation(np.arange(len(x),dtype=np.int64)*17+7)
    owner=np.repeat(np.arange(64),160);rows=np.arange(64)*160;qx=x[rows];qi=ids[rows];qo=np.arange(64)
    a,b=local_search(x,qx,ids,qi,owner,qo);c,d=local_search(x,qx,ids,qi,owner,qo,geometry.nearest)
    assert np.array_equal(a,c) and np.array_equal(b,d)
    ix=np.r_[63:0:-1,0,5];c,d=local_search(x,qx[ix],ids,qi[ix],owner,qo[ix]);assert np.array_equal(a[ix],c) and np.array_equal(b[ix],d)
    candidates=np.stack([np.flatnonzero(owner==i)[:143] for i in range(64)])
    checks=[]
    for dim in (2,3):
        layout=rng.normal(size=(len(x),dim)).astype(np.float32)
        z,s=kernel.place(layout,a,b,qo,candidates,r['kernel']['a'],r['kernel']['b'],0.)
        zz,ss=kernel.place(layout,a[ix],b[ix],qo[ix],candidates,r['kernel']['a'],r['kernel']['b'],0.)
        assert np.array_equal(z[ix],zz) and np.array_equal(s[ix],ss)
        checks.append(dict(dimension=dim,all64owners=True,reverse_duplicate_exact=True))
    immutable(GPUQUAL,dict(status='passed',registration=bind(REG),checks=checks,source_fullsort_parity=True,
        inherited_precision_tie_self_exclusion=r['inherited_qualification']['search'],scope='Synthetic execution fixture, no scientific replication.',completed_utc=now()))

def graphs(ds):
    start=time.monotonic();assert read(GPUQUAL)['status']=='passed';r,out,pre,state,source,support,x,root=source_state(ds);owner=state['training_owner']
    nn=np.empty((len(x),15),np.int32);dd=np.empty((len(x),15),np.float32);records=[]
    # Largest leaf is a training-only cost witness; no development outcome.
    labels=sorted(range(64),key=lambda i:(-int(np.sum(owner==i)),i));pilot=labels[0];tick=time.monotonic()
    rows=np.flatnonzero(owner==pilot);a,b=fast.nearest(x[rows],x[rows],support.ids[rows],support.ids[rows]);cold=time.monotonic()-tick
    tick=time.monotonic();aa,bb=fast.nearest(x[rows],x[rows],support.ids[rows],support.ids[rows]);elapsed=time.monotonic()-tick;assert np.array_equal(a,aa) and np.array_equal(b,bb)
    forecast=4*elapsed*64+120;bound=r['graph_seconds']
    immutable(out/'graph-cost.json',dict(status='admitted' if forecast<bound-(time.monotonic()-start) else 'resource_limited',pilot_leaf=pilot,pilot_rows=len(rows),cold_pilot_seconds=cold,warm_pilot_seconds=elapsed,forecast_remaining_seconds=forecast,bound_seconds=bound,formula='4*warm largest-training-leaf graph time*64+120; cold already charged; no outcome adaptation',created_utc=now()))
    assert forecast<bound-(time.monotonic()-start)
    for label in labels:
        rows=np.flatnonzero(owner==label)
        if label!=pilot:a,b=fast.nearest(x[rows],x[rows],support.ids[rows],support.ids[rows])
        witness=geometry.check_search(x[rows],x[rows],support.ids[rows],support.ids[rows],a,b,witnesses=2)
        nn[rows],dd[rows]=rows[a],b;records.append(dict(owner=label,witness=witness))
    p=out/'graphs.npz';np.savez_compressed(p,indices=nn,distances=dd)
    immutable(out/'graphs.json',dict(status='complete',registration=bind(REG),graphs=bind(p),preparation=bind(out/'prepare.json'),witnesses=records,
        scope='Same65536unique support; exactwithin64owner source15graphs reused by both dimensions. No global/newrelationships graph.',elapsed_seconds=time.monotonic()-start,completed_utc=now()));source.close()

def fit(ds,dim):
    from threadpoolctl import threadpool_limits
    from . import hierarchy_fit,hierarchy_detail_fit
    dim=int(dim);r=registry();out=directory(ds);p=out/'graphs.json'
    if not p.exists():
        immutable(out/f'fit-d{dim}-attempt.json',dict(status='complete',scientific_status='unresolved',reason='Graph attempt has no valid output',registration=bind(REG),completed_utc=now()));return
    start=time.monotonic();r,out,pre,state,source,support,x,root=source_state(ds);owner=state['training_owner'];g=np.load(checked(read(p)['graphs']));z=np.empty((len(x),dim),np.float32);cells=[]
    for label in range(64):
        rows=np.flatnonzero(owner==label);nn=g['indices'][rows];assert np.all(owner[nn]==label)
        inv=np.full(len(x),-1,np.int32);inv[rows]=np.arange(len(rows));local=inv[nn];assert (local>=0).all()
        folder=out/'fits'/f'd{dim}'/str(label)
        with threadpool_limits(limits=2):coords,record=(hierarchy_fit if dim==2 else hierarchy_detail_fit).fit_layout(x[rows],local,g['distances'][rows],folder)
        z[rows]=coords;cells.append(dict(owner=label,fit=bind(folder/'fit.json')))
        write(out/f'fit-d{dim}-live.json',dict(status='running',completed_charts=len(cells),updated_utc=now()))
    p=out/f'coordinates-d{dim}.npy';np.save(p,z)
    immutable(out/f'fit-d{dim}.json',dict(status='complete',registration=bind(REG),dataset=ds,dimensions=dim,coordinates=bind(p),cells=cells,graph=bind(out/'graphs.json'),
        preparation=bind(out/'prepare.json'),unique_training_support=len(x),total_coordinate_rows=len(z),source_pca_verified_rows=source.verified_rows,
        work_scope='Fixed200epochs/fullleafnegativepool/seed42 native recipe. Newleaf targets,negative populations,scale andfuzzywork differ from16chartbaseline. Equal unique support is not equal compute or learnedscale sharing.',elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    immutable(out/f'fit-d{dim}-attempt.json',dict(status='complete',scientific_status='complete',fit=bind(out/f'fit-d{dim}.json'),registration=bind(REG),completed_utc=now()));source.close()

def apply_transform(z,owner,t):return (np.einsum('ni,nij->nj',z.astype(np.float64),t['rotation'][owner])*t['scale'][owner,None]+t['translation'][owner]).astype(np.float32)

def project(ds,kind):
    assert kind in ('controls','d2','d3');start=time.monotonic();r=registry();out=directory(ds);dim=3 if kind=='d3' else 2
    if kind!='controls' and not (out/f'fit-d{dim}.json').exists():
        immutable(out/f'projection-{kind}-attempt.json',dict(status='complete',scientific_status='unresolved',reason='This dimension has no valid fit; otherbranches independent',registration=bind(REG),completed_utc=now()));return
    r,out,pre,state,source,support,x,root=source_state(ds);owner=state['training_owner'];roles=np.load(checked(pre['roles']));qi=roles['query_ids'];ref=source.role('reference_clean',LARGE)
    assert np.array_equal(ref.ids,roles['reference_ids']);q,pos,_=atlas.query_pack(ds,atlas.registry());qx=q['vectors'][pos];assert np.array_equal(q['ids'][pos],qi)
    layout=root if kind=='controls' else np.load(checked(read(out/f'fit-d{dim}.json')['coordinates']));before=atlas.sha_bytes(layout);a,b=r['kernel']['a'],r['kernel']['b'];candidates=state['negative_candidates']
    def place(v,ids,labels):
        nn,dd=local_search(x,v,support.ids,ids,owner,labels);value=dict(bary=geometry.interpolation(layout,nn,dd))
        if kind!='controls':value['attraction'],value['stats']=kernel.place(layout,nn,dd,labels,candidates,a,b,0.)
        return value
    bulk=np.tile(np.arange(4096,5120),16);timings=[]
    for repeat in range(2):
        tick=time.monotonic();value=place(qx[bulk],qi[bulk],state['query_owner'][bulk]);timings.append(time.monotonic()-tick)
        if repeat:
            for key in value:assert np.array_equal(value[key],prior[key]),key
        prior=value
    read_s=read(checked(r['inputs'][ds]['root_projection']))['source_read_seconds'];forecast=4*timings[-1]*(LARGE+5120)/len(bulk)+2*read_s+180;bound=r['projection_seconds']
    immutable(out/f'projection-{kind}-cost.json',dict(status='admitted' if forecast<bound-(time.monotonic()-start) else 'resource_limited',calibration_unique_rows=1024,executed_calibration_rows=len(bulk),timings=timings,
        inherited4m_source_read_seconds=read_s,forecast_remaining_seconds=forecast,bound_seconds=bound,formula='4*warm16384placement*(4M+5120)/16384+2*inherited4Msource read+180',created_utc=now()))
    assert forecast<bound-(time.monotonic()-start)
    qo=state['query_owner'];ro=state['reference_owner'];value=place(qx,qi,qo);arrays={f'queries_{k}':v for k,v in value.items()}
    for ix in (np.arange(31,-1,-1),np.array([0]),np.r_[32:64,0:32,0]):
        witness=place(np.ascontiguousarray(qx[ix]),np.ascontiguousarray(qi[ix]),qo[ix])
        for key in value:assert np.array_equal(witness[key],value[key][ix]),key
    keys=['bary']+(['attraction'] if kind!='controls' else []);arrays.update({f'reference_{k}':np.empty((LARGE,dim),np.float32) for k in keys});order=np.argsort(ref.rows,kind='stable');load_s=placement_s=0.;digest=hashlib.sha256();stats=np.empty((LARGE,9),np.float64) if kind!='controls' else None
    for begin in range(0,LARGE,20000):
        ix=order[begin:begin+20000];tick=time.monotonic();v=ref[ix];load_s+=time.monotonic()-tick;digest.update(ix.tobytes());digest.update(v.tobytes());tick=time.monotonic();placed=place(v,ref.ids[ix],ro[ix]);placement_s+=time.monotonic()-tick
        for k in keys:arrays['reference_'+k][ix]=placed[k]
        if stats is not None:stats[ix]=placed['stats']
        if begin%200000==0:write(out/f'projection-{kind}-live.json',dict(status='running',rows_completed=begin+len(ix),source_read_seconds=load_s,placement_seconds=placement_s,updated_utc=now()))
    witness_ix=np.array([0,SMALL-1,SMALL,LARGE-1,0]);placed=place(ref[witness_ix],ref.ids[witness_ix],ro[witness_ix])
    for k in keys:assert np.array_equal(placed[k],arrays['reference_'+k][witness_ix])
    if kind!='controls':
        parent=root if dim==2 else np.c_[root,np.zeros(len(root),np.float32)];_,transforms=geometry.align_charts(layout,parent,owner)
        for k in keys:arrays['queries_'+k+'_aligned']=apply_transform(value[k],qo,transforms)
        sibling=place(qx,qi,qo^1)
        for k in keys:arrays['queries_'+k+'_sibling_aligned']=apply_transform(sibling[k],qo^1,transforms)
        arrays.update({'alignment_'+k:v for k,v in transforms.items()})
    assert before==atlas.sha_bytes(layout)
    path=out/f'projection-{kind}.npz';np.savez_compressed(path,**arrays)
    with np.load(path) as loaded:
        for k,v in arrays.items():assert np.array_equal(v,loaded[k]),k
    immutable(out/f'projection-{kind}.json',dict(status='complete',registration=bind(REG),dataset=ds,branch=kind,arrays=bind(path),preparation=bind(out/'prepare.json'),
        fit=None if kind=='controls' else bind(out/f'fit-d{dim}.json'),reference_ids_sha256=truth.array_sha256(np.asarray(ref.ids,np.int64)),reference_owner_sha256=atlas.sha_bytes(ro),source_stream_sha256=digest.hexdigest(),
        source_read_seconds=load_s,placement_seconds=placement_s,source_pca_verified_rows=source.verified_rows,singleton_reverse_mixed_duplicate_exact=True,saved_projection_reload_exact=True,
        fixed_layout_and_root_unchanged=True,optimizer_statistics=None if stats is None else dict(queries=arrival.statistics(value['stats']),references=arrival.statistics(stats)),
        scope='Only newlocalcoordinates are computed. All4Mrootcoordinates/routingparents inherited exact; rootarrivalcost measured separately. One/fourmillion reuse prefixes of sameindependentlyplaced mapversion. New64chartversion may move relative to old16chartversion; no refit on arrivals.',elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    immutable(out/f'projection-{kind}-attempt.json',dict(status='complete',scientific_status='complete',projection=bind(out/f'projection-{kind}.json'),registration=bind(REG),completed_utc=now()));source.close()


def dispatch(action,*args):
    from . import finer_atlas_evaluate as evaluation
    getattr(evaluation,action)(*args)

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
