"""H27: fixed 64-window native3D charts at full clean populations."""
from .common import *
from . import local_support as teacher,finer_atlas_evaluate as exact
from .window_population_evaluate import groups,add_metadata,pair,feature_names
from .hierarchy_score_ids_v3 import canonical_subtruth
from .hierarchy_seams import features
from experiments.universality_capacity_20261028 import sources,profiles,observed_training,density_scores
from experiments.benchmark_20261019 import truth,metrics
import numpy as np
import sys,time,gc,resource

REG=ROOT/'registrations/hierarchy-finer-full-population-v1.json'
QUAL=ROOT/'reports/hierarchy-finer-full-population-qualification-v1.json'
ENROLLED=ROOT/'audits/hierarchy-finer-full-population-enrollment-v1.json'
EXPERIMENT='UC-B2-H27-finer-full-population-v1'
COUNTS=dict(openalex=6275644,monet=69722800)
BOUNDS=dict(openalex=2400,monet=14400)
SCORE_RESERVE=dict(openalex=600,monet=2700)
SMALL=4000000


def directory(ds):return ROOT/'hierarchy'/ds/'finer-full-population-v1'
def registry():
    r=read(REG)
    for b in r['sources']:checked(b)
    return r


def context(ds):
    r=registry();inp=r['inputs'][ds];out=directory(ds);out.mkdir(parents=True,exist_ok=True)
    pre=read(checked(inp['support_prepare']));state=np.load(checked(pre['state']));role=np.load(checked(pre['roles']));parent=np.load(checked(read(checked(inp['root_projection']))['arrays']));rp={k:parent[k] for k in ('queries_global','reference_global','query_owner','reference_owner')};cohort=np.load(checked(read(checked(inp['cohort_projection']))['arrays']))
    assert np.array_equal(state['query_owner']//4,rp['query_owner']) and np.array_equal(state['reference_owner']//4,rp['reference_owner'])
    assert np.array_equal(teacher.spatial.route(rp['queries_global'],state,6)-64,state['query_owner']) and np.array_equal(teacher.spatial.route(rp['reference_global'],state,6)-64,state['reference_owner'])
    rp.update(query_owner=state['query_owner'],reference_owner=state['reference_owner'])
    q,pos,_=teacher.atlas.query_pack(ds,teacher.atlas.registry());assert np.array_equal(q['ids'][pos],role['query_ids'])
    old={d:np.load(checked(read(checked(inp[f'projection_d{d}']))['arrays'])) for d in (3,)}
    trmeta=read(checked(inp['cpu_truth']));selected=role['selected_positions'];assert np.array_equal(trmeta['query_pack_positions'],role['query_positions'][selected])
    return r,inp,out,pre,state,role,rp,cohort,q,pos,old,trmeta


def rebind(tr,ri):
    result=dict(tr);result['reference_ids_sha256']=truth.array_sha256(np.asarray(ri,np.int64));result['reference_ids_set_sha256']=truth.array_sha256(np.sort(np.asarray(ri,np.int64)));return result


def cpu_truth(meta,qi,ri,n):
    record=meta['records'][f'clean-{n}'];assert len(ri)==n
    return density_scores.bind_truth(np.load(checked(record['arrays'])),qi,ri,record)


def project_vectors(x,ids,state,layouts,q,qi,kernel,root_count=65536):
    nn,dd=teacher.fast.nearest(q,x[:root_count],qi,ids[:root_count]);root=teacher.geometry.interpolation(state['root_training'][:root_count],nn,dd);owner=(teacher.spatial.route(root,state,6)-64).astype(np.uint8)
    nn,dd=teacher.base.local_search(x,q,ids,qi,state['training_owner'],owner)
    result={d:teacher.kernel.place(z,nn,dd,owner,state['negative_candidates'],kernel['a'],kernel['b'],0.)[0] for d,z in layouts.items()}
    return root,owner,result


def qualify():
    start=time.monotonic();r=registry();rng=np.random.default_rng(301027);n=16384;x=rng.normal(size=(n,23)).astype(np.float32);x[64:128]=x[0];x/=np.linalg.norm(x,axis=1,keepdims=True);ids=(rng.permutation(n)*19+3).astype(np.int64);root=rng.normal(size=(n,2)).astype(np.float32);state=teacher.spatial.make_tree(root,6);owner=(teacher.spatial.route(root,state,6)-64).astype(np.uint8)
    state.update(root_training=root,training_owner=owner,negative_candidates=np.stack([np.flatnonzero(owner==i)[:143] for i in range(64)]));layouts={d:rng.normal(size=(n,d)).astype(np.float32) for d in (3,)};qx=x[:64];qi=ids[:64]
    rz,qo,z=project_vectors(x,ids,state,layouts,qx,qi,r['kernel'],n)
    for d in (3,):
        single,_=teacher.place(x,ids,layouts[d],owner,qx,qi,qo,state['negative_candidates'],r)
        assert np.array_equal(single,z[d])
    for ix in (np.arange(63,-1,-1),np.array([0]),np.r_[32:64,0:32,4,0]):
        rr,oo,zz=project_vectors(x,ids,state,layouts,qx[ix],qi[ix],r['kernel'],n)
        assert np.array_equal(rr,rz[ix]) and np.array_equal(oo,qo[ix])
        for d in (3,):assert np.array_equal(zz[d],z[d][ix])
    fixtures=[]
    for d in (3,):
        rm=layouts[d].copy();rm[:96]=0;qm=rm[:64];ro=np.arange(n,dtype=np.uint8)%64;oq=ro[:64]
        for tied in (False,True):
            if tied:rm[:]=0;qm=rm[:64]
            old=truth.build_truth(qx,x[:2048],qi,ids[:2048],'cosine');full=truth.build_truth(qx,x,qi,ids,'cosine');fixed=rebind(old,ids)
            for tr in (full,fixed):
                v=exact.partitioned_score(qm,rm,qi,ids,tr,oq,ro);oracle=exact.independent_oracle(qm,rm,qi,ids,tr,oq,ro,v)
                pools=[ids[ro==i] for i in oq];kw=dict(eligible_offsets=np.r_[0,np.cumsum([len(p) for p in pools])],eligible_ids=np.concatenate(pools));dense=metrics.score_exact(qm,rm,qi,ids,tr,scaled_fractions=(.0001,.001,.01),**kw)
                for k in ('recall','coverage','rank_strictly_closer','rank_tie_count'):assert np.array_equal(v[k],dense[k]),k
                fixtures.append(dict(dimension=d,all_coordinates_tied=tied,fixed_targets=tr is fixed,oracle=oracle))
            small=exact.partitioned_score(qm,rm[:2048],qi,ids[:2048],old,oq,ro[:2048]);large=exact.partitioned_score(qm,rm,qi,ids,fixed,oq,ro);assert np.array_equal(small['coverage'],large['coverage']) and np.all(large['recall'][:,:3]<=small['recall'][:,:3]+1e-12)
        order=rng.permutation(n);scattered=np.empty_like(rm)
        for begin in range(0,n,193):ix=order[begin:begin+193];scattered[ix]=rm[ix]
        assert np.array_equal(scattered,rm)
    immutable(QUAL,dict(status='passed',registration=bind(REG),fixtures=fixtures,local_neighbors_equal_existing_fine_placement=True,all64_rank_fixture_owners=True,reverse_singleton_duplicate_exact=True,scatter_role_order_exact=True,fixed_target_coverage_and_competition_exact=True,elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def calibration(inp,role,rp,ri):
    tr=observed_training.load_truth(checked(inp['calibration_truth']).parent);qi=role['query_ids'];assert tr['query_ids_sha256']==truth.array_sha256(np.asarray(qi,np.int64));cal=np.arange(4096,5120);witness=np.array([cal[rp['query_owner'][cal]==i][0] for i in range(64) if np.any(rp['query_owner'][cal]==i)],np.int64);pilot=np.unique(np.r_[np.arange(4096,4352),witness]);return rebind(canonical_subtruth(tr,pilot,qi[pilot]),ri),pilot,witness


def density(rm,ro):
    result=[]
    for owner in range(64):
        z=np.asarray(rm[ro==owner],np.float32);z[z==0]=0;total=z.sum(0,dtype=np.float64);squares=np.square(z.astype(np.float64)).sum();radius=np.sqrt(max(0,squares/len(z)-np.square(total/len(z)).sum()));_,counts=np.unique(z.view(f'V{z.shape[1]*4}').reshape(-1),return_counts=True)
        result.append(dict(window=owner,rows=len(z),rms_radius=float(radius),unique_coordinates=len(counts),collision_rows=int(counts[counts>1].sum()),largest_collision=int(counts.max())))
    return result


def score_profiles(ds,dim,qm,rm,ro,ri,source,role,rp,cohort,q,pos,meta,inp,out,bound,start,projection):
    selected=role['selected_positions'];qi=np.asarray(role['query_ids'],np.int64);qo=rp['query_owner'];n=len(ri);cal,pilot,witness=calibration(inp,role,rp,ri);tick=time.monotonic();vcal=exact.partitioned_score(qm[pilot],rm,qi[pilot],ri,cal,qo[pilot],ro);elapsed=time.monotonic()-tick
    ix=np.searchsorted(pilot,witness);oracle=exact.independent_oracle(qm[witness],rm,qi[witness],ri,canonical_subtruth(cal,ix,qi[witness]),qo[witness],ro,profiles.subset(vcal,ix));oracle['calibration_unrepresented_owners']=[i for i in range(64) if i not in qo[witness]];count=1 if n==SMALL else 2;forecast=4*elapsed*count*len(selected)/len(pilot)+(60 if n==SMALL else 300);remaining=bound-(time.monotonic()-start)
    tag=f'{n}-d{dim}';cost=out/(tag+'-cost.json');immutable(cost,dict(status='admitted' if forecast<remaining else 'resource_limited',registration=bind(REG),calibration_only=True,calibration_target_scope='Fixed inherited4M FP32 source targets, solely timing/fullreference map-rank qualification. Scientific profiles use matched CPUFP64 targets.',pilot_rows=len(pilot),pilot_seconds=elapsed,oracle=oracle,readouts=count,forecast_remaining_seconds=forecast,available_seconds=remaining,formula='4*calibration seconds*number of1024query readouts/pilotrows +60(4M) or300(full)',created_utc=now()))
    if forecast>=remaining:return dict(scientific_status='unresolved',reason='Registered fullreference calibration cost gate',cost=bind(cost))
    devqi=qi[selected];current=cpu_truth(meta,devqi,ri,n);target_sets={'current':current}
    if n!=SMALL:target_sets['fixed4000000']=rebind(cpu_truth(meta,devqi,ri[:SMALL],SMALL),ri)
    d=density(rm,ro);records=[];ref=source.role('reference_clean',n);assert np.array_equal(ref.ids,ri);last=None
    for label,tr in target_sets.items():
        tick=time.monotonic();v=exact.partitioned_score(qm[selected],rm,devqi,ri,tr,qo[selected],ro);seconds=time.monotonic()-tick;top=v['map_top15_reference_positions'];assert (top>=0).all()
        if last is None:
            unique,inverse=np.unique(top,return_inverse=True);x=ref[unique];lookup=inverse.reshape(top.shape);dist=np.empty(top.shape,np.float64)
            for i in range(len(selected)):dist[i]=truth.source_distances(q['vectors'][pos[selected[i]]],x[lookup[i]],'cosine')
        else:assert np.array_equal(top,last['map_top15_reference_positions'])
        v.update(top15_source_distance_excess=np.maximum(dist-tr['cutoff'][:,None],0),inverse_budget=profiles.inverse_budgets(v));add_metadata(v,role,selected,cohort);assert np.array_equal(v['query_owner'],qo[selected]//4);v['fine_owner']=qo[selected];p=out/f'{tag}-{label}.npz';np.savez_compressed(p,**{k:x for k,x in v.items() if isinstance(x,np.ndarray)})
        profile=out/f'{tag}-{label}.json';immutable(profile,dict(status='complete',registration=bind(REG),dataset=ds,dimension=dim,readout=label,references=n,queries=len(selected),per_query=bind(p),truth_manifest=inp['cpu_truth'],projection=projection,groups=groups(v),density=d,fine_owner_descriptive_only=[dict(owner=int(i),queries=int(np.sum(v['fine_owner']==i)),recall_mean=v['recall'][v['fine_owner']==i].mean(0).tolist(),coverage_mean=float(v['coverage'][v['fine_owner']==i].mean())) for i in np.unique(v['fine_owner'])],calibration_oracle=oracle,rank_seconds=seconds,validity='Qualified64-owner FP64ranks; matchedCPUFP64source truth andcanonical stableIDmetadata. Fullreference calibration oracle; old4Mcoordinates remainexact.',mechanism='Fixed-map population competition and source-target replacement separated; no reference refit.',utility='Fullsixbudget/tail/coverage/inverse/sourceexcess/density/cohortprofile.',uncertainty='Conditional2000family intervals on1024exposedfamilies/fixedmaps, no fit/draw or simultaneous inference.',promotion='Not assessed',completed_utc=now()));records.append(bind(profile));last=v
    return dict(scientific_status='complete',profiles=records,cost=bind(cost))


def bridge(ds,dim):
    start=time.monotonic();dim=int(dim);r,inp,out,pre,state,role,rp,cohort,q,pos,old,meta=context(ds);source=sources.Source(ds);ref=source.role('reference_clean',SMALL);ri=np.asarray(ref.ids,np.int64);assert np.array_equal(ri,role['reference_ids']);a=old[dim]
    result=score_profiles(ds,dim,a['queries_dense'],a['reference_dense'],rp['reference_owner'],ri,source,role,rp,cohort,q,pos,meta,inp,out,1800,start,inp[f'projection_d{dim}'])
    immutable(out/f'bridge-d{dim}.json',dict(status='complete',registration=bind(REG),**result,scope='Same H24dense3Dcoordinates/64owners/queries, scientificsource arithmetic changedtoinheritedCPUFP64. This bridge isnotpopulation growth.',elapsed_seconds=time.monotonic()-start,completed_utc=now()));source.close()


def run(ds):
    start=time.monotonic();r,inp,out,pre,state,role,rp,cohort,q,pos,old,meta=context(ds);assert read(QUAL)['status']=='passed';source,support,x=teacher.native_support.support(ds);assert teacher.atlas.sha_bytes(x)==pre['support_sha256'] and source.source_bindings==pre['source_bindings'];ref=source.role('reference_clean');n=len(ref);assert n==COUNTS[ds];ri=np.asarray(ref.ids,np.int64);assert np.array_equal(ri[:SMALL],role['reference_ids']);layouts={d:np.load(checked(read(checked(inp[f'fit_d{d}']))['coordinates'])) for d in (3,)};before={d:teacher.atlas.sha_bytes(z) for d,z in layouts.items()};qi=role['query_ids'];qx=q['vectors'][pos]
    def request(v,ids):return project_vectors(x,support.ids,state,layouts,v,ids,r['kernel'])
    rz,qo,qz=request(qx,qi);assert np.array_equal(rz,rp['queries_global']) and np.array_equal(qo,rp['query_owner'])
    for d in (3,):assert np.array_equal(qz[d],old[d]['queries_dense'])
    for ix in (np.arange(31,-1,-1),np.array([0]),np.r_[32:64,0:32,0]):
        rr,oo,zz=request(qx[ix],qi[ix]);assert np.array_equal(rr,rz[ix]) and np.array_equal(oo,qo[ix])
        for d in (3,):assert np.array_equal(zz[d],qz[d][ix])
    bulk=np.tile(np.arange(4096,5120),16);times=[]
    for repeat in range(2):
        tick=time.monotonic();rr,oo,zz=request(qx[bulk],qi[bulk]);times.append(time.monotonic()-tick)
        assert np.array_equal(rr,rz[bulk]) and np.array_equal(oo,qo[bulk])
        for d in (3,):assert np.array_equal(zz[d],qz[d][bulk])
    order=np.argsort(ref.rows,kind='stable');observations=[]
    for begin in (0,n//2-10000,n-20000):
        ix=order[begin:begin+20000];loads=[]
        for repeat in range(2):
            tick=time.monotonic();v=ref[ix];loads.append(time.monotonic()-tick)
            if repeat:assert np.array_equal(v,previous)
            previous=v
        observations.append(dict(sorted_position=int(begin),rows=len(ix),cold_seconds=loads[0],warm_seconds=loads[1],source_sha256=teacher.atlas.sha_bytes(v)))
    inherited_io=read(checked(inp['full_source_io']))['source_read_seconds'];io=max(inherited_io,max(v['warm_seconds']/v['rows']*n for v in observations));kernel_est=times[-1]*n/len(bulk);forecast=2*(io+kernel_est)+600+SCORE_RESERVE[ds];remaining=BOUNDS[ds]-(time.monotonic()-start)
    cost=out/'projection-cost.json';immutable(cost,dict(status='admitted' if forecast<remaining else 'resource_limited',registration=bind(REG),calibration_kernel_cold_warm_seconds=times,physical_source_segments=observations,inherited_full_source_read_seconds=inherited_io,source_read_estimate_seconds=io,kernel_estimate_seconds=kernel_est,score_reserve_seconds=SCORE_RESERVE[ds],forecast_remaining_seconds=forecast,available_seconds=remaining,formula='2*(max(inherited fullsource IO,worst warm physicalsegment IO*N/rows)+warm calibrationkernel*N/16384)+600+scoringreserve',quality_used_for_selection=False,created_utc=now()))
    if forecast>=remaining:
        immutable(out/'full-attempt.json',dict(status='complete',scientific_status='unresolved',registration=bind(REG),reason='Projection cost gate',cost=bind(cost),completed_utc=now()));source.close();return
    rm={d:np.empty((n,d),np.float32) for d in (3,)};ro=np.empty(n,np.uint8);components=np.load(PREV/'data'/ds/'components.u32.npy',mmap_mode='r');forbidden=np.zeros(len(components),bool);forbidden[components[support.rows]]=True;forbidden[q['families'][pos]]=True
    old_coords={d:old[d]['reference_dense'] for d in (3,)};old_root=rp['reference_global'];old_owner=rp['reference_owner'];load_s=kernel_s=0.;digest=hashlib.sha256();prefix_checked=0
    for begin in range(0,n,20000):
        ix=order[begin:begin+20000];assert not forbidden[components[ref.rows[ix]]].any();tick=time.monotonic();v=ref[ix];load_s+=time.monotonic()-tick;digest.update(ix.tobytes());digest.update(v.tobytes());tick=time.monotonic();rr,oo,zz=request(v,ref.ids[ix]);kernel_s+=time.monotonic()-tick;ro[ix]=oo
        witness=ix<SMALL;oldix=ix[witness];prefix_checked+=len(oldix);assert np.array_equal(rr[witness],old_root[oldix]) and np.array_equal(oo[witness],old_owner[oldix])
        for d in (3,):assert np.isfinite(zz[d]).all() and np.array_equal(zz[d][witness],old_coords[d][oldix]);rm[d][ix]=zz[d]
        if begin%1000000==0:write(out/'live.json',dict(status='projecting',rows_completed=begin+len(ix),references=n,source_read_seconds=load_s,kernel_seconds=kernel_s,old4m_rows_checked=prefix_checked,updated_utc=now()))
    assert prefix_checked==SMALL
    for d in (3,):assert teacher.atlas.sha_bytes(layouts[d])==before[d]
    ix=np.array([0,SMALL-1,SMALL,n-1,0]);rr,oo,zz=request(ref[ix],ref.ids[ix]);assert np.array_equal(oo,ro[ix])
    for d in (3,):assert np.array_equal(zz[d],rm[d][ix])
    qpath=out/'queries.npz';np.savez_compressed(qpath,query_ids=qi,query_owner=qo,root=rz,**{f'd{d}':z for d,z in qz.items()});projection=out/'projection.json'
    immutable(projection,dict(status='complete',registration=bind(REG),dataset=ds,references=n,queries=bind(qpath),reference_ids_sha256=truth.array_sha256(ri),reference_owner_sha256=teacher.atlas.sha_bytes(ro),coordinate_sha256={f'd{d}':teacher.atlas.sha_bytes(z) for d,z in rm.items()},source_stream_sha256=digest.hexdigest(),source_read_seconds=load_s,kernel_seconds=kernel_s,source_pca_verified_rows=source.verified_rows,all4m_reference_coordinates_roots_owners_exact=True,all_query_coordinates_exact=True,full_reference_family_exclusions=True,singleton_reverse_duplicate_exact=True,full_coordinates_persisted=False,windows=64,dimension=3,storage_scope='Ordinary processRAM only; no temporaryfilesystem/cache. Reproductionrequires boundedregistered replay of the frozenfunction.',elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    del order,forbidden,old_coords,old_root,old_owner,x;gc.collect();results={}
    for dim in (3,):
        write(out/'live.json',dict(status='scoring',dimension=dim,references=n,updated_utc=now()));results[f'd{dim}']=score_profiles(ds,dim,qz[dim],rm[dim],ro,ri,source,role,rp,cohort,q,pos,meta,inp,out,BOUNDS[ds],start,bind(projection));del rm[dim];gc.collect()
    immutable(out/'full-attempt.json',dict(status='complete',scientific_status='complete' if all(v['scientific_status']=='complete' for v in results.values()) else 'partial',registration=bind(REG),projection=bind(projection),results=results,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='Integrated RAMprojection plus dependentCPUevaluation; fullGPUstage occupancy charged includingCPU work. No automaticreplay ifinterrupted.',elapsed_seconds=time.monotonic()-start,completed_utc=now()));source.close()


def compare(ds):
    r,inp,out,pre,state,role,rp,cohort,q,pos,old,meta=context(ds);data={};bindings={};missing=[];contrasts=[]
    paths={'fine_old_fp32':checked(inp['old_profile_d3']), 'fine_small':out/f'{SMALL}-d3-current.json', 'fine_current':out/f'{COUNTS[ds]}-d3-current.json', 'fine_fixed':out/f'{COUNTS[ds]}-d3-fixed4000000.json'}
    paths.update({f'coarse_{label}':checked(inp[f'coarse_{label}']) for label in ('small','current','fixed')})
    for key,p in paths.items():
        if p.exists():
            v=read(p);data[key]=dict(np.load(checked(v['per_query'])));bindings[key]=bind(p)
    for prefix in ('fine','coarse'):
        if all(f'{prefix}_{k}' in data for k in ('small','fixed')):
            a,b=data[f'{prefix}_small'],data[f'{prefix}_fixed'];pair(a,b,same_budgets=False)
            assert np.all(b['rank_strictly_closer']>=a['rank_strictly_closer']) and np.all(b['rank_tie_count']>=a['rank_tie_count']) and np.all(b['recall'][:,:3]<=a['recall'][:,:3]+1e-12)
        for a,b,label in [('small','fixed','fixed4m_target_competition'),('fixed','current','changed_source_targets'),('small','current','total_population_change')]:contrasts.append((f'{prefix}_{label}',{f'{prefix}_{a}':-1,f'{prefix}_{b}':1}))
    contrasts.append(('source_arithmetic_bridge',dict(fine_old_fp32=-1,fine_small=1)))
    for label in ('small','current','fixed'):
        if all(f'{prefix}_{label}' in data for prefix in ('fine','coarse')):
            a,b=data[f'coarse_{label}'],data[f'fine_{label}'];pair(a,b,same_coverage=False)
            assert np.all(b['coverage']<=a['coverage']+1e-12) and np.all(b['eligible_reference_count']<=a['eligible_reference_count'])
        contrasts.append((f'partition_{label}',{f'coarse_{label}':-1,f'fine_{label}':1}))
    contrasts.append(('partition_density_interaction',dict(coarse_small=1,fine_small=-1,coarse_current=-1,fine_current=1)));result=[]
    for name,coefs in contrasts:
        absent=[k for k in coefs if k not in data]
        if absent:missing.append(dict(name=name,missing_models=absent));continue
        first=data[next(iter(coefs))];same_target=name.startswith('partition_') and name!='partition_density_interaction' or name.endswith('fixed4m_target_competition')
        for m in coefs:pair(first,data[m],same_truth=same_target,same_coverage=name.endswith('fixed4m_target_competition'),same_budgets=False)
        if name=='source_arithmetic_bridge':assert np.array_equal(data['fine_old_fp32']['eligible_reference_count'],data['fine_small']['eligible_reference_count'])
        delta=sum(c*features(data[k]) for k,c in coefs.items());families=first['query_families']
        cohorts=dict(all=np.arange(len(families)),original_source_boundary=np.flatnonzero(first['boundary']),original_source_interior=np.flatnonzero(~first['boundary']),overview_boundary=np.flatnonzero(first['overview_boundary']),overview_interior=np.flatnonzero(~first['overview_boundary']))
        cohorts.update({f'overview_window_{i}':np.flatnonzero(first['query_owner']==i) for i in range(16)})
        gs={k:profiles.mean_intervals(delta[ix],families[ix]) for k,ix in cohorts.items() if len(ix)>=30};ci=np.asarray(gs['all']['ci95_percentile'])
        gate=dict(useful_B15=bool(ci[0,0]>.005),B2000_guard=bool(ci[2,0]>=-.005),zero_B15_guard=bool(ci[6,1]<=.01)) if name in ('partition_small','partition_current','partition_fixed') else None
        result.append(dict(name=name,coefficients=coefs,inputs={m:bindings[m] for m in coefs},groups=gs,registered_utility=gate))
    immutable(out/'contrasts.json',dict(status='complete',scientific_status='partial' if missing else 'complete',registration=bind(REG),dataset=ds,reference_counts=[SMALL,COUNTS[ds]],comparisons=result,unavailable=missing,feature_names=feature_names(next(iter(data.values()))),scope='Native3D only. Matched CPUFP64 source targets for16/64window andpopulationcontrasts. Old H24 FP32bridge separate. Fixedoldtarget competition and targetreplacement separate; partition effect includes visibility/anchor/geometry. No fitting, replication orpromotion.',completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
