"""H26: separate visibility, anchor restriction and fitted local geometry."""
from .common import *
from . import finer_support as fine, local_support as coarse, finer_atlas_evaluate as exact, finer_exclusion as decomposition
from .window_population_evaluate import groups,add_metadata,pair,feature_names
from .hierarchy_score_ids_v3 import canonical_subtruth
from .hierarchy_seams import features
from experiments.universality_capacity_20261028 import profiles,observed_training,sources
from experiments.benchmark_20261019 import truth
import numpy as np
import sys,time

REG=ROOT/'registrations/hierarchy-window-mechanism-v1.json'
QUAL=ROOT/'reports/hierarchy-window-mechanism-qualification-v1.json'
ENROLLED=ROOT/'audits/hierarchy-window-mechanism-enrollment-v1.json'
EXPERIMENT='UC-B2-H26-window-mechanism-v1'
POPULATIONS=('1000000',)
VARIANTS=('visibility','restricted_anchors')
N=1000000
atlas=fine.atlas


def directory(ds):return ROOT/'hierarchy'/ds/'window-mechanism-v1'

def registry():
    r=read(REG)
    for b in r['sources']:checked(b)
    return r


def metadata(ds):
    r=registry();inp=r['inputs'][ds];out=directory(ds);out.mkdir(parents=True,exist_ok=True);pre=read(checked(inp['prepare']));state=np.load(checked(pre['state']));role=np.load(checked(pre['roles']))
    root=np.load(checked(read(checked(inp['root_projection']))['arrays']));cohort=np.load(checked(read(checked(inp['cohort_projection']))['arrays']))
    assert np.array_equal(state['query_owner']//4,root['query_owner']) and np.array_equal(state['reference_owner']//4,root['reference_owner'])
    return r,out,pre,role,state,root,cohort


def qualify():
    r=registry()
    for b in r['inherited_qualifications'].values():assert read(checked(b))['status']=='passed'
    rng=np.random.default_rng(301026);n=64*160;owner=np.repeat(np.arange(64),160);x=rng.normal(size=(n,23)).astype(np.float32);x/=np.linalg.norm(x,axis=1,keepdims=True);ids=rng.permutation(n).astype(np.int64)*19+3
    rows=np.arange(64)*160;qx=x[rows];qi=ids[rows];qo=np.arange(64);candidates=np.stack([np.flatnonzero(owner==i)[:143] for i in range(64)]);coarse_z=rng.normal(size=(n,3)).astype(np.float32);fine_z=rng.normal(size=(n,3)).astype(np.float32)
    nn,dd=fine.fine.local_search(x,qx,ids,qi,owner,qo);records=[]
    for name,layout in [('coarse_geometry',coarse_z),('fine_geometry',fine_z)]:
        before=atlas.sha_bytes(layout);z,stats=fine.place(x,ids,layout,owner,qx,qi,qo,candidates,r);direct,s=fine.kernel.place(layout,nn,dd,qo,candidates,r['kernel']['a'],r['kernel']['b'],0.)
        assert np.array_equal(z,direct) and np.array_equal(stats,s)
        for ix in (np.arange(63,-1,-1),np.array([0]),np.r_[32:64,0:32,0]):
            zz,ss=fine.place(x,ids,layout,owner,qx[ix],qi[ix],qo[ix],candidates,r);assert np.array_equal(zz,z[ix]) and np.array_equal(ss,stats[ix])
        assert atlas.sha_bytes(layout)==before
        records.append(dict(geometry=name,all64_owners=True,common_anchor_neighbors_exact=True,permutation_singleton_duplicate_exact=True,layout_unchanged=True))
    immutable(QUAL,dict(status='passed',registration=bind(REG),checks=records,inherited_qualification=r['inherited_qualifications'],scope='Arbitrary coarse/fine coordinates with identical64owner insertion anchors. Inherited exhaustive64owner rank and fractional-tie accounting qualifications. No scientific replicate.',completed_utc=now()))


def project(ds):
    start=time.monotonic();r,out,pre,role,state,root,cohort=metadata(ds);assert read(QUAL)['status']=='passed';inp=r['inputs'][ds]
    source,support,x=coarse.native_support.support(ds);assert atlas.sha_bytes(x)==pre['support_sha256'] and source.source_bindings==pre['source_bindings'];assert np.array_equal(support.ids,state['training_ids'])
    q,pos,_=atlas.query_pack(ds,atlas.registry());qx=q['vectors'][pos];qi=role['query_ids'];ref=source.role('reference_clean',N);assert np.array_equal(q['ids'][pos],qi) and np.array_equal(ref.ids,role['reference_ids'][:N])
    owner=state['training_owner'];qo=state['query_owner'];ro=state['reference_owner'][:N];layout=np.load(checked(read(checked(inp['coarse_fit']))['coordinates']));before=atlas.sha_bytes(layout)
    assert layout.shape==(262144,3) and np.array_equal(owner//4,np.load(checked(read(checked(inp['coarse_prepare']))['state']))['training_owner'])
    nn,dd=fine.fast.nearest(qx,x[:65536],qi,support.ids[:65536]);rq=fine.geometry.interpolation(state['root_training'][:65536],nn,dd)
    assert np.array_equal(rq,root['queries_global']) and np.array_equal(fine.spatial.route(rq,state,6)-64,qo)
    def request(v,ids,labels):return fine.place(x,support.ids,layout,owner,v,ids,labels,state['negative_candidates'],r)[0]
    bulk=np.tile(np.arange(4096,5120),16);times=[]
    for repeat in range(2):
        tick=time.monotonic();z=request(qx[bulk],qi[bulk],qo[bulk]);times.append(time.monotonic()-tick)
        if repeat:assert np.array_equal(z,previous)
        previous=z
    oldio=read(checked(inp['root_projection']))['source_read_seconds'];forecast=4*times[-1]*(N+len(qi))/len(bulk)+2*oldio*N/4000000+120;remaining=900-(time.monotonic()-start);cost=out/'projection-cost.json'
    immutable(cost,dict(status='admitted' if forecast<remaining else 'resource_limited',registration=bind(REG),cold_warm_seconds=times,inherited4m_source_seconds=oldio,forecast_remaining_seconds=forecast,available_seconds=remaining,formula='4*warm16384 placement*(1M+5120)/16384+2*inherited4MsourceIO/4+120',scope='Construction cost; reference root coordinates/owners already inherited. No whole-serving latency claim.',created_utc=now()))
    if forecast>=remaining:
        immutable(out/'projection-attempt.json',dict(status='complete',scientific_status='unresolved',registration=bind(REG),cost=bind(cost),reason='Registered construction cost gate',completed_utc=now()));source.close();return
    qm=request(qx,qi,qo)
    for ix in (np.arange(63,-1,-1),np.array([0]),np.r_[32:64,0:32,0]):assert np.array_equal(request(qx[ix],qi[ix],qo[ix]),qm[ix])
    rm=np.empty((N,3),np.float32);order=np.argsort(ref.rows,kind='stable');load_s=place_s=0.;digest=hashlib.sha256()
    for begin in range(0,N,20000):
        ix=order[begin:begin+20000];tick=time.monotonic();v=ref[ix];load_s+=time.monotonic()-tick;digest.update(ix.tobytes());digest.update(v.tobytes());tick=time.monotonic();rm[ix]=request(v,ref.ids[ix],ro[ix]);place_s+=time.monotonic()-tick
        assert np.isfinite(rm[ix]).all()
        if begin%200000==0:write(out/'projection-live.json',dict(rows_completed=begin+len(ix),references=N,source_read_seconds=load_s,placement_seconds=place_s,updated_utc=now()))
    ix=np.array([0,999999,10000,0]);assert np.array_equal(request(ref[ix],ref.ids[ix],ro[ix]),rm[ix]);assert atlas.sha_bytes(layout)==before
    path=out/'projection.npz';np.savez_compressed(path,queries_restricted_anchors=qm,reference_restricted_anchors=rm)
    loaded=np.load(path);assert np.array_equal(loaded['queries_restricted_anchors'],qm) and np.array_equal(loaded['reference_restricted_anchors'],rm)
    immutable(out/'projection.json',dict(status='complete',registration=bind(REG),dataset=ds,arrays=bind(path),references=N,queries=len(qi),reference_ids_sha256=truth.array_sha256(np.asarray(ref.ids,np.int64)),query_ids_sha256=truth.array_sha256(np.asarray(qi,np.int64)),source_stream_sha256=digest.hexdigest(),source_read_seconds=load_s,placement_seconds=place_s,source_pca_verified_rows=source.verified_rows,query_root_and_fine_owner_exact=True,singleton_reorder_duplicate_reload_exact=True,coarse_fit_unchanged=True,scope='Existing16window native3D fitted coordinates; only restrict insertion anchors to nested64leaf. Existing reference roots/owners reused; construction timings omit their inherited work. Samefineanchors/rule asH24, different frozenlayout.',elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    immutable(out/'projection-attempt.json',dict(status='complete',scientific_status='complete',registration=bind(REG),projection=bind(out/'projection.json'),completed_utc=now()));source.close()


def score(ds,pop,variant):
    start=time.monotonic();assert pop in POPULATIONS and variant in VARIANTS;r,out,pre,role,state,root,cohort=metadata(ds);tag=pop+'-'+variant
    inp=r['inputs'][ds];n=N
    if variant=='visibility':projection=inp['coarse_retention'];coordinate_arrays=inp['coarse_arrays'];a=np.load(checked(coordinate_arrays));qm,rm=a['queries_dense'],a['reference_dense']
    else:projection=bind(out/'projection.json');coordinate_arrays=read(checked(projection))['arrays'];a=np.load(checked(coordinate_arrays));qm,rm=a['queries_restricted_anchors'],a['reference_restricted_anchors']
    assert rm.shape==(N,3) and qm.shape==(5120,3)
    qi=np.asarray(role['query_ids'],np.int64);ri=np.asarray(role['reference_ids'][:n],np.int64);qo,ro=state['query_owner'],state['reference_owner'][:n];selected=role['selected_positions']
    tk='small_truth' if pop=='1000000' else 'fixed_truth' if pop.endswith('fixed1000000') else 'current_truth';tp=checked(r['inputs'][ds][tk]);tr=observed_training.load_truth(tp.parent)
    assert tr['query_ids_sha256']==truth.array_sha256(qi) and tr['reference_ids_sha256']==truth.array_sha256(ri)
    pilot,witness=state['calibration_pilot'],state['calibration_witness'];assert len(witness)==64;tick=time.monotonic()
    vcal=exact.partitioned_score(qm[pilot],rm,qi[pilot],ri,canonical_subtruth(tr,pilot,qi[pilot]),qo[pilot],ro);elapsed=time.monotonic()-tick;ix=np.searchsorted(pilot,witness);assert np.array_equal(pilot[ix],witness)
    oracle=exact.independent_oracle(qm[witness],rm,qi[witness],ri,canonical_subtruth(tr,witness,qi[witness]),qo[witness],ro,profiles.subset(vcal,ix));forecast=4*elapsed*len(selected)/len(pilot)+60;bound=600 if n==1000000 else 1800;remaining=bound-(time.monotonic()-start)
    immutable(out/(tag+'-cost.json'),dict(status='admitted' if forecast<remaining else 'resource_limited',registration=bind(REG),pilot_rows=len(pilot),pilot_seconds=elapsed,full_reference_all64_owner_oracle=oracle,forecast_remaining_seconds=forecast,available_seconds=remaining,formula='4*first256cal-plus-each64owner pilot*1024/pilotrows+60',created_utc=now()));assert forecast<remaining
    use=canonical_subtruth(tr,selected,qi[selected]);tick=time.monotonic();v=exact.partitioned_score(qm[selected],rm,qi[selected],ri,use,qo[selected],ro);rank_s=time.monotonic()-tick
    source=sources.Source(ds);ref=source.role('reference_clean',n);assert np.array_equal(ref.ids,ri);q,pos,_=atlas.query_pack(ds,atlas.registry());qx=q['vectors'][pos[selected]]
    top=v['map_top15_reference_positions'];assert (top>=0).all();unique,inverse=np.unique(top,return_inverse=True);x=ref[unique];lookup=inverse.reshape(top.shape);excess=np.empty(top.shape,np.float64)
    for i in range(len(selected)):excess[i]=np.maximum(np.asarray(truth.source_distances(qx[i],x[lookup[i]],'cosine'),np.float64)-float(use['cutoff'][i]),0)
    v.update(top15_source_distance_excess=excess,inverse_budget=profiles.inverse_budgets(v));add_metadata(v,role,selected,cohort);assert np.array_equal(v['query_owner'],qo[selected]//4);v['fine_owner']=qo[selected]
    old=read(checked(inp['fine_profile']));oldv=dict(np.load(checked(old['per_query'])));pair(oldv,v)
    assert np.array_equal(v['fine_owner'],oldv['fine_owner']) and np.array_equal(v['eligible_reference_count'],oldv['eligible_reference_count'])
    density=[]
    for owner in range(64):
        z=np.asarray(rm[ro==owner],np.float64);_,counts=np.unique(z,axis=0,return_counts=True)
        density.append(dict(window=owner,parent=owner//4,rows=len(z),rms_radius=float(np.sqrt(np.square(z-z.mean(0)).sum(1).mean())),unique_coordinates=len(counts),collision_rows=int(counts[counts>1].sum()),largest_collision=int(counts.max())))
    path=out/(tag+'.npz');np.savez_compressed(path,**{k:x for k,x in v.items() if isinstance(x,np.ndarray)})
    fine=[dict(owner=int(i),queries=int(np.sum(v['fine_owner']==i)),recall_mean=v['recall'][v['fine_owner']==i].mean(0).tolist(),coverage_mean=float(v['coverage'][v['fine_owner']==i].mean())) for i in np.unique(v['fine_owner'])]
    immutable(out/(tag+'.json'),dict(status='complete',registration=bind(REG),dataset=ds,population=pop,variant=variant,dimension=3,queries=len(selected),references=n,projection=projection,coordinate_arrays=coordinate_arrays,per_query=bind(path),truth_manifest=bind(tp),groups=groups(v),density=density,fine_owner_descriptive_only=fine,calibration_oracle=oracle,rank_seconds=rank_s,
        validity='Same H18 fine owners, full-source targets and denominator; coverage/payload exact. Qualified FP64 map ranks and every64-owner full-reference calibration oracle.',mechanism='Visibility-only retains exactcoarsecoordinates; restricted_anchors retains coarsefittedgeometry butusesfineanchors. Bothusefine64visibility; finalfinegeometryprofile inheritedseparately.',utility='Full six-budget/tail/coverage/inverse/source-excess/density/cohort profile.',uncertainty='Conditional2000family bootstrap on1024exposed families and fixed fits; no fit/draw or simultaneous inference.',promotion='Not assessed',source_pca_verified_rows=source.verified_rows,elapsed_seconds=time.monotonic()-start,completed_utc=now()));source.close()


def attempt(ds,pop,variant):
    registry();out=directory(ds)
    if variant=='visibility' or (out/'projection.json').exists():score(ds,pop,variant);result=dict(scientific_status='complete',profile=bind(out/(pop+'-'+variant+'.json')))
    else:result=dict(scientific_status='unresolved',reason='No valid restricted-anchor projection after bounded construction attempt')
    immutable(out/(pop+'-'+variant+'-attempt.json'),dict(status='complete',registration=bind(REG),**result,completed_utc=now()))


def compare(ds):
    start=time.monotonic();r,out,pre,role,state,root,cohort=metadata(ds);inp=r['inputs'][ds]
    paths=dict(coarse=checked(inp['coarse_profile']),visibility=out/'1000000-visibility.json',restricted_anchors=out/'1000000-restricted_anchors.json',fine=checked(inp['fine_profile']))
    data={};bindings={}
    for name,p in paths.items():
        if p.exists():data[name]=dict(np.load(checked(read(p)['per_query'])));bindings[name]=bind(p)
    result=[];missing=[];arrays={};coefs=[('visibility_only','coarse','visibility'),('anchor_restriction','visibility','restricted_anchors'),('fitted_geometry','restricted_anchors','fine'),('local_construction','visibility','fine'),('total_partition','coarse','fine')]
    for name,old,new in coefs:
        if any(k not in data for k in (old,new)):missing.append(name);continue
        a,b=data[old],data[new];pair(a,b,same_coverage=old!='coarse')
        assert np.all(b['coverage']<=a['coverage']+1e-12) and np.all(b['eligible_reference_count']<=a['eligible_reference_count'])
        if old!='coarse':assert np.array_equal(a['eligible_reference_count'],b['eligible_reference_count']) and np.array_equal(a['fine_owner'],b['fine_owner'])
        accounting=decomposition.decompose(a,b)
        if name=='visibility_only':
            keep=b['rank_strictly_closer']>=0
            assert np.all(b['rank_strictly_closer'][keep]<=a['rank_strictly_closer'][keep]) and np.all(b['rank_tie_count'][keep]<=a['rank_tie_count'][keep])
            assert np.all(accounting['shared_loss']<1e-12)
        delta=features(b)-features(a);families=a['query_families'];cohorts=dict(all=np.arange(len(families)),source_boundary=np.flatnonzero(a['boundary']),source_interior=np.flatnonzero(~a['boundary']),overview_boundary=np.flatnonzero(a['overview_boundary']),overview_interior=np.flatnonzero(~a['overview_boundary']))
        cohorts.update({f'original_overview_window_{i}':np.flatnonzero(a['query_owner']==i) for i in range(16)})
        gs={k:profiles.mean_intervals(delta[ix],families[ix]) for k,ix in cohorts.items() if len(ix)>=30};ci=np.asarray(gs['all']['ci95_percentile']);ag={k:profiles.mean_intervals(accounting['features'][ix],families[ix]) for k,ix in cohorts.items() if len(ix)>=30}
        arrays[name+'_features']=delta;arrays[name+'_gain_loss']=accounting['features']
        result.append(dict(name=name,before=bindings[old],after=bindings[new],groups=gs,gain_loss_groups=ag,gain_loss_feature_names=accounting['feature_names'],registered_utility=dict(useful_B15=bool(ci[0,0]>.005),B2000_guard=bool(ci[2,0]>=-.005),zero_B15_guard=bool(ci[6,1]<=.01))))
    if all(k in data for k in paths):
        telescoped=sum(features(data[b])-features(data[a]) for a,b in [('coarse','visibility'),('visibility','restricted_anchors'),('restricted_anchors','fine')]);assert np.allclose(telescoped,features(data['fine'])-features(data['coarse']),atol=1e-12,rtol=0)
    first=next(iter(data.values()));path=out/'contrasts.npz';np.savez_compressed(path,query_ids=first['query_ids'],query_families=first['query_families'],**arrays)
    immutable(out/'contrasts.json',dict(status='complete',scientific_status='partial' if missing else 'complete',registration=bind(REG),dataset=ds,references=N,per_query=bind(path),comparisons=result,unavailable=missing,feature_names=feature_names(first),validity='Same roles/targets/full-denominator budgets, qualified64owner rank oracles, exacteligibility and fractional-tie gain/loss identities. Visibility-only retains coordinates and cannotworsen retainedtarget ranks.',mechanism='Sequential A16geometry+16visibility → Bsamegeometry+64visibility → Ccoarsegeometry+64anchors+64visibility → Dfinegeometry+64anchors+64visibility. Geometry intervention includesfittinggraph/population/negativepool, notpureparametercapacity. Sequentialeffects dependonthisfixedorder, notcompletefactorial.',utility='Original sixbudget profiles/coverage/tails/density and unchanged useful-effect guards, conditional2000familyintervals. No productionpromotion.',limits='Only1Mclean/exposedfamilies, native3D, onefrozenrecipe permap. No new seam-continuity/whole-serving/static-index claim. Constructioncost disclosed separately; H24geometryseams andinsertioncostremain inheritedcontext.',elapsed_seconds=time.monotonic()-start,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
