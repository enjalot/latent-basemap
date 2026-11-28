"""Qualified64-owner exact scores, fixed coarse cohorts and paired effects."""
from .common import *
from . import finer_atlas as study,reference_identity_cache as cachelib
from .window_population_partition_score_v2 import GLOBAL_ARRAYS,identical_arrays
from .window_population_evaluate import groups,add_metadata,pair,feature_names
from .hierarchy_score_ids_v3 import canonical_subtruth
from .hierarchy_seams import features
from experiments.universality_capacity_20261028 import profiles,observed_training,sources
from experiments.benchmark_20261019 import metrics,map_rank_tree,truth
import numpy as np
import time


def partitioned_score(qm,rm,qi,ri,tr,qo,ro):
    qi=np.asarray(qi,np.int64);qo,ro=np.asarray(qo),np.asarray(ro)
    assert len(qi) and np.all((qo>=0)&(qo<64)) and np.all((ro>=0)&(ro<64))
    cache=cachelib.IdentityNumpy(ri);ri=cache.ids
    validate=cachelib.clone(metrics._validate_truth,np=cache,array_sha256=cache.array_sha256)
    rank=cachelib.clone(map_rank_tree.exact_map_rank_tree,np=cache,_validate_truth=validate,array_sha256=cache.array_sha256)
    score=cachelib.clone(metrics.score_exact,np=cache,_validate_truth=validate,array_sha256=cache.array_sha256)
    result={};filled=np.zeros(len(qi),bool)
    for label in np.unique(qo):
        ix=np.flatnonzero(qo==label);mask=ro==label;sub=canonical_subtruth(tr,ix,qi[ix])
        ranks=rank(qm[ix],rm,qi[ix],ri,sub,eligible_ref_mask=mask)
        value=score(qm[ix],rm,qi[ix],ri,sub,scaled_fractions=(.0001,.001,.01),rank_result=ranks,eligible_ref_mask=mask)
        flat=np.concatenate([np.arange(tr['offsets'][i],tr['offsets'][i+1]) for i in ix])
        for key,arr in value.items():
            if not isinstance(arr,np.ndarray):
                if key not in result:result[key]=arr
            elif key=='truth_offsets':result[key]=np.asarray(tr['offsets']).copy()
            elif key in GLOBAL_ARRAYS:
                if key in result:assert np.array_equal(result[key],arr),key
                else:result[key]=arr.copy()
            elif key in profiles.FLAT:
                if key not in result:result[key]=np.empty((len(tr['ids']),*arr.shape[1:]),arr.dtype)
                result[key][flat]=arr
            else:
                assert arr.ndim and len(arr)==len(ix),(key,arr.shape)
                if key not in result:result[key]=np.empty((len(qi),*arr.shape[1:]),arr.dtype)
                result[key][ix]=arr
        assert not filled[ix].any();filled[ix]=True
    assert filled.all()
    for k in ('ids','weights'):assert np.array_equal(result['truth_'+k],tr[k])
    assert np.allclose(result['excluded_mass'][:,None]+result['eligible_but_missed']+result['recall'],1,atol=1e-12,rtol=0)
    result['reference_identity_cache_hits']=cache.hits;return result


def independent_oracle(qm,rm,qi,ri,tr,qo,ro,value):
    """Dense eligible distances; every query, including zero source coverage."""
    order=np.argsort(ri,kind='stable');target=order[np.searchsorted(ri[order],tr['ids'])];assert np.array_equal(ri[target],tr['ids'])
    for i in range(len(qi)):
        pos=np.flatnonzero((ro==qo[i])&(ri!=qi[i]));distance=np.zeros(len(pos),np.float64)
        for d in range(qm.shape[1]):
            delta=rm[pos,d].astype(np.float64)-np.float64(qm[i,d]);distance+=delta*delta
        top=np.lexsort((ri[pos],distance))[:15];expected=np.full(15,-1,np.int64);dist=np.full(15,np.inf)
        expected[:len(top)]=pos[top];dist[:len(top)]=distance[top]
        assert np.array_equal(expected,value['map_top15_reference_positions'][i])
        assert np.array_equal(dist,value['map_top15_distance_squared'][i])
        assert len(pos)==value['eligible_reference_count'][i]
        lo,hi=tr['offsets'][i:i+2]
        for j in range(lo,hi):
            p=target[j];eligible=ro[p]==qo[i] and ri[p]!=qi[i]
            if not eligible:assert value['rank_strictly_closer'][j]==-1;continue
            radius=np.float64(0)
            for d in range(qm.shape[1]):
                delta=np.float64(rm[p,d])-np.float64(qm[i,d]);radius+=delta*delta
            assert value['rank_strictly_closer'][j]==np.count_nonzero(distance<radius)
            assert value['rank_tie_count'][j]==np.count_nonzero(distance==radius)
    return dict(queries=len(qi),represented_owners=len(np.unique(qo)),zero_coverage_queries=int(np.sum(value['coverage']==0)),exact_top15_positions_and_distances=True,exact_all_target_ranks=True)


def qualify():
    start=time.monotonic();study.registry();rng=np.random.default_rng(30101864);records=[]
    for dim in (2,3):
        for kind in ('random','duplicate','all_tied'):
            n=2048;ids=(rng.permutation(n)*17+5).astype(np.int64);ro=np.arange(n)%64;qi=ids[:64];qo=ro[:64]
            x=rng.normal(size=(n,19)).astype(np.float32)
            if kind=='duplicate':x[:32]=x[0]
            rm=rng.normal(size=(n,dim)).astype(np.float32);rm[:96]=0
            if kind=='all_tied':rm[:]=0
            qm=rm[:64].copy();small=truth.build_truth(x[:64],x[:1024],qi,ids[:1024],'cosine')
            fixed=dict(small,reference_ids_sha256=truth.array_sha256(ids),reference_ids_set_sha256=truth.array_sha256(np.sort(ids)))
            for count,tr in ((1024,small),(n,fixed)):
                pools=[ids[:count][ro[:count]==i] for i in qo];offsets=np.r_[0,np.cumsum([len(p) for p in pools])];kw=dict(eligible_offsets=offsets,eligible_ids=np.concatenate(pools))
                rank=map_rank_tree.exact_map_rank_tree(qm,rm[:count],qi,ids[:count],tr,**kw)
                original=metrics.score_exact(qm,rm[:count],qi,ids[:count],tr,scaled_fractions=(.0001,.001,.01),rank_result=rank,**kw)
                v=partitioned_score(qm,rm[:count],qi,ids[:count],tr,qo,ro[:count]);fields=identical_arrays(v,original)
                oracle=independent_oracle(qm,rm[:count],qi,ids[:count],tr,qo,ro[:count],v)
                dense=metrics.score_exact(qm,rm[:count],qi,ids[:count],tr,scaled_fractions=(.0001,.001,.01),**kw)
                for key in ('recall','coverage','rank_strictly_closer','rank_tie_count'):assert np.array_equal(v[key],dense[key]),key
                ix=np.r_[63:0:-1,0,7];sub=canonical_subtruth(tr,ix,qi[ix]);reordered=partitioned_score(qm[ix],rm[:count],qi[ix],ids[:count],sub,qo[ix],ro[:count]);identical_arrays(reordered,profiles.subset(v,ix))
                records.append(dict(dimensions=dim,kind=kind,reference_rows=count,exact_array_fields=fields,oracle=oracle))
    immutable(study.QUAL,dict(status='passed',registration=bind(study.REG),fixtures=records,all64owners_current_and_fixed_targets=True,
        inherited_dense_oracle_limitation='Dense metric omits top15 at zero source coverage; independent exhaustive top15/rank oracle includes every row. No fixture omitted.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def metadata(ds):
    r=study.registry();out=study.directory(ds);pre=read(out/'prepare.json');role=np.load(checked(pre['roles']));state=np.load(checked(pre['state']));old=np.load(checked(read(checked(r['inputs'][ds]['cohort_projection']))['arrays']))
    return r,out,pre,role,state,old


def score(ds,pop,model):
    start=time.monotonic();r,out,pre,role,state,old=metadata(ds);assert pop in study.POPULATIONS and model in study.MODELS;kind=study.branch(model);tag=pop+'-'+model
    projection=r['inputs'][ds]['root_projection'] if kind=='root' else bind(out/f'projection-{kind}.json');p=read(checked(projection));arrays=np.load(checked(p['arrays']))
    key='global' if kind=='root' else 'bary' if model in ('local_anchor_overview','local_bary','d3_barycenter') else 'attraction'
    n=study.SMALL if pop=='1000000' else study.LARGE;qm=arrays['queries_'+key];rm=arrays['reference_'+key][:n];qi=np.asarray(role['query_ids'],np.int64);ri=np.asarray(role['reference_ids'][:n],np.int64);qo=state['query_owner'];ro=state['reference_owner'][:n];positions=role['selected_positions']
    tk='small_truth' if pop=='1000000' else 'fixed_truth' if pop.endswith('fixed1000000') else 'current_truth';tp=checked(r['inputs'][ds][tk]);tr=observed_training.load_truth(tp.parent)
    assert tr['query_ids_sha256']==truth.array_sha256(qi) and tr['reference_ids_sha256']==truth.array_sha256(ri)
    pilot=state['calibration_pilot'];tick=time.monotonic();cal=partitioned_score(qm[pilot],rm,qi[pilot],ri,canonical_subtruth(tr,pilot,qi[pilot]),qo[pilot],ro);elapsed=time.monotonic()-tick
    witness=state['calibration_witness'];lookup=np.searchsorted(pilot,witness);assert np.array_equal(pilot[lookup],witness)
    oracle=independent_oracle(qm[witness],rm,qi[witness],ri,canonical_subtruth(tr,witness,qi[witness]),qo[witness],ro,profiles.subset(cal,lookup))
    forecast=4*elapsed*len(positions)/len(pilot)+60;bound=study.score_seconds(pop)
    immutable(out/(tag+'-cost.json'),dict(status='admitted' if forecast<bound-(time.monotonic()-start) else 'resource_limited',registration=bind(study.REG),pilot_rows=len(pilot),pilot_seconds=elapsed,independent_calibration_oracle=oracle,
        forecast_remaining_seconds=forecast,bound_seconds=bound,formula='4*calibration pilot elapsed*1024/pilotrows+60; pilotfirst256 plusfirstcalibrationquery perrepresentedfineowner',created_utc=now()))
    assert forecast<bound-(time.monotonic()-start)
    use=canonical_subtruth(tr,positions,qi[positions]);tick=time.monotonic();v=partitioned_score(qm[positions],rm,qi[positions],ri,use,qo[positions],ro);rank_s=time.monotonic()-tick
    source=sources.Source(ds);reference=source.role('reference_clean',n);assert np.array_equal(reference.ids,ri);q,pos,_=study.atlas.query_pack(ds,study.atlas.registry());qx=q['vectors'][pos[positions]]
    top=v['map_top15_reference_positions'];assert (top>=0).all();unique,inv=np.unique(top,return_inverse=True);x=reference[unique];lookup=inv.reshape(top.shape);excess=np.empty(top.shape,np.float64)
    for i in range(len(positions)):excess[i]=np.maximum(np.asarray(truth.source_distances(qx[i],x[lookup[i]],'cosine'),np.float64)-float(use['cutoff'][i]),0)
    v.update(top15_source_distance_excess=excess,inverse_budget=profiles.inverse_budgets(v));add_metadata(v,role,positions,old)
    assert np.array_equal(v['query_owner'],qo[positions]//4);v['fine_owner']=qo[positions]
    oldp=read(checked(r['inputs'][ds]['baseline_profiles'][pop][model]));oldv=dict(np.load(checked(oldp['per_query'])));pair(oldv,v,same_coverage=False)
    assert np.all(v['coverage']<=oldv['coverage']+1e-12) and np.all(v['eligible_reference_count']<=oldv['eligible_reference_count'])
    density=[]
    for label in range(64):
        z=np.asarray(rm[ro==label],np.float64);_,counts=np.unique(z,axis=0,return_counts=True);assert len(z)>15
        density.append(dict(window=label,parent=label//4,rows=len(z),rms_radius=float(np.sqrt(np.square(z-z.mean(0)).sum(1).mean())),unique_coordinates=len(counts),collision_rows=int(counts[counts>1].sum()),largest_collision=int(counts.max())))
    path=out/(tag+'.npz');np.savez_compressed(path,**{k:val for k,val in v.items() if isinstance(val,np.ndarray)})
    fine=[dict(owner=i,queries=int(np.sum(v['fine_owner']==i)),recall_mean=v['recall'][v['fine_owner']==i].mean(0).tolist(),coverage_mean=float(v['coverage'][v['fine_owner']==i].mean())) for i in np.unique(v['fine_owner'])]
    immutable(out/(tag+'.json'),dict(status='complete',registration=bind(study.REG),dataset=ds,population=pop,model=model,queries=len(positions),references=n,projection=projection,
        per_query=bind(path),truth_manifest=bind(tp),groups=groups(v),density=density,fine_owner_descriptive_only=fine,calibration_oracle=oracle,rank_seconds=rank_s,
        validity='Qualified64owner assembly/originalFP64ranks andpercellfullreferencecalibrationdenseoracle; exactoldcohorts/roles/truth; finecoverage andpayload neverexceedcoarse atsamepopulation.',
        mechanism='One nested16→64partition atunchangedoverview/support. Partitionchangesgraph/negativepool/anchors/scale/geometry/work; independentcontrols retained.',
        utility='Fullquality/tail/coverage/excess/inverse/collision/payloadprofiles andconditionalintervals. 64leafmeansdescriptive becausecountsare small.',
        uncertainty='Conditional2000family bootstrap on1024exposedfamilies/fixedmaps; notsimultaneousorfit/drawconfirmation.',promotion='Not assessed',source_pca_verified_rows=source.verified_rows,elapsed_seconds=time.monotonic()-start,completed_utc=now()));source.close()


def attempt(ds,pop,model):
    study.registry();out=study.directory(ds);kind=study.branch(model);p=out/f'projection-{kind}.json'
    if kind=='root' or p.exists():score(ds,pop,model);result=dict(scientific_status='complete',profile=bind(out/(pop+'-'+model+'.json')))
    else:result=dict(scientific_status='unresolved',reason='Required projection has no valid output; independentcontrols retained')
    immutable(out/(pop+'-'+model+'-attempt.json'),dict(status='complete',registration=bind(study.REG),**result,completed_utc=now()))


def load_cells(ds,pop):
    r=study.registry();out=study.directory(ds);data={};bindings={}
    for m in study.MODELS:
        for prefix,p in [('coarse_',checked(r['inputs'][ds]['baseline_profiles'][pop][m])),('fine_',out/(pop+'-'+m+'.json'))]:
            if p.exists():v=read(p);data[prefix+m]=dict(np.load(checked(v['per_query'])));bindings[prefix+m]=bind(p)
    return data,bindings


def compare(ds,pop):
    r,out,pre,roles,state,old=metadata(ds);data,bindings=load_cells(ds,pop);comparisons=[];missing=[]
    contrasts=[('partition_'+m,{'coarse_'+m:-1,'fine_'+m:1}) for m in study.MODELS]
    pairs=[('overview_window','local_anchor_overview','restricted_anchor'),('local_anchor_overview','local_bary','local_geometry'),('local_bary','local_attraction','arrival_2d'),('d3_barycenter','d3_attraction','arrival_3d'),('local_bary','d3_barycenter','dimension_barycenter'),('local_attraction','d3_attraction','dimension_attraction'),('overview_window','local_attraction','local_system_2d')]
    contrasts += [(name,{'fine_'+a:-1,'fine_'+b:1}) for a,b,name in pairs]
    for a,b,name in pairs[:6]:contrasts.append(('partition_interaction_'+name,{'fine_'+a:-1,'fine_'+b:1,'coarse_'+a:1,'coarse_'+b:-1}))
    for name,coefs in contrasts:
        absent=[m for m in coefs if m not in data]
        if absent:missing.append(dict(name=name,missing_models=absent));continue
        first=data[next(iter(coefs))];cross=any(m.startswith('coarse_') for m in coefs)
        for m in coefs:pair(first,data[m],same_coverage=not cross)
        delta=sum(c*features(data[m]) for m,c in coefs.items());families=first['query_families'];cohorts=dict(all=np.arange(len(families)),original_source_boundary=np.flatnonzero(first['boundary']),original_source_interior=np.flatnonzero(~first['boundary']),overview_boundary=np.flatnonzero(first['overview_boundary']),overview_interior=np.flatnonzero(~first['overview_boundary']))
        cohorts.update({f'original_overview_window_{i}':np.flatnonzero(first['query_owner']==i) for i in range(16)})
        gs={k:profiles.mean_intervals(delta[ix],families[ix]) for k,ix in cohorts.items() if len(ix)>=30};ci=np.asarray(gs['all']['ci95_percentile'])
        comparisons.append(dict(name=name,coefficients=coefs,inputs={m:bindings[m] for m in coefs},groups=gs,useful_frontier=None if 'interaction' in name else dict(useful_B15=bool(ci[0,0]>.005),B2000_guard=bool(ci[2,0]>=-.005),zero_B15_guard=bool(ci[6,1]<=.01))))
    immutable(out/(pop+'-contrasts.json'),dict(status='complete',registration=bind(study.REG),dataset=ds,population=pop,comparisons=comparisons,unavailable=missing,feature_names=feature_names(next(iter(data.values()))),scientific_status='partial' if missing else 'complete',scope='Original16owner/source-boundary cohorts fixed; no outcome-basedchoice. Finerpartitioneffects jointlychangevisibility/anchor/graph/geometry/compute. Conditionalfixedfitinference; nopromotion.',completed_utc=now()))


def density(ds):
    study.registry();out=study.directory(ds);cells=[load_cells(ds,pop) for pop in study.POPULATIONS];comparisons=[];missing=[]
    for m in study.MODELS:
        key='fine_'+m
        if any(key not in d for d,b in cells):missing.append(dict(model=m));continue
        small,current,fixed=[d[key] for d,b in cells];paths=[b[key] for d,b in cells];pair(small,fixed,same_budgets=False)
        assert np.all(fixed['rank_strictly_closer']>=small['rank_strictly_closer']) and np.all(fixed['rank_tie_count']>=small['rank_tie_count'])
        assert np.all(fixed['recall'][:,:3]<=small['recall'][:,:3]+1e-12);pair(fixed,current,same_truth=False,same_coverage=False)
        for a,b,name,pa,pb in ((small,fixed,'fixed1m_target_competition',paths[0],paths[2]),(fixed,current,'changed_source_targets',paths[2],paths[1]),(small,current,'total_population_change',paths[0],paths[1])):
            comparisons.append(dict(model=m,name=name,before=pa,after=pb,paired=profiles.mean_intervals(features(b)-features(a),b['query_families'])))
    immutable(out/'density-contrasts.json',dict(status='complete',registration=bind(study.REG),dataset=ds,comparisons=comparisons,unavailable=missing,scientific_status='partial' if missing else 'complete',scope='Samefixedfineatlas; fulltargets andfractionalbudgets retained. Monotonicity onlyfixedB15/B250/B2000; nofit/drawconfirmation.',completed_utc=now()))


def movement(ds,dim):
    dim=int(dim);r,out,pre,roles,state,old=metadata(ds);p=out/f'projection-d{dim}.json'
    if not p.exists():immutable(out/f'movement-d{dim}.json',dict(status='complete',scientific_status='unresolved',registration=bind(study.REG),reason='Missingdimensionprojection',completed_utc=now()));return
    a=np.load(checked(read(p)['arrays']));inp=r['inputs'][ds];root=np.load(checked(read(checked(inp['global_fit']))['coordinates']));rp=np.load(checked(read(checked(inp['root_projection']))['arrays']));oldfit=np.load(checked(read(checked(inp[f'old_fit_d{dim}']))['coordinates']));coarse=np.load(checked(read(checked(inp[f'old_projection_d{dim}']))['arrays']));oldowner=state['training_owner']//4
    parent=root if dim==2 else np.c_[root,np.zeros(len(root),np.float32)];_,tr=study.geometry.align_charts(oldfit,parent,oldowner);rms=float(np.sqrt(np.square(root.astype(np.float64)-root.mean(0)).sum(1).mean()));rootq=rp['queries_global'];rootq=rootq if dim==2 else np.c_[rootq,np.zeros(len(rootq),np.float32)];selected=roles['selected_positions'];values=[];names=[]
    for key,oldkey in [('bary','local'),('attraction','attraction')]:
        z=a['queries_'+key+'_aligned'];sibling=a['queries_'+key+'_sibling_aligned'];oz=study.apply_transform(coarse['queries_'+oldkey],state['query_owner']//4,tr)
        for label,val in [('root_child',np.linalg.norm(z-rootq,axis=1)),('sibling_disagreement',np.linalg.norm(z-sibling,axis=1)),('version_movement',np.linalg.norm(z-oz,axis=1))]:names.append(key+'_'+label);values.append(val[selected]/rms)
    v=np.stack(values,axis=1);path=out/f'movement-d{dim}.npz';np.savez_compressed(path,values=v,query_ids=roles['query_ids'][selected],families=roles['query_families'][selected],**{'old_alignment_'+k:val for k,val in tr.items()})
    immutable(out/f'movement-d{dim}.json',dict(status='complete',scientific_status='complete',registration=bind(study.REG),dataset=ds,dimensions=dim,metric_order=names,per_query=bind(path),root_rms=rms,mean_intervals=profiles.mean_intervals(v,roles['query_families'][selected]),quantiles=np.quantile(v,[0,.1,.5,.9,.95,.99,1],axis=0).tolist(),
        scope='Training-only similarityalignments. Fine sibling is depth6sibling, not same region pair as16ownerstudy. Versionmovement compares16→64maps; independentarrivaldrift remainszero. 3Drootz0orientation is numericalgauge. No continuous/semantic seamguarantee.',completed_utc=now()))
