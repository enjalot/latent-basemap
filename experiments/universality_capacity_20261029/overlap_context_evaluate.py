"""Validity, quality and movement for fixed overlapping context maps."""
from .common import *
from . import overlap_context as study,overlap_context_kernel as kernel
from . import window_population_partition_score_v2 as exact
from .hierarchy_score_ids_v3 import canonical_subtruth
from .hierarchy_seams import features,summary
from .window_population_evaluate import feature_names
from experiments.universality_capacity_20261028 import profiles,observed_training,sources
from experiments.benchmark_20261019 import truth,metrics
import numpy as np
import time


def qualify():
    start=time.monotonic();r=study.registry();checks=[];rng=np.random.default_rng(301030161)
    for name,b in r['qualifications'].items():assert read(checked(b))['status'] in ('passed','complete'),name
    for kind in ('random','duplicate','all_tied'):
        x=rng.normal(size=(512,17)).astype(np.float32);ids=(np.arange(512)*17+9).astype(np.int64);qi=ids[:32];qo=np.arange(32)%16;ro=np.arange(512)%16
        contexts=np.asarray([[min((i-j)%16,(j-i)%16)<=1 for j in range(16)] for i in range(16)])
        root=rng.normal(size=(512,2)).astype(np.float32)
        if kind=='duplicate':root[:80]=0
        if kind=='all_tied':root[:]=0
        rm={c:root*np.float32(c+1)+np.float32(c) for c in range(16)};qm={c:z[:32].copy() for c,z in rm.items()}
        tr=truth.build_truth(x[:32],x,qi,ids,'cosine');got=kernel.chart_score(qm,rm,qi,ids,tr,qo,ro,contexts);zero=0
        for row in range(32):
            chart=int(qo[row]);mask=contexts[chart,ro];sub=canonical_subtruth(tr,np.array([row]),qi[row:row+1]);single=profiles.subset(got,[row])
            dense=metrics.score_exact(qm[chart][row:row+1],rm[chart],qi[row:row+1],ids,sub,eligible_ref_mask=mask,scaled_fractions=(.0001,.001,.01))
            for key,arr in dense.items():
                if isinstance(arr,np.ndarray) and not key.startswith('map_top15_'):
                    assert np.array_equal(single[key],arr,equal_nan=True) if arr.dtype.kind in 'fc' else np.array_equal(single[key],arr),key
            candidates=np.flatnonzero(mask & (ids!=qi[row]));distance=np.zeros(len(candidates),np.float64)
            for axis in range(2):
                delta=rm[chart][candidates,axis].astype(np.float64)-np.float64(qm[chart][row,axis]);distance+=delta*delta
            order=np.lexsort((ids[candidates],distance))[:15]
            assert np.array_equal(single['map_top15_reference_positions'][0],candidates[order])
            assert np.array_equal(single['map_top15_distance_squared'][0],distance[order]);zero+=int(single['coverage'][0]==0)
        ix=np.r_[31:0:-1,0,7,7];sub=canonical_subtruth(tr,ix,qi[ix]);reordered=kernel.chart_score({c:z[ix] for c,z in qm.items()},rm,qi[ix],ids,sub,qo[ix],ro,contexts)
        exact.identical_arrays(profiles.subset(got,ix),reordered)
        checks.append(dict(kind=kind,queries=32,zero_coverage_queries=zero,all_numeric_arrays_exact=True,independent_top15_all_rows_exact=True,reorder_duplicate_exact=True))
    immutable(study.QUAL,dict(status='passed',registration=bind(study.REG),checks=checks,
        scope='Per-chart coordinate and canonical result assembly; inherited exact rank/membership kernels remain unchanged. No raw different-chart distance comparison.',elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def projection(ds,model):
    out=study.directory(ds);pre=read(out/'prepare.json');roles=np.load(checked(pre['roles']));qm={};rm={}
    if model=='root':
        # Root coordinates are inherited and independently valid, even if a
        # new anchor or local placement attempt fails.
        for c in range(16):qm[c]=roles['queries_global'];rm[c]=roles['reference_global']
        binding=pre['inherited']['overview_projection']
    else:
        branch='controls' if model=='root_anchor' else 'local';p=out/(branch+'-projection.json');v=read(p);a=np.load(checked(v['arrays']));binding=bind(p)
        for c in range(16):
            qp,rp=a[f'qpos_{c}'],a[f'rpos_{c}'];assert np.array_equal(qp,kernel.member_rows(roles['contexts'],roles['query_owner'],c));assert np.array_equal(rp,kernel.member_rows(roles['contexts'],roles['reference_owner'],c))
            qm[c]=np.zeros((5120,2),np.float32);rm[c]=np.zeros((study.N,2),np.float32)
            qm[c][qp]=a[f'queries_{model}_{c}'];rm[c][rp]=a[f'reference_{model}_{c}']
    return pre,roles,qm,rm,binding


def score_attempt(ds,model):
    r=study.registry();out=study.directory(ds)
    branch='controls' if model=='root_anchor' else 'local'
    if model!='root' and not (out/(branch+'-projection.json')).exists():
        job=f'46-overlap-context-project-{ds}-controls' if branch=='controls' else f'46-overlap-context-project_local_attempt-{ds}'
        receipt=ROOT/'jobs'/job/'receipt.json';assert receipt.exists()
        result=dict(scientific_status='unresolved',reason='No valid projection for this branch; independent root and other controls remain eligible.',projection_attempt=bind(receipt))
    else:
        score(ds,model);result=dict(scientific_status='complete',profile=bind(out/(model+'.json')))
    immutable(out/(model+'-attempt.json'),dict(status='complete',registration=bind(study.REG),dataset=ds,model=model,**result,completed_utc=now()))


def score(ds,model):
    start=time.monotonic();r=study.registry();assert model in study.MODELS;out=study.directory(ds);pre,roles,qm,rm,binding=projection(ds,model)
    qi=np.asarray(roles['query_ids'],np.int64);ri=np.asarray(roles['reference_ids'],np.int64);qo,ro=roles['query_owner'],roles['reference_owner'];contexts=roles['contexts']
    tr=observed_training.load_truth(checked(pre['source_truth']).parent)
    assert tr['query_ids_sha256']==truth.array_sha256(qi) and tr['reference_ids_sha256']==truth.array_sha256(ri)
    def calculate(ix):return kernel.chart_score({c:z[ix] for c,z in qm.items()},rm,qi[ix],ri,canonical_subtruth(tr,ix,qi[ix]),qo[ix],ro,contexts)
    cal=np.arange(4096,4352);tick=time.monotonic();calculate(cal);elapsed=time.monotonic()-tick;forecast=4*elapsed*16+60
    immutable(out/(model+'-cost.json'),dict(status='admitted' if forecast<900-(time.monotonic()-start) else 'resource_limited',registration=bind(study.REG),calibration_rows=256,pilot_seconds=elapsed,forecast_remaining_seconds=forecast,bound_seconds=900,formula='4*cal256*4096/256+60',created_utc=now()))
    assert forecast<900-(time.monotonic()-start)
    positions=np.arange(4096);tick=time.monotonic();value=calculate(positions);rank_s=time.monotonic()-tick;use=canonical_subtruth(tr,positions,qi[:4096])
    cv=np.load(checked(read(checked(pre['inherited']['coverage']))['per_query']));col=study.h11.POLICIES.index('adjacent_union')
    assert np.max(np.abs(value['coverage']-cv['coverage'][:,col]))<1e-12 and np.array_equal(value['eligible_reference_count'],cv['candidate_rows'][:,col])
    source=sources.Source(ds);reference=source.role('reference_clean',study.N);assert np.array_equal(reference.ids,ri)
    q,pos,_=study.atlas.query_pack(ds,study.atlas.registry());qx=q['vectors'][pos[:4096]];top=value['map_top15_reference_positions'];assert (top>=0).all()
    unique,inv=np.unique(top,return_inverse=True);x=reference[unique];lookup=inv.reshape(top.shape);excess=np.empty(top.shape,np.float64)
    for i in range(4096):excess[i]=np.maximum(truth.source_distances(qx[i],x[lookup[i]],'cosine').astype(np.float64)-float(use['cutoff'][i]),0)
    value.update(query_ids=qi[:4096],query_families=roles['query_families'][:4096],query_owner=qo[:4096],boundary=roles['overview_query_boundary_margin'][:4096]<.1,
        original_source_boundary=roles['query_boundary_margin'][:4096]<.1,top15_source_distance_excess=excess,inverse_budget=profiles.inverse_budgets(value))
    groups={}
    cohorts=dict(all=positions,overview_boundary=np.flatnonzero(value['boundary']),overview_interior=np.flatnonzero(~value['boundary']),original_source_boundary=np.flatnonzero(value['original_source_boundary']),original_source_interior=np.flatnonzero(~value['original_source_boundary']))
    for name,ix in cohorts.items():
        if len(ix)<30:continue
        group=summary(profiles.subset(value,ix));group['overview_window_cohorts']=group.pop('source_window_cohorts');groups[name]=group
    density=[]
    for c in range(16):
        z=np.asarray(rm[c][contexts[c,ro]],np.float64);_,counts=np.unique(z,axis=0,return_counts=True)
        density.append(dict(chart=c,rows=len(z),rms_radius=float(np.sqrt(np.square(z-z.mean(0)).sum(1).mean())),unique_coordinates=len(counts),collision_rows=int(counts[counts>1].sum()),largest_collision=int(counts.max())))
    path=out/(model+'.npz');np.savez_compressed(path,**{k:v for k,v in value.items() if isinstance(v,np.ndarray)})
    immutable(out/(model+'.json'),dict(status='complete',registration=bind(study.REG),dataset=ds,model=model,queries=4096,references=study.N,projection=binding,preparation=bind(out/'prepare.json'),
        per_query=bind(path),truth_manifest=pre['source_truth'],groups=groups,density=density,rank_seconds=rank_s,coverage_matches_h11_within_1e_minus_12=True,candidate_counts_exact=True,
        validity='Fixed same-chart query/reference coordinates, exact IDs/targets and full-source denominator. Full-population budgets retained despite restricted candidates.',
        mechanism='Controls separate expanded-context anchor insertion, jointly fitted local geometry and independent arrival optimization. More memberships/negative pools change compute and targets; independent charts do not establish learned scale sharing.',
        utility='Full six-budget quality/tail/coverage/inverse/source-excess/density profile. Complete all-context insertion and chart-version/seam movement measured separately.',
        uncertainty='Conditional2000family intervals for4096exposed development queries and fixed maps; not fit/draw replication or simultaneous intervals.',promotion='Not assessed',
        elapsed_seconds=time.monotonic()-start,source_pca_verified_rows=source.verified_rows,completed_utc=now()));source.close()


def compare(ds):
    r=study.registry();out=study.directory(ds);inp=r['inputs'][ds];bindings={'old_shared_union':inp['aligned_union_profile']};data={};missing=[];comparisons=[]
    for model in study.MODELS:
        p=out/(model+'.json')
        if p.exists():bindings[model]=bind(p)
    for name,b in bindings.items():data[name]=dict(np.load(checked(read(checked(b))['per_query'])))
    for name,coefs in [('expanded_anchors',dict(root=-1,root_anchor=1)),('local_geometry',dict(root_anchor=-1,bary=1)),('arrival_objective',dict(bary=-1,attraction=1)),('combined_context_system',dict(root=-1,attraction=1)),('system_vs_old_shared_union',dict(old_shared_union=-1,attraction=1))]:
        absent=[m for m in coefs if m not in data]
        if absent:missing.append(dict(name=name,missing_models=absent));continue
        base=data[next(iter(coefs))]
        for m in coefs:
            for key in ('query_ids','query_families','query_owner','boundary','truth_offsets','truth_ids','truth_weights','budget_labels','eligible_reference_count','requested_budget'):assert np.array_equal(base[key],data[m][key]),key
            assert np.max(np.abs(base['coverage']-data[m]['coverage']))<1e-12
        delta=sum(c*features(data[m]) for m,c in coefs.items());families=base['query_families']
        cohorts=dict(all=np.arange(4096),overview_boundary=np.flatnonzero(base['boundary']),overview_interior=np.flatnonzero(~base['boundary']))
        cohorts.update({f'overview_window_{c}':np.flatnonzero(base['query_owner']==c) for c in range(16)})
        groups={label:profiles.mean_intervals(delta[ix],families[ix]) for label,ix in cohorts.items() if len(ix)>=30};ci=np.asarray(groups['all']['ci95_percentile'])
        comparisons.append(dict(name=name,coefficients=coefs,groups=groups,useful_frontier=dict(useful_B15=bool(ci[0,0]>.005),B2000_guard=bool(ci[2,0]>=-.005),zero_B15_guard=bool(ci[6,1]<=.01))))
    immutable(out/'contrasts.json',dict(status='complete',registration=bind(study.REG),dataset=ds,inputs=bindings,comparisons=comparisons,unavailable=missing,scientific_status='partial' if missing else 'complete',feature_names=feature_names(data['old_shared_union']),
        scope='Matched fixed visibility and source denominator. Old shared-frame union comparison changes context, anchors, fit/negative pools and coordinate contract; it is a system contrast, not an isolated geometry effect.',promotion='Not assessed',completed_utc=now()))


def movement(ds):
    r=study.registry();out=study.directory(ds);p=out/'local-projection.json'
    if not p.exists():
        immutable(out/'movement.json',dict(status='complete',scientific_status='unresolved',registration=bind(study.REG),reason='No valid local projection.',completed_utc=now()));return
    pre=read(out/'prepare.json');roles=np.load(checked(pre['roles']));arr=np.load(checked(read(p)['arrays']));root,local=study.layouts(ds,'local');contexts=roles['contexts']
    old=np.load(checked(read(checked(r['inputs'][ds]['aligned_projection']))['arrays']))['queries_aligned']
    root64=root.astype(np.float64);rms=float(np.sqrt(np.square(root64-root64.mean(0)).sum(1).mean()));aligned={};transforms=[]
    for c in range(16):
        rows=kernel.member_rows(contexts,roles['training_owner'],c);_,t=study.geometry.align_charts(local[c],root[rows],np.zeros(len(rows),np.uint8));transforms.append(dict(chart=c,scale=float(t['scale'][0]),rotation=t['rotation'][0].tolist(),translation=t['translation'][0].tolist()))
        qpos=arr[f'qpos_{c}']
        for model in ('bary','attraction'):
            z=arr[f'queries_{model}_{c}'].astype(np.float64);dense=np.full((5120,2),np.nan,np.float64)
            dense[qpos]=t['scale'][0]*(z@t['rotation'][0])+t['translation'][0];aligned[(c,model)]=dense
    names=[];columns=[];owner=roles['query_owner'];n=4096
    for model in ('bary','attraction'):
        center=np.stack([aligned[(int(owner[i]),model)][i] for i in range(n)]);mean=np.empty(n);maximum=np.empty(n)
        for i in range(n):
            other=[c for c in range(16) if c!=owner[i] and contexts[c,owner[i]]];dist=np.asarray([np.linalg.norm(center[i]-aligned[(c,model)][i])/rms for c in other]);assert np.isfinite(dist).all();mean[i]=dist.mean();maximum[i]=dist.max()
        names += [model+'_root_child',model+'_mean_other_context',model+'_max_other_context',model+'_version_from_old_aligned_owner']
        columns += [np.linalg.norm(center-roles['queries_global'][:n],axis=1)/rms,mean,maximum,np.linalg.norm(center-old[:n],axis=1)/rms]
    matrix=np.stack(columns,axis=1);path=out/'movement.npz';np.savez_compressed(path,query_ids=roles['query_ids'][:n],query_families=roles['query_families'][:n],metrics=matrix)
    immutable(out/'movement.json',dict(status='complete',scientific_status='complete',registration=bind(study.REG),dataset=ds,per_query=bind(path),metric_order=names,mean_intervals=profiles.mean_intervals(matrix,roles['query_families'][:n]),quantiles=np.quantile(matrix,[.1,.5,.9,.95,.99],axis=0).T.tolist(),training_only_transforms=transforms,root_rms=rms,
        scope='Training-only similarity alignment; same-point disagreement across all required adjacent contexts and movement from the prior map version. Does not establish continuous navigation or semantic seam quality. New version movement differs from zero movement of existing coordinates when more points arrive.',completed_utc=now()))
