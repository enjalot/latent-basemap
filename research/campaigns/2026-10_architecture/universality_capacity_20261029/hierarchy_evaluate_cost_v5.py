"""Whole-source atlas profiles; candidate exclusion never changes truth mass."""
from .common import *
from . import hierarchy_atlas as atlas
from experiments.universality_capacity_20261028 import observed_training,profiles,sources
from experiments.benchmark_20261019 import metrics,map_rank_tree,truth
import numpy as np
import sys
import time

STAGE_SECONDS=1200
MODELS=('root_all','root_window','root_local_anchors','local_window','neural_context')


def qualify():
    atlas.registry();rng=np.random.default_rng(291031)
    x=rng.normal(size=(512,23)).astype(np.float32);x/=np.linalg.norm(x,axis=1,keepdims=True)
    ids=np.arange(512,dtype=np.int64)*13+1;qi=ids[:16]
    tr=truth.build_truth(x[:16],x,qi,ids,'cosine')
    rm=rng.normal(size=(512,2));qm=rm[:16].copy();rm[:4]=0;qm[:4]=0
    ro=np.arange(512)%16;qo=ro[:16];kw=eligible(qo,ro,ids)
    a=measured_score(qm,rm,qi,ids,tr,qo,ro,True)
    b=metrics.score_exact(qm,rm,qi,ids,tr,scaled_fractions=(.0001,.001,.01),**kw)
    for k in ['recall','coverage','rank_strictly_closer','rank_tie_count','map_top15_reference_positions']:
        assert np.array_equal(a[k],b[k]),k
    ix=np.array([3,1,7]);st=subtruth(tr,ix,qi[ix])
    v=measured_score(qm[ix],rm,qi[ix],ids,st,qo[ix],ro,True)
    assert np.array_equal(v['recall'],a['recall'][ix])
    assert np.allclose(a['excluded_mass'][:,None]+a['eligible_but_missed']+a['recall'],1,atol=1e-12,rtol=0)
    immutable(ROOT/'reports/hierarchy-atlas-score-qualification-v1.json',dict(status='complete',
        registration=bind(atlas.REG),completed_utc=now(),tree_exhaustive_restricted_scoring_exact=True,
        stable_self_ids_and_coordinate_ties=True,truth_subset_reorder_exact=True,full_mass_loss_decomposition=True))


def subtruth(value,positions,ids):
    flat=np.concatenate([np.arange(value['offsets'][i],value['offsets'][i+1]) for i in positions])
    counts=np.array([value['offsets'][i+1]-value['offsets'][i] for i in positions])
    out=dict(value,offsets=np.r_[0,np.cumsum(counts)],ids=value['ids'][flat],weights=value['weights'][flat],
             cutoff=value['cutoff'][positions],eligible_counts=value['eligible_counts'][positions],
             query_ids_sha256=truth.array_sha256(ids))
    return out


def eligible(qowner,rowner,ids):
    groups=[np.asarray(ids[rowner==i],np.int64) for i in range(16)]
    counts=np.array([len(groups[i]) for i in qowner],np.int64)
    return dict(eligible_offsets=np.r_[0,np.cumsum(counts)],eligible_ids=np.concatenate([groups[i] for i in qowner]))


def measured_score(qm,rm,qi,ri,tr,qo,ro,restricted):
    kwargs=eligible(qo,ro,ri) if restricted else {}
    rank=map_rank_tree.exact_map_rank_tree(qm,rm,qi,ri,tr,**kwargs)
    return metrics.score_exact(qm,rm,qi,ri,tr,scaled_fractions=(.0001,.001,.01),rank_result=rank,**kwargs)


def score(ds,population,model):
    assert model in MODELS;start=time.monotonic();reg=atlas.registry();out=atlas.directory(ds)
    pr=read(out/'projection.json');a=np.load(checked(pr['arrays']))
    prepared=read(out/'prepare.json');router=np.load(checked(prepared['router']))
    fitted=population=='fitted';restricted=model in ['root_window','root_local_anchors','local_window']
    if fitted:
        assert model in ['root_all','root_window','local_window']
        tier=atlas.N;local=model=='local_window';f=read(out/('local-fit.json' if local else 'global-fit.json'))
        rm=np.load(checked(f['coordinates']));qm=rm[:512];ri=router['training_ids'];qi=ri[:512]
        ro=router['training_owner'];qo=ro[:512];families=router['training_families'][:512]
        tr=observed_training.load_truth(out/'truth-fitted');positions=np.arange(512)
        pilot_pos=np.arange(64);boundary=None
    else:
        tier=int(population);assert tier in atlas.TIERS
        key={'root_all':'global','root_window':'global','root_local_anchors':'root_local_anchors','local_window':'local'}.get(model)
        if model=='neural_context':
            p=read(checked(reg['datasets'][ds]['neural_projection']))['models']['w1024-u650874']['coordinates']
            qm=np.load(checked(p['queries']))[a['query_positions']]
            rm=np.load(checked(p['reference_clean']),mmap_mode='r')[:tier]
        else:
            qm=a['queries_'+key];rm=a['reference_'+key][:tier]
        qi=a['query_ids'];ri=a['reference_ids'][:tier]
        qo=a['query_owner'];ro=a['reference_owner'][:tier];families=a['query_families'][:4096]
        tr=observed_training.load_truth(out/f'truth-clean-{tier}')
        positions=np.arange(4096);pilot_pos=np.arange(4096,4352)
        boundary=a['query_boundary_margin'][:4096] < .1
    pilot_truth=subtruth(tr,pilot_pos,qi[pilot_pos]);tick=time.monotonic()
    measured_score(qm[pilot_pos],rm,qi[pilot_pos],ri,pilot_truth,qo[pilot_pos],ro,restricted)
    pilot_seconds=time.monotonic()-tick
    forecast=4*pilot_seconds*len(positions)/len(pilot_pos)+60
    tag=f'{population}-{model}'
    immutable(out/(tag+'-score-admission-cost-v5.json'),dict(status='admitted' if forecast<STAGE_SECONDS-(time.monotonic()-start) else 'resource_limited',
        registration=bind(atlas.REG),timing_role='fitted64' if fitted else 'calibration256',pilot_seconds=pilot_seconds,
        forecast_remaining_seconds=forecast,created_utc=now()))
    assert forecast<STAGE_SECONDS-(time.monotonic()-start),'Full profile forecast exceeds stage bound'
    use=subtruth(tr,positions,qi[positions]);tick=time.monotonic()
    result=measured_score(qm[positions],rm,qi[positions],ri,use,qo[positions],ro,restricted)
    rank_seconds=time.monotonic()-tick
    s=sources.Source(ds);role=s.role('train_A_1000000',tier) if fitted else s.role('reference_clean',tier)
    assert np.array_equal(role.ids,ri)
    top=result['map_top15_reference_positions'];assert (top>=0).all()
    unique,inv=np.unique(top,return_inverse=True);x=role[unique];lookup=inv.reshape(top.shape)
    if fitted:qx=role[positions]
    else:
        q,pp,ev=atlas.query_pack(ds,reg);qx=q['vectors'][pp[:4096]]
    excess=np.empty(top.shape,np.float64)
    for i in range(len(positions)):
        d=truth.source_distances(qx[i],x[lookup[i]],'cosine')
        excess[i]=np.maximum(np.asarray(d,np.float64)-float(use['cutoff'][i]),0)
    result.update(top15_source_distance_excess=excess,inverse_budget=profiles.inverse_budgets(result),
                  query_ids=qi[positions],query_families=families,query_owner=qo[positions])
    if boundary is not None:result['boundary']=boundary
    p=out/(tag+'.npz');np.savez_compressed(p,**{k:v for k,v in result.items() if isinstance(v,np.ndarray)})
    groups=dict(all=np.arange(len(positions)))
    if boundary is not None:groups.update(boundary=np.flatnonzero(boundary),interior=np.flatnonzero(~boundary))
    summaries={}
    for label,idx in groups.items():
        if len(idx)<30:continue
        part=profiles.subset(result,idx);v=metrics._summary(part);iv=part['inverse_budget']
        v['recall_uncertainty']=profiles.mean_intervals(part['recall'],families[idx])
        v['coverage_uncertainty']=profiles.mean_intervals(part['coverage'][:,None],families[idx])
        v['zero_recovery_fraction']=(part['recall']==0).mean(0).tolist()
        v['inverse_budget']=dict(targets=profiles.TARGETS.tolist(),unreachable_fraction=(iv<0).mean(0).tolist(),
            reached_only_quantiles=[np.quantile(iv[iv[:,j]>=0,j],[.1,.5,.9,.95,.99]).tolist() if (iv[:,j]>=0).any() else None for j in range(iv.shape[1])])
        v['source_window_cohorts']=metrics.score_cohorts(part,qo[positions][idx],min_queries=30)
        summaries[label]=v
    density=[]
    for label in (range(16) if restricted else [-1]):
        ix=np.flatnonzero(ro==label) if label>=0 else np.arange(len(rm))
        z=np.asarray(rm[ix],np.float64);_,count=np.unique(z,axis=0,return_counts=True)
        radius=float(np.sqrt(np.square(z-z.mean(0)).sum(1).mean()))
        density.append(dict(chart=int(label),rows=len(ix),rms_radius=radius,unique_coordinates=len(count),
                            collision_rows=int(count[count>1].sum()),largest_collision=int(count.max())))
    immutable(out/(tag+'.json'),dict(status='complete',experiment_id=reg['experiment_id'],registration=bind(atlas.REG),
        dataset=ds,population=population,model=model,queries=len(positions),references=tier,
        projection=bind(out/'projection.json'),per_query=bind(p),groups=summaries,density=density,
        source_population='reserved training support; fitted queries/self excluded' if fitted else 'frozen clean heldout prefix; dev queries excluded from chart fitting',
        truth_manifest=pr['truths']['fitted' if fitted else str(tier)]['manifest'],
        geometry_scope='Local coordinates are compared only within their named charts; there is no global-distance/RNX claim for concatenated chart frames. Root overview is a separate full map. Full six-budget, tail, coverage, source-excess and density profiles retained.',
        extra_information='Neural context uses inherited4M-trained network; descriptive contextual baseline, not matched training information.' if model=='neural_context' else 'Same65536 training support for root and local maps.',
        validity='Frozen identities/source truth, complete source ties, self exclusion and exact FP64 map-rank scoring passed.',
        mechanism='Separate unrestricted root, root-window filtering, owner-restricted root insertion and local geometry.',
        utility='Fixed-fit population-specific quality/cost profile; not a universal scale limit.',promotion='Not assessed',
        rank_seconds=rank_seconds,source_pca_verified_rows=s.verified_rows,
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    s.close()


def compare(ds,population):
    start=time.monotonic();reg=atlas.registry();out=atlas.directory(ds)
    pairs=[('root_all','root_window','window_filter'),('root_window','local_window','local_system')]
    if population!='fitted':pairs += [('root_window','root_local_anchors','insertion_rule'),('root_local_anchors','local_window','local_geometry')]
    results=[]
    for before,after,name in pairs:
        bp,ap=[out/f'{population}-{m}.json' for m in [before,after]]
        br,ar=read(bp),read(ap);b,a=[dict(np.load(checked(v['per_query']))) for v in [br,ar]]
        for key in ['query_ids','query_families','truth_offsets','truth_ids','truth_weights','budget_labels']:
            assert np.array_equal(b[key],a[key]),key
        def values(v):
            return np.c_[v['recall'],(v['recall']==0).astype(float),v['coverage'],
                         v['top15_source_distance_excess'].mean(1),(v['inverse_budget']<0).astype(float)]
        ci=profiles.mean_intervals(values(a)-values(b),a['query_families'])
        recall_ci=np.asarray(ci['ci95_percentile'])[:6]
        useful=bool(recall_ci[0,0]>.005)
        broad_ok=bool(recall_ci[2,0]>=-.005)
        zero_ok=bool(np.asarray(ci['ci95_percentile'])[6,1]<=.01)
        results.append(dict(name=name,before=bind(bp),after=bind(ap),paired=ci,
            feature_order=['recall:'+str(v) for v in a['budget_labels']]+['zero:'+str(v) for v in a['budget_labels']]+['coverage','mean_source_excess']+['unreachable:'+str(v) for v in profiles.TARGETS],
            initial_useful_frontier=dict(useful_B15=useful,B2000_guard=broad_ok,zero_B15_guard=zero_ok,
                interpretation='Exploratory per-contrast margin; not promotion and not a family rejection when unresolved or failed.'),
            geometry_identification='Same candidate owners and source15 insertion neighbors; local versus global training coordinates.' if name=='local_geometry' else 'See named control; target graph and negative populations differ between global/local layout systems.'))
    immutable(out/(population+'-contrasts.json'),dict(status='complete',registration=bind(atlas.REG),dataset=ds,
        population=population,comparisons=results,uncertainty='2000 paired family bootstrap; conditional on fixed fits and exposed development roles; not simultaneous, seed or draw uncertainty.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
