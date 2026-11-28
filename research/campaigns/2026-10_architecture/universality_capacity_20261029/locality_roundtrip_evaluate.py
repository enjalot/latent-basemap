"""H35 full profiles and target-by-placement interaction on training probes."""
from .common import *
from . import locality_roundtrip as study, finer_atlas_evaluate as exact, hierarchical_frames
from .hierarchy_score_ids_v3 import canonical_subtruth
from .hierarchy_seams import summary, features
from .window_population_evaluate import feature_names
from experiments.universality_capacity_20261028 import profiles, observed_training
from experiments.benchmark_20261019 import truth
import numpy as np
import sys
import time


def score(ds):
    start=time.monotonic();r=study.registry();inp=r['inputs'][ds];out=study.directory(ds)
    if not (out/'projection.json').exists():
        study.unresolved(out,'score-attempt.json','No valid placement artifact');return
    p=read(out/'projection.json');a=np.load(checked(p['arrays']));role=np.load(checked(inp['roster']))
    state=np.load(checked(inp['state']));ro=state['training_owner']
    source,support,x=study.teacher.native_support.support(ds)
    assert bind(source.role_path)==r['source_roles'][ds]
    assert study.teacher.atlas.sha_bytes(x)==read(checked(inp['prepare']))['support_sha256']
    qi=np.asarray(role['query_ids'],np.int64);ri=np.asarray(support.ids,np.int64);qo=role['owners'];pos=role['positions']
    dev,cal=role['development'],role['calibration']
    tr=observed_training.load_truth(checked(inp['truth_manifest']).parent)
    assert tr['query_ids_sha256']==truth.array_sha256(qi) and tr['reference_ids_sha256']==truth.array_sha256(ri)
    use,probe=canonical_subtruth(tr,dev,qi[dev]),canonical_subtruth(tr,cal,qi[cal])
    layouts=np.load(checked(inp['native_arrays']));finished=[]
    for model in study.MODELS:
        rm=layouts[model+'_coordinates'];density=[]
        for label in range(16):
            z=rm[ro==label].astype(np.float64);_,counts=np.unique(z,axis=0,return_counts=True)
            density.append(dict(owner=label,rows=len(z),rms_radius=float(np.sqrt(np.square(z-z.mean(0)).sum(1).mean())),
                unique_coordinates=len(counts),collision_rows=int(counts[counts>1].sum()),largest_collision=int(counts.max())))
        for method in study.METHODS:
            tag=model+'_'+method;qm=a[tag];tick=time.monotonic()
            vcal=exact.partitioned_score(qm[cal],rm,qi[cal],ri,probe,qo[cal],ro);elapsed=time.monotonic()-tick
            oracle=exact.independent_oracle(qm[cal],rm,qi[cal],ri,probe,qo[cal],ro,vcal)
            forecast=4*elapsed*len(dev)/len(cal)+30;remaining=600-(time.monotonic()-start)
            immutable(out/(tag+'-cost.json'),dict(status='admitted' if forecast<remaining else 'resource_limited',registration=bind(study.REG),
                calibration_rows=len(cal),pilot_seconds=elapsed,all16_owner_oracle=oracle,forecast_remaining_seconds=forecast,
                available_seconds=remaining,formula='4*32-cost-probe rank time*512/32+30; remaining600s shared byall4profiles',created_utc=now()))
            if forecast>=remaining:
                continue
            tick=time.monotonic();v=exact.partitioned_score(qm[dev],rm,qi[dev],ri,use,qo[dev],ro);seconds=time.monotonic()-tick
            top=v['map_top15_reference_positions'];assert (top>=0).all() and not np.any(ri[top]==qi[dev,None])
            excess=np.empty(top.shape,np.float64)
            for i in range(len(dev)):
                d=truth.source_distances(x[pos[dev[i]]],x[top[i]],'cosine')
                excess[i]=np.maximum(d.astype(np.float64)-float(use['cutoff'][i]),0)
            v.update(query_ids=qi[dev],query_families=role['families'][dev],query_owner=qo[dev],
                training_support_positions=pos[dev],inverse_budget=profiles.inverse_budgets(v),top15_source_distance_excess=excess)
            path=out/(tag+'.npz');np.savez_compressed(path,**{k:value for k,value in v.items() if isinstance(value,np.ndarray)})
            immutable(out/(tag+'.json'),dict(status='complete',registration=bind(study.REG),dataset=ds,model=model,method=method,dimension=3,
                per_query=bind(path),queries=len(dev),references=len(ri),groups=dict(all=summary(v)),density=density,
                truth_manifest=inp['truth_manifest'],projection=bind(out/'projection.json'),calibration_oracle=oracle,rank_seconds=seconds,
                validity='Same512trainingquery families andfrozen source targets; source/map self-ID exclusion, fulltie mass andall16owner dense rank oracles.',
                mechanism='Matched newtarget geometry andsame attraction reinsertion; withinmodel onlyquery placement changes. Acrossmodels bothreferencegeometry and correspondingqueryfunction change.',
                utility='Trainingdiagnostic only: all6budgets/tails/zero/coverage/inverse/sourceexcess/density. No unseenutility orpromotiongate.',
                uncertainty='Conditional2000family bootstrap onfixed equal-window trainingroster. Not population-weighted, heldout, fit/draw or simultaneous inference.',
                source_excess_arithmetic='InheritedCPUrowwiseFP32 cosine minus declaredCUDAFP32 source cutoff, as inH32.',promotion='Not assessed',completed_utc=now()))
            finished.append(tag)
    source.close()
    immutable(out/'score-attempt.json',dict(status='complete',scientific_status='complete' if len(finished)==4 else 'partial',registration=bind(study.REG),
        profiles=finished,elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def compare(ds):
    r=study.registry();inp=r['inputs'][ds];out=study.directory(ds);data={};bindings={};records=[];missing=[]
    paths={('fixed15_'+m):checked(b) for m,b in inp['baseline_profiles'].items()}
    paths.update({model+'_'+m:out/(model+'_'+m+'.json') for model in study.MODELS for m in study.METHODS})
    for key,p in paths.items():
        if p.exists():
            data[key]=dict(np.load(checked(read(p)['per_query'])));bindings[key]=bind(p)
    comparisons=[]
    for model in study.MODELS:
        for m in study.METHODS:
            comparisons.append((model+'_minus_fixed15_'+m, {'fixed15_'+m:-1,model+'_'+m:1}))
        comparisons.append((model+'_attraction_minus_fitted',{model+'_fitted':-1,model+'_attraction':1}))
        comparisons.append((model+'_placement_interaction',{'fixed15_fitted':1,'fixed15_attraction':-1,model+'_fitted':-1,model+'_attraction':1}))
    for m in study.METHODS:
        comparisons.append(('radius64_minus_fixed64_'+m,{'fixed64_'+m:-1,'radius64_'+m:1}))
    for name,weights in comparisons:
        if not all(k in data for k in weights):
            missing.append(name);continue
        first=data[next(iter(weights))]
        for key in weights:
            for field in ('query_ids','query_families','query_owner','truth_offsets','truth_ids','truth_weights','coverage','eligible_reference_count','budget_labels'):
                assert np.array_equal(first[field],data[key][field]),field
        value=sum(w*features(data[k]) for k,w in weights.items());owner=first['query_owner'];families=first['query_families']
        cohorts=dict(all=np.arange(len(value)),**{f'owner_{i}':np.flatnonzero(owner==i) for i in range(16)})
        groups={k:profiles.mean_intervals(value[ix],families[ix]) for k,ix in cohorts.items() if len(ix)>=30}
        records.append(dict(name=name,weights=weights,inputs={k:bindings[k] for k in weights},groups=groups,
            interpretation='Matched trainingdiagnostic. Interaction=(newattraction-newfitted)-(oldattraction-oldfitted), not a heldoutcausal teacher gap.'))
    mechanics=[];arrays={}
    if (out/'projection.json').exists():
        a=np.load(checked(read(out/'projection.json')['arrays']));role=np.load(checked(inp['roster']));ix=role['development'];fam=role['families'][ix];owner=role['owners'][ix]
        arrays.update(query_ids=role['query_ids'][ix],families=fam,owners=owner)
        cohorts=dict(all=np.arange(len(ix)),**{f'owner_{i}':np.flatnonzero(owner==i) for i in range(16)})
        for model in study.MODELS:
            if any(model+'_'+m not in data for m in study.METHODS):
                continue
            fitted,placed=data[model+'_fitted'],data[model+'_attraction']
            rms=np.array([v['rms_radius'] for v in read(paths[model+'_fitted'])['density']])[owner]
            radius=np.sqrt(fitted['map_top15_distance_squared'][:,-1]);valid=radius>0
            error=np.linalg.norm(a[model+'_attraction'][ix].astype(np.float64)-a[model+'_fitted'][ix].astype(np.float64),axis=1)
            retention=np.array([len(np.intersect1d(x,y))/15 for x,y in zip(fitted['map_top15_reference_positions'],placed['map_top15_reference_positions'])])
            values=np.c_[error,error/rms,retention];arrays[model]=values;arrays[model+'_fitted15_radius']=radius
            normalized=error[valid]/radius[valid]
            mechanics.append(dict(model=model,metric_order=['native_displacement','displacement_per_window_rms','stable_id_fitted_top15_retention'],
                groups=hierarchical_frames.summarize(values,fam,cohorts),zero_fitted15_radius_rows=int((~valid).sum()),
                displacement_per_fitted15_radius=(dict(rows=int(valid.sum()),mean_intervals=profiles.mean_intervals(normalized[:,None],fam[valid]),
                    quantiles=np.quantile(normalized,[0,.1,.5,.9,.95,.99,1]).tolist()) if valid.any() else None)))
        path=out/'mechanics.npz';np.savez_compressed(path,**arrays)
        immutable(out/'mechanics.json',dict(status='complete',registration=bind(study.REG),dataset=ds,per_query=bind(path),models=mechanics,
            scope='Self-excluded fitted-point displacement andmap-neighbor overlap onfixed equal-window probes. Other familymembers mayremainreferences.',completed_utc=now()))
    immutable(out/'contrasts.json',dict(status='complete',scientific_status='partial' if missing else 'complete',registration=bind(study.REG),dataset=ds,
        comparisons=records,unavailable=missing,feature_names=feature_names(next(iter(data.values()))),
        scope='Frozen512trainingprobes; bothnewtargets anddatasets. This separates conditional fitted-quality changes from insertioncompatibility changes, notunseen generalization orfit robustness.',completed_utc=now()))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
