"""Matched training-query profiles and insertion/geometry diagnostics for H32."""
from .common import *
from . import fitted_roundtrip_execution_v2 as study,finer_atlas_evaluate as exact,hierarchical_frames
from .hierarchy_score_ids_v3 import canonical_subtruth
from .hierarchy_seams import summary,features
from .window_population_evaluate import feature_names
from experiments.universality_capacity_20261028 import profiles,observed_training
from experiments.benchmark_20261019 import truth
import numpy as np
import sys,time


def score(ds):
    start=time.monotonic();r=study.registry();out=study.directory(ds);inp=r['inputs'][ds]
    if not (study.original_directory(ds)/'projection.json').exists():study.unresolved(out,'score-attempt.json','No valid target/placement artifact');return
    p=read(study.original_directory(ds)/'projection.json');a=np.load(checked(p['arrays']));role=np.load(checked(p['roster']))
    state=np.load(checked(inp['state']));ro=state['training_owner'];source,support,x=study.teacher.native_support.support(ds)
    qi=np.asarray(role['query_ids'],np.int64);ri=np.asarray(support.ids,np.int64);qo=role['owners'];pos=role['positions'];dev=role['development'];cal=role['calibration']
    tr=observed_training.load_truth(checked(p['truth_manifest']).parent)
    assert tr['query_ids_sha256']==truth.array_sha256(qi) and tr['reference_ids_sha256']==truth.array_sha256(ri)
    use=canonical_subtruth(tr,dev,qi[dev]);probe=canonical_subtruth(tr,cal,qi[cal]);finished=[]
    for dim in (2,3):
        rm=np.load(checked(inp[f'coordinates_d{dim}']));density=[]
        for label in range(16):
            z=rm[ro==label].astype(np.float64);_,counts=np.unique(z,axis=0,return_counts=True)
            density.append(dict(owner=label,rows=len(z),rms_radius=float(np.sqrt(np.square(z-z.mean(0)).sum(1).mean())),
                unique_coordinates=len(counts),collision_rows=int(counts[counts>1].sum()),largest_collision=int(counts.max())))
        for method in study.METHODS:
            tag=f'd{dim}_{method}';qm=a[tag];tick=time.monotonic()
            vcal=exact.partitioned_score(qm[cal],rm,qi[cal],ri,probe,qo[cal],ro);elapsed=time.monotonic()-tick
            oracle=exact.independent_oracle(qm[cal],rm,qi[cal],ri,probe,qo[cal],ro,vcal)
            forecast=4*elapsed*len(dev)/len(cal)+30;remaining=900-(time.monotonic()-start)
            immutable(out/(tag+'-cost.json'),dict(status='admitted' if forecast<remaining else 'resource_limited',registration=bind(study.REG),
                calibration_rows=len(cal),pilot_seconds=elapsed,all16_owner_oracle=oracle,forecast_remaining_seconds=forecast,
                available_seconds=remaining,formula='4*32-cost-probe rank time*512/32+30; remaining bound shared by all8 profiles',created_utc=now()))
            if forecast>=remaining:continue
            tick=time.monotonic();v=exact.partitioned_score(qm[dev],rm,qi[dev],ri,use,qo[dev],ro);seconds=time.monotonic()-tick
            top=v['map_top15_reference_positions'];assert (top>=0).all() and not np.any(ri[top]==qi[dev,None])
            excess=np.empty(top.shape,np.float64)
            for i in range(len(dev)):
                d=truth.source_distances(x[pos[dev[i]]],x[top[i]],'cosine')
                excess[i]=np.maximum(d.astype(np.float64)-float(use['cutoff'][i]),0)
            v.update(query_ids=qi[dev],query_families=role['families'][dev],query_owner=qo[dev],
                training_support_positions=pos[dev],inverse_budget=profiles.inverse_budgets(v),top15_source_distance_excess=excess)
            path=out/(tag+'.npz');np.savez_compressed(path,**{k:v for k,v in v.items() if isinstance(v,np.ndarray)})
            immutable(out/(tag+'.json'),dict(status='complete',registration=bind(study.REG),dataset=ds,dimension=dim,method=method,
                per_query=bind(path),queries=len(dev),references=len(ri),groups=dict(all=summary(v)),density=density,
                truth_manifest=p['truth_manifest'],projection=bind(study.original_directory(ds)/'projection.json'),calibration_oracle=oracle,rank_seconds=seconds,
                validity='Fixed training roster; query stable ID excluded from source and map ranks; every target tie retained and full source mass used. All16-owner exact dense rank oracles.',
                mechanism='Only query placement changes against the same fitted native reference coordinates; support, dimension-specific geometry and owner visibility frozen.',
                utility='Training diagnostic only: six budgets, tails, coverage, zero recovery, inverse budgets, source excess and fitted-reference density. No unseen-utility claim.',
                source_excess_arithmetic='Inherited CPU rowwise FP32 cosine minus declared CUDA FP32 GEMM cutoff, as in earlier profiles; arithmetic distinction retained.',
                uncertainty='Conditional2000family bootstrap on the fixed equal-window512-probe sample; not population-weighted, heldout, fit/draw or simultaneous inference.',
                promotion='Not assessed',completed_utc=now()))
            finished.append(tag)
    immutable(out/'score-attempt.json',dict(status='complete',scientific_status='complete' if len(finished)==8 else 'partial',
        registration=bind(study.REG),profiles=finished,elapsed_seconds=time.monotonic()-start,completed_utc=now()));source.close()


def compare(ds):
    r=study.registry();out=study.directory(ds);data={};bindings={};records=[];missing=[];mechanics=[];arrays={}
    for dim in (2,3):
        for m in study.METHODS:
            key=f'd{dim}_{m}';p=out/(key+'.json')
            if p.exists():data[key]=dict(np.load(checked(read(p)['per_query'])));bindings[key]=bind(p)
    comparisons=[]
    for dim in (2,3):
        comparisons += [(f'd{dim}_{m}_minus_fitted',f'd{dim}_fitted',f'd{dim}_{m}') for m in study.METHODS[1:]]
        comparisons += [(f'd{dim}_affine_minus_bary',f'd{dim}_bary',f'd{dim}_affine'),
            (f'd{dim}_attraction_minus_bary',f'd{dim}_bary',f'd{dim}_attraction')]
    comparisons += [(f'dimension_{m}',f'd2_{m}',f'd3_{m}') for m in study.METHODS]
    for name,before,after in comparisons:
        if before not in data or after not in data:missing.append(name);continue
        a,b=data[before],data[after]
        for k in ('query_ids','query_families','query_owner','truth_offsets','truth_ids','truth_weights','coverage','eligible_reference_count','budget_labels'):
            assert np.array_equal(a[k],b[k]),k
        v=features(b)-features(a);cohorts=dict(all=np.arange(len(v)),**{f'owner_{i}':np.flatnonzero(a['query_owner']==i) for i in range(16)})
        gs={k:profiles.mean_intervals(v[ix],a['query_families'][ix]) for k,ix in cohorts.items() if len(ix)>=30}
        records.append(dict(name=name,before=bindings[before],after=bindings[after],groups=gs,
            interpretation='Descriptive matched training-query effect; no promotion or unseen utility gate.'))
    p=study.original_directory(ds)/'projection.json'
    if p.exists():
        projection=read(p);placed=np.load(checked(projection['arrays']));role=np.load(checked(projection['roster']));ix=role['development'];fam=role['families'][ix];owner=role['owners'][ix]
        arrays.update(query_ids=role['query_ids'][ix],families=fam,owners=owner)
        for dim in (2,3):
            fitted=data.get(f'd{dim}_fitted')
            if fitted is None:continue
            base=f'd{dim}';fp=read(out/(base+'_fitted.json'));rms=np.array([d['rms_radius'] for d in fp['density']])[owner]
            radius=np.sqrt(fitted['map_top15_distance_squared'][:,-1]);valid=radius>0
            arrays[base+'_fitted15_radius']=radius;arrays[base+'_affine_statistics']=placed[base+'_affine_statistics'][ix]
            cohorts=dict(all=np.arange(len(ix)),**{f'owner_{i}':np.flatnonzero(owner==i) for i in range(16)})
            for m in study.METHODS[1:]:
                key=base+'_'+m
                if key not in data:continue
                error=np.linalg.norm(placed[key][ix].astype(np.float64)-placed[base+'_fitted'][ix].astype(np.float64),axis=1)
                retention=np.array([len(np.intersect1d(a,b))/15 for a,b in zip(fitted['map_top15_reference_positions'],data[key]['map_top15_reference_positions'])])
                values=np.c_[error,error/rms,retention];arrays[key+'_mechanism']=values
                normalized=error[valid]/radius[valid]
                mechanics.append(dict(dimension=dim,method=m,metric_order=['native_displacement','displacement_per_window_rms','stable_id_fitted_top15_retention'],
                    groups=hierarchical_frames.summarize(values,fam,cohorts),zero_fitted15_radius_rows=int((~valid).sum()),
                    displacement_per_fitted15_radius=(dict(rows=int(valid.sum()),mean_intervals=profiles.mean_intervals(normalized[:,None],fam[valid]),
                        quantiles=np.quantile(normalized,[0,.1,.5,.9,.95,.99,1]).tolist()) if valid.any() else None)))
        path=out/'mechanics.npz';np.savez_compressed(path,**arrays)
        immutable(out/'mechanics.json',dict(status='complete',registration=bind(study.REG),dataset=ds,per_query=bind(path),methods=mechanics,
            affine_statistic_order=study.affine.STAT_NAMES,scope='Native-coordinate reconstruction and stable-ID-selected fitted-map neighbor overlap, self excluded. Other training-family members may remain candidates. Source affine weights do not depend on output dimension.',completed_utc=now()))
    immutable(out/'contrasts.json',dict(status='complete',scientific_status='partial' if missing else 'complete',registration=bind(study.REG),dataset=ds,
        comparisons=records,unavailable=missing,feature_names=feature_names(next(iter(data.values()))) if data else [],
        scope='Both dimensions and datasets were fixed prospectively. Training points influenced fitted geometry; this is insertion/geometry compatibility, not a heldout teacher gap, causal fitted advantage, or family rejection.',completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
