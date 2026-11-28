"""Full six-cell matched support/capacity/work/density contrasts."""
from .durable_common import *
from . import profiles,fits as main_fits,analysis_primitives
from experiments.universality_capacity_20261028 import measurement,observed_training
import numpy as np
import sys,time,re
REG=ROOT/'registrations/phase-a-execution-v1.json'
SCIENCE=ROOT/'registrations/phase-a-science-v1.json'
CELLS=[(n,w) for n in [1000000,2000000,4000000] for w in [1024,2048]]
CONTRASTS=read(SCIENCE)['contrasts']


def score_path(ds,n,w,u,policy,refs):
    root=ROOT/'phase-a' if n==2000000 else PREV
    return root/'scores'/f'{ds}-n{n}-w{w}-u{u}-{policy}-r{refs}.json'


def projection_path(ds,n):
    root=ROOT/'phase-a' if n==2000000 else PREV
    return root/'data'/ds/f'projections-n{n}-v1/complete.json'


def loaded(paths):
    records=[read(p) for p in paths];arrays=[dict(np.load(checked(r['per_query']))) for r in records]
    base=arrays[0]
    for path,r,a in zip(paths,records,arrays):
        assert r['status']=='complete'
        reg=read(REG)
        if str(path) in reg['inherited_profiles']:checked(reg['inherited_profiles'][str(path)])
        else:
            producer=reg['profile_jobs'][Path(path).stem]
            receipt=read(ROOT/'jobs'/producer/'receipt.json');assert receipt['status']=='complete'
            assert bind(path) in receipt['outputs']
        match=re.fullmatch(r'(openalex|monet)-n(\d+)-w(\d+)-u(\d+)-(clean|serving)-r(\d+)\.json',Path(path).name)
        assert match
        ds,n,w,u,policy,refs=match.groups()
        assert (r['dataset'],r['training_n'],r['width'],r['update'],r['reference_policy'],r['reference_rows'])==(ds,int(n),int(w),int(u),policy,int(refs))
        assert r['evaluation']==bind(PREV/'data'/ds/'evaluation-v1/complete.json')
        assert r['truth']==bind(PREV/'data'/ds/f'truth-{policy}-v1/complete.json')
        projection=read(checked(r['projection']));model=projection['models'][f'w{w}-u{u}']
        assert model['model']==r['model'] and model['fit']==r['fit']
        fit=read(checked(r['fit']));assert fit['actual_n']==int(n) and fit['cell']['width']==int(w)
        assert fit['inference_models'][u]==r['model'] and fit['successful_updates']>=int(u)
        for key in ['dataset','reference_policy','reference_rows','truth','evaluation']:
            assert r[key]==records[0][key],('Unpaired profile identity',key)
        for key in ['query_ids','query_pack_positions','truth_offsets','truth_ids','truth_weights','budget_labels','budgets','requested_budget','actual_budget','eligible_reference_count','full_reference_count_after_self_exclusion','inverse_targets']:
            assert np.array_equal(a[key],base[key]),('Unpaired profile',key)
    return records,arrays


def features(a):
    inv=a['inverse_budget'];assert np.all(inv>=0),'Unreachable inverse targets need a distinct comparison, not a sentinel mean.'
    return np.concatenate([a['recall'],(a['recall']==0).astype(float),inv.astype(float),a['top15_source_distance_excess'].mean(1)[:,None]],axis=1)


def registered_groups(ds,pos):
    erp=PREV/'data'/ds/'evaluation-v1/complete.json';er=read(erp);q=np.load(checked(er['queries']));groups={}
    for name,(a,b) in er['query_ranges'].items():
        ix=np.flatnonzero((pos>=a)&(pos<b))
        if len(ix):groups[name]=ix
    groups['dense_dev']=np.flatnonzero(np.isin(pos,q['dense_positions']))
    cp=PREV/'data'/ds/'source-regions-v1/complete.json';cr=read(cp)
    assert cr['status']=='complete' and cr['evaluation']==bind(erp)
    labels=np.load(checked(cr['artifacts']))['query_labels'][pos];coverage={}
    for role,ix in list(groups.items()):
        counts=np.bincount(labels[ix],minlength=64)
        coverage[role]=dict(region_query_counts=counts.tolist(),eligible_regions=np.flatnonzero(counts>=30).tolist(),
            supported_queries=int(counts[counts>=30].sum()),minimum_queries=30)
        for region in np.flatnonzero(counts>=30):groups[f'{role}:source_region_{region:02d}']=ix[labels[ix]==region]
    return q,groups,dict(receipt=bind(cp),artifacts=cr['artifacts'],coverage=coverage,
        scope='Frozen64calibration-defined source regions, same endpoint threshold>=30queries per role/region. Eligibility uses identities/counts only. Paired family intervals are pointwise conditional development evidence, not simultaneous region discoveries.')


def compare(ds,paths,coefs,reference_density=False):
    if reference_density:
        records1,arrays1=loaded(paths[:6]);records2,arrays2=loaded(paths[6:])
        for key in ['query_ids','query_pack_positions','budget_labels']:
            assert np.array_equal(arrays1[0][key],arrays2[0][key]),('Unpaired density profile',key)
        records,arrays=records1+records2,arrays1+arrays2
    else:records,arrays=loaded(paths)
    base=arrays[0]
    pos=base['query_pack_positions'];q,groups,regions=registered_groups(ds,pos)
    data=np.stack([features(a) for a in arrays]);names=list(coefs);delta=np.stack([np.einsum('c,cqf->qf',np.asarray(coefs[name]),data) for name in names])
    labels=list(base['budget_labels']);feature_names=['recall:'+str(v) for v in labels]+['zero:'+str(v) for v in labels]+['inverse:'+str(v) for v in profiles.TARGETS]+['mean_top15_source_excess']
    result={}
    for role,ix in groups.items():
        if not len(ix):continue
        values=delta[:,ix,:].transpose(1,0,2).reshape(len(ix),-1)
        ci=profiles.mean_intervals(values,q['families'][pos[ix]])
        means=np.asarray(ci['mean']).reshape(len(names),-1);intervals=np.asarray(ci['ci95_percentile']).reshape(len(names),-1,2)
        entry={name:dict(features={f:dict(mean_change=float(means[i,j]),ci95_percentile=intervals[i,j].tolist()) for j,f in enumerate(feature_names)}) for i,name in enumerate(names)}
        for name,weights in coefs.items():
            weights=np.asarray(weights)
            if np.count_nonzero(weights)!=2 or sorted(weights[weights!=0].tolist())!=[-1,1]:continue
            a,b=arrays[int(np.flatnonzero(weights==-1)[0])],arrays[int(np.flatnonzero(weights==1)[0])]
            topa=a['map_top15_reference_ids'][ix];topb=b['map_top15_reference_ids'][ix]
            overlap=np.array([len(np.intersect1d(x,y))/15 for x,y in zip(topa,topb)])
            za=a['recall'][ix,0]==0;zb=b['recall'][ix,0]==0;union=np.count_nonzero(za|zb)
            entry[name]['agreement']=dict(mean_map_top15_overlap=float(overlap.mean()),map_top15_overlap_quantiles=np.quantile(overlap,[0,.1,.5,.9,1]).tolist(),
                zero_recovery_intersection_fraction=float(np.mean(za&zb)),zero_recovery_union_fraction=float(np.mean(za|zb)),zero_recovery_jaccard=float(np.count_nonzero(za&zb)/union) if union else None)
        result[role]=dict(queries=len(ix),families=ci['families'],contrasts=entry,uncertainty=ci['scope'])
    return dict(inputs=[bind(p) for p in paths],coefficients=coefs,groups=result,source_regions=regions,feature_order=feature_names,query_ids_sha256=hashlib.sha256(base['query_ids'].tobytes()).hexdigest(),
        reference_density=reference_density,truth_scope='Source truth matches within each reference population; current-truth neighborhoods change across1M/4M. Fractional budgets also change inspection count.' if reference_density else 'Exact common source truth and budget counts.',
        reachability='All compared inverse targets are reachable in these full-reference profiles. Unexpected unreachable targets stop this sentinel-free mean comparison and retain endpoint profiles for an explicit scoped analysis.')


def save(name,ds,result,question):
    immutable(ROOT/'phase-a/contrasts'/(name+'.json'),dict(status='complete',experiment_id='SB-A-2M-controls-v1',registration=bind(REG),dataset=ds,question=question,**result,
        validity='Paired query IDs and budget labels match; exact source truth and budget counts match within each reference block.' if result.get('reference_density') else 'Paired IDs, source truth and budgets match exactly.',mechanism='Conditional comparison with unchanged controls; use curves and exposure diagnostics before identifying a capacity limit.',
        utility='All profile dimensions and endpoint reports retained.',promotion='Not assessed.',completed_utc=now()))


def capacity(ds,u,policy,refs):
    u,refs=int(u),int(refs);paths=[score_path(ds,n,w,u,policy,refs) for n,w in CELLS]
    save(f'{ds}-u{u}-{policy}-r{refs}',ds,compare(ds,paths,CONTRASTS),'Width, support and their interaction at fixed work.')


def work(ds,n,w,policy,refs):
    n,w,refs=int(n),int(w),int(refs);paths=[score_path(ds,n,w,u,policy,refs) for u in [main_fits.SHORT,main_fits.LONG]]
    save(f'work-{ds}-n{n}-w{w}-{policy}-r{refs}',ds,compare(ds,paths,{'long_minus_short':[-1,1]}),'Additional successful-update work under one common schedule.')


def dose(ds,policy,refs):
    refs=int(refs);paths=[score_path(ds,n,w,round(main_fits.SHORT*n/2000000),policy,refs) for n,w in CELLS]
    save(f'dose-{ds}-{policy}-r{refs}',ds,compare(ds,paths,CONTRASTS),
        'Matched update-per-training-row dose view under the common650874 schedule; not equal work and not evidence of convergence. The2M dose equals323102 and reuses that exact state.')


def density(ds,u,policy):
    u=int(u);paths=[score_path(ds,n,w,u,policy,refs) for refs in [1000000,4000000] for n,w in CELLS]
    coefficients={label:[-int(v) for v in weights]+list(weights) for label,weights in CONTRASTS.items()}
    save(f'density-interaction-{ds}-u{u}-{policy}',ds,compare(ds,paths,coefficients,reference_density=True),
        'Change in a support/capacity contrast as frozen reference population grows from1M to4M; current source truth changes with the population. Training support and reference density remain distinct interventions.')


def geometry_pair(ds,name,left,right):
    # (training_n,width,update), with inherited reference arrays never rebuilt.
    models=[];bindings=[]
    for n,w,u in [left,right]:
        path=projection_path(ds,n);r=read(path);assert r['status']=='complete'
        assert r['dataset']==ds and r['training_n']==n and r['evaluation']==bind(PREV/'data'/ds/'evaluation-v1/complete.json')
        model=r['models'][f'w{w}-u{u}'];assert model['width']==w and model['update']==u
        fit=read(checked(model['fit']));assert fit['actual_n']==n and fit['cell']['width']==w and fit['inference_models'][str(u)]==model['model']
        models.append(model);bindings.append(bind(path))
    a,b=models
    af=np.load(checked(a['coordinates']['alignment_fit']));bf=np.load(checked(b['coordinates']['alignment_fit']))
    ac=np.load(checked(a['coordinates']['alignment_check']));bc=np.load(checked(b['coordinates']['alignment_check']))
    er=read(PREV/'data'/ds/'evaluation-v1/complete.json');ids=np.load(checked(er['alignment']['alignment_check']))['ids']
    assert len(af)==len(bf)==len(ac)==len(bc)==len(ids)==16384
    fit,check,overlap=geometry_evidence(af,bf,ac,bc,ids)
    out=ROOT/'phase-a/geometry';mkdir_durable(out);arr=out/(name+'.npz')
    values=dict(ids=ids,native_distance=check['native_distance'],neighbor_overlap=overlap)
    if check['normalized_drift'] is not None:values['normalized_drift']=check['normalized_drift']
    if check['native_normalized_drift'] is not None:values['native_normalized_drift']=check['native_normalized_drift']
    np.savez_compressed(arr,**values)
    immutable(out/(name+'.json'),dict(status='complete',registration=bind(REG),dataset=ds,contrast=name,left=left,right=right,
        projections=bindings,models=[m['model'] for m in models],alignment=observed_training.clean(fit),
        normalized_rms=check['normalized_rms'],reference_rms_radius=check['reference_rms_radius'],reflection=check['reflection'],
        alignment_status=check['alignment_status'],alignment_limitation=check['limitation'],panel_rms_radii=check['panel_rms_radii'],
        native_normalized_rms=float(np.sqrt(np.mean(check['native_normalized_drift']**2))) if check['native_normalized_drift'] is not None else None,quantile_levels=[0,.1,.5,.9,.95,.99,1],
        aligned_movement_quantiles=np.quantile(check['normalized_drift'],[0,.1,.5,.9,.95,.99,1]).tolist() if check['normalized_drift'] is not None else None,
        native_movement_quantiles=np.quantile(check['native_normalized_drift'],[0,.1,.5,.9,.95,.99,1]).tolist() if check['native_normalized_drift'] is not None else None,
        native_distance_quantiles=np.quantile(check['native_distance'],[0,.1,.5,.9,.95,.99,1]).tolist(),
        mean_neighbor_overlap=float(overlap.mean()),neighbor_overlap_quantiles=np.quantile(overlap,[0,.1,.5,.9,.95,.99,1]).tolist(),per_point=bind(arr),
        scope='Fixed models; reflected similarity fit on separate16k fit panel, movement/neighbor overlap on16k check panel. Support/parameter/work sensitivity, not seed/draw universality.',completed_utc=now()))


def geometry_evidence(af,bf,ac,bc,ids):
    arrays=[np.asarray(v,np.float64) for v in [af,bf,ac,bc]]
    assert all(np.isfinite(v).all() for v in arrays)
    radii=[float(np.sqrt(np.mean(np.sum((v-v.mean(0))**2,axis=1)))) for v in arrays]
    native=np.linalg.norm(arrays[3]-arrays[2],axis=1)
    if all(radius>0 for radius in radii[:3]):
        fit,check,overlap=analysis_primitives.geometry(af,bf,ac,bc,ids)
        check.update(alignment_status='defined',limitation=None)
    else:
        fit=None
        na,nb=analysis_primitives.neighbors(ac,ids),analysis_primitives.neighbors(bc,ids)
        overlap=np.asarray([len(np.intersect1d(x,y))/15 for x,y in zip(na,nb)])
        check=dict(alignment_status='undefined_collapsed_panel',limitation='At least one alignment-fit panel or the reference check panel has exactly zero RMS radius. Similarity or radius normalization is unidentified; native distances and exact stable-ID neighbor evidence are retained.',
            reference_rms_radius=radii[2],normalized_rms=None,normalized_drift=None,
            native_normalized_drift=native/radii[2] if radii[2]>0 else None,reflection=None)
    check.update(native_distance=native,panel_rms_radii=dict(zip(['reference_fit','candidate_fit','reference_check','candidate_check'],radii)))
    return fit,check,overlap


def geometry(ds,u,label):
    u=int(u);coef=np.asarray(CONTRASTS[label]);assert np.count_nonzero(coef)==2
    n1,w1=CELLS[int(np.flatnonzero(coef==-1)[0])];n2,w2=CELLS[int(np.flatnonzero(coef==1)[0])]
    geometry_pair(ds,f'{ds}-u{u}-{label}',(n1,w1,u),(n2,w2,u))


def geometry_work(ds,n,w):
    n,w=int(n),int(w)
    geometry_pair(ds,f'{ds}-n{n}-w{w}-long-minus-short',(n,w,main_fits.SHORT),(n,w,main_fits.LONG))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])


