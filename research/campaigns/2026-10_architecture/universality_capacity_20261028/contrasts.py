"""Registered paired capacity contrasts and heldout geometry comparisons."""
from .common import *
from .jobs import spec,enqueue
from . import profiles,measurement,observed_training,main_fits
import numpy as np
import sys,time

REG=ROOT/'registrations/U2-paired-contrasts-v1.json'
CELLS=[(1000000,1024),(1000000,2048),(4000000,1024),(4000000,2048)]
CONTRASTS={'width_at_1m':[-1,1,0,0],'width_at_4m':[0,0,-1,1],
           'support_at_1024':[-1,0,1,0],'support_at_2048':[0,-1,0,1],
           'width_support_interaction':[1,-1,-1,1]}


def score_path(ds,n,w,u,policy,refs,dimension=2):
    return ROOT/('scores' if dimension==2 else 'dimension-scores')/f'{ds}-n{n}-w{w}-u{u}-{policy}-r{refs}.json'


def register():
    source_files=[__file__,profiles.__file__,measurement.__file__,observed_training.__file__]
    immutable(REG,dict(status='registered',experiment_id='UC-U2-paired-contrasts-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),sources=[bind(p) for p in source_files],
        parent=bind(main_fits.REG),contrast_order=CELLS,contrasts=CONTRASTS,
        scope='Same frozen query IDs and reference/truth contract. Separate dev, fittedA/B/C, calibration and dense-dev populations. Each space separately; no fit/draw uncertainty claim.',
        work='Wshort and Wlong width/support contrasts plus long-minus-short within each of four cells. Native16-minus2D at4M small body has the same profiles but no equal-dimensional geometric alignment.',
        inference='2000 paired source-family bootstrap resamples, seed271028. Mean recovery and zero-recovery changes at every budget, paired mean inverse-budget and per-query source-excess changes. Endpoint tail/coverage/density profiles remain linked. Intervals are conditional and not multiplicity-corrected; no discovery-count or promotion inference.',
        geometry='For each width/support pair at Wshort and Wlong, estimate reflected similarity transform only on16384 alignment-fit points; measure native and aligned radius-normalized displacement on independent16384 alignment-check. Report scale/reflection, movement quantiles and 15-neighbor overlap on the check panel. No alignment on dev or check outcomes.',
        errors='Matched top15 map-neighbor agreement and query-zero-recovery overlap at B15. Same-mean scores need not recover the same neighbors or move the same points.',
        decisions='Retain unchanged .005 useful B15 margin and full negative profile flags. Failure of a promotion-style margin is not technique-family rejection. Continuing endpoint curves prevent a convergence or irreducible-capacity claim.',
        resources=dict(each_contrast_wall_seconds=1200,threads=2,host_gib=4,disk_gib=.015,each_geometry_wall_seconds=900)))
    for ds in ['openalex','monet']:
        for policy in ['clean','serving']:
            for refs in [1000000,4000000]:
                for u in [main_fits.SHORT,main_fits.LONG]:
                    name=f'{ds}-u{u}-{policy}-r{refs}';deps=[dict(path=str(score_path(ds,n,w,u,policy,refs)),status='complete') for n,w in CELLS]
                    enqueue(spec('19-contrast-'+name,MODULE+'.contrasts',['capacity',ds,u,policy,refs],threads=2,memory=4,seconds=1200,disk=.015,
                        outputs=[ROOT/'contrasts'/(name+'.json')],card='U2',experiment='UC-U2-paired-contrasts-v1',registration=REG,sources=source_files),deps)
                for n,w in CELLS:
                    name=f'{ds}-n{n}-w{w}-{policy}-r{refs}'
                    enqueue(spec('19-work-'+name,MODULE+'.contrasts',['work',ds,n,w,policy,refs],threads=2,memory=4,seconds=600,disk=.01,
                        outputs=[ROOT/'contrasts'/('work-'+name+'.json')],card='U2',experiment='UC-U2-paired-contrasts-v1',registration=REG,sources=source_files),
                        [dict(path=str(score_path(ds,n,w,u,policy,refs)),status='complete') for u in [main_fits.SHORT,main_fits.LONG]])
        for u in [main_fits.SHORT,main_fits.LONG]:
            name=f'{ds}-u{u}-d16-minus-d2'
            enqueue(spec('19-dimension-'+name,MODULE+'.contrasts',['dimension',ds,u],threads=2,memory=4,seconds=600,disk=.01,
                outputs=[ROOT/'contrasts'/(name+'.json')],card='U4',experiment='UC-U2-paired-contrasts-v1',registration=REG,sources=source_files),
                [dict(path=str(score_path(ds,4000000,1024,u,'clean',1000000,d)),status='complete') for d in [2,16]])
            for label,coefs in list(CONTRASTS.items())[:4]:
                n1,w1=CELLS[coefs.index(-1)];n2,w2=CELLS[coefs.index(1)]
                name=f'{ds}-u{u}-{label}'
                enqueue(spec('19-geometry-'+name,MODULE+'.contrasts',['geometry',ds,u,label],threads=2,memory=4,seconds=900,disk=.01,
                    outputs=[ROOT/'geometry'/(name+'.json')],card='U1',experiment='UC-U2-paired-contrasts-v1',registration=REG,sources=source_files),
                    [dict(path=str(ROOT/'data'/ds/f'projections-n{n}-v1/complete.json'),status='complete') for n in sorted(set([n1,n2]))])


def loaded(paths):
    records=[read(p) for p in paths];arrays=[dict(np.load(checked(r['per_query']))) for r in records]
    base=arrays[0]
    for r,a in zip(records,arrays):
        assert r['status']=='complete'
        for key in ['query_ids','query_pack_positions','truth_offsets','truth_ids','truth_weights','budget_labels']:
            assert np.array_equal(a[key],base[key]),('Unpaired profile',key)
    return records,arrays


def features(a):
    inv=a['inverse_budget'];assert np.all(inv>=0),'Unreachable inverse targets need a distinct comparison, not a sentinel mean.'
    return np.concatenate([a['recall'],(a['recall']==0).astype(float),inv.astype(float),a['top15_source_distance_excess'].mean(1)[:,None]],axis=1)


def compare(ds,paths,coefs):
    records,arrays=loaded(paths);base=arrays[0]
    er=read(ROOT/'data'/ds/'evaluation-v1/complete.json');q=np.load(checked(er['queries']));pos=base['query_pack_positions'];groups={}
    for name,(a,b) in er['query_ranges'].items():
        ix=np.flatnonzero((pos>=a)&(pos<b))
        if len(ix):groups[name]=ix
    groups['dense_dev']=np.flatnonzero(np.isin(pos,q['dense_positions']))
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
            if len(weights)!=2 or weights!=[-1,1]:continue
            a,b=arrays;topa=a['map_top15_reference_positions'][ix];topb=b['map_top15_reference_positions'][ix]
            overlap=np.array([len(np.intersect1d(x,y))/15 for x,y in zip(topa,topb)])
            za=a['recall'][ix,0]==0;zb=b['recall'][ix,0]==0;union=np.count_nonzero(za|zb)
            entry[name]['agreement']=dict(mean_map_top15_overlap=float(overlap.mean()),map_top15_overlap_quantiles=np.quantile(overlap,[0,.1,.5,.9,1]).tolist(),
                zero_recovery_intersection_fraction=float(np.mean(za&zb)),zero_recovery_union_fraction=float(np.mean(za|zb)),zero_recovery_jaccard=float(np.count_nonzero(za&zb)/union) if union else None)
        result[role]=dict(queries=len(ix),families=ci['families'],contrasts=entry,uncertainty=ci['scope'])
    return dict(inputs=[bind(p) for p in paths],coefficients=coefs,groups=result,feature_order=feature_names,query_ids_sha256=hashlib.sha256(base['query_ids'].tobytes()).hexdigest())


def save(name,ds,result,question):
    immutable(ROOT/'contrasts'/(name+'.json'),dict(status='complete',experiment_id='UC-U2-paired-contrasts-v1',registration=bind(REG),dataset=ds,question=question,**result,
        validity='Paired IDs, source truth and budgets match exactly.',mechanism='Conditional comparison with unchanged controls; use curves and exposure diagnostics before identifying a capacity limit.',
        utility='All profile dimensions and endpoint reports retained.',promotion='Not assessed.',completed_utc=now()))


def capacity(ds,u,policy,refs):
    u,refs=int(u),int(refs);paths=[score_path(ds,n,w,u,policy,refs) for n,w in CELLS]
    save(f'{ds}-u{u}-{policy}-r{refs}',ds,compare(ds,paths,CONTRASTS),'Width, support and their interaction at fixed work.')


def work(ds,n,w,policy,refs):
    n,w,refs=int(n),int(w),int(refs);paths=[score_path(ds,n,w,u,policy,refs) for u in [main_fits.SHORT,main_fits.LONG]]
    save(f'work-{ds}-n{n}-w{w}-{policy}-r{refs}',ds,compare(ds,paths,{'long_minus_short':[-1,1]}),'Additional successful-update work under one common schedule.')


def dimension(ds,u):
    u=int(u);paths=[score_path(ds,4000000,1024,u,'clean',1000000,d) for d in [2,16]]
    save(f'{ds}-u{u}-d16-minus-d2',ds,compare(ds,paths,{'d16_minus_d2':[-1,1]}),'Native output dimension with fixed body/support/work; no2D display claim.')


def geometry(ds,u,label):
    from scipy.spatial import cKDTree
    u=int(u);coef=CONTRASTS[label];pairs=[CELLS[coef.index(-1)],CELLS[coef.index(1)]];models=[];bindings=[]
    for n,w in pairs:
        p=ROOT/'data'/ds/f'projections-n{n}-v1/complete.json';r=read(p);models.append(r['models'][f'w{w}-u{u}']);bindings.append(bind(p))
    a,b=models
    af=np.load(checked(a['coordinates']['alignment_fit']));bf=np.load(checked(b['coordinates']['alignment_fit']))
    ac=np.load(checked(a['coordinates']['alignment_check']));bc=np.load(checked(b['coordinates']['alignment_check']))
    fit=measurement.similarity_fit(af,bf);check=measurement.alignment_check(ac,bc,fit)
    # Same heldout IDs, deterministic stable-ID tie resolution within the panel.
    er=read(ROOT/'data'/ds/'evaluation-v1/complete.json');ids=np.load(checked(er['alignment']['alignment_check']))['ids']
    def neighbors(x):
        tree=cKDTree(x);d,ix=tree.query(x,k=17,workers=1);out=[]
        for i in range(len(x)):
            radius=float(np.nextafter(d[i,-1],np.inf));c=np.asarray(tree.query_ball_point(x[i],radius),np.int64);c=c[c!=i]
            dist=np.sum((x[c].astype(np.float64)-x[i].astype(np.float64))**2,axis=1);order=np.lexsort((ids[c],dist));out.append(c[order[:15]])
        return np.asarray(out)
    na,nb=neighbors(ac),neighbors(bc);overlap=np.asarray([len(np.intersect1d(x,y))/15 for x,y in zip(na,nb)])
    out=ROOT/'geometry';out.mkdir(exist_ok=True);name=f'{ds}-u{u}-{label}';arr=out/(name+'.npz')
    np.savez_compressed(arr,ids=ids,normalized_drift=check['normalized_drift'],native_normalized_drift=check['native_normalized_drift'],neighbor_overlap=overlap)
    immutable(out/(name+'.json'),dict(status='complete',registration=bind(REG),dataset=ds,update=u,contrast=label,projections=bindings,models=[m['model'] for m in models],
        alignment=observed_training.clean(fit),normalized_rms=check['normalized_rms'],reference_rms_radius=check['reference_rms_radius'],reflection=check['reflection'],
        native_normalized_rms=float(np.sqrt(np.mean(check['native_normalized_drift']**2))),quantile_levels=[0,.1,.5,.9,.95,.99,1],
        aligned_movement_quantiles=np.quantile(check['normalized_drift'],[0,.1,.5,.9,.95,.99,1]).tolist(),native_movement_quantiles=np.quantile(check['native_normalized_drift'],[0,.1,.5,.9,.95,.99,1]).tolist(),
        mean_neighbor_overlap=float(overlap.mean()),neighbor_overlap_quantiles=np.quantile(overlap,[0,.1,.5,.9,.95,.99,1]).tolist(),per_point=bind(arr),
        scope='Fixed fitted models; transform fitted on separate alignment-fit population. This is parameter/support sensitivity, not seed/draw universality.',completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
