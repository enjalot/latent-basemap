"""Paired global capacity/dimension interaction and bounded density extension."""
from .common import *
from . import capacity_dimension as study, evaluate, density
from experiments.universality_capacity_20261028 import profiles, contrasts, sources, multiscale_panel, measurement
import numpy as np
import sys
import time
import math

ORDER=['w1024_d2','w2048_d2','w1024_d3','w2048_d3']
COEFFICIENTS={'width_2d':[-1,1,0,0],'width_3d':[0,0,-1,1],
              'dimension_small':[-1,0,1,0],'dimension_medium':[0,-1,0,1],
              'width_dimension_interaction':[1,-1,-1,1]}


def paths(ds,u):
    return [PREV/'scores'/f'{ds}-n4000000-w{w}-u{u}-clean-r1000000.json' for w in (1024,2048)]+[
        ROOT/'scores'/f'{ds}-A4000000-w{w}-d3-s42-u{u}.json' for w in (1024,2048)]


def paired(arrays):
    for a in arrays[1:]:
        for key in ('query_ids','query_pack_positions','truth_offsets','truth_ids','truth_weights','budget_labels'):
            assert np.array_equal(a[key],arrays[0][key]),key


def feature_names(a):
    return ['recall:'+str(v) for v in a['budget_labels']]+['zero:'+str(v) for v in a['budget_labels']]+[
        'inverse:'+str(v) for v in profiles.TARGETS]+['mean_top15_source_excess']


def factorial(ds,u):
    started=time.monotonic();u=int(u);study.validate();pp=paths(ds,u)
    records,arrays=contrasts.loaded(pp);features=np.stack([contrasts.features(a) for a in arrays])
    erp=PREV/'data'/ds/'evaluation-v1/complete.json';er=read(erp);q=np.load(checked(er['queries']))
    pos=arrays[0]['query_pack_positions'];families=q['families'][pos]
    cp=PREV/'data'/ds/'source-regions-v1/complete.json';cr=read(cp);labels=np.load(checked(cr['artifacts']))['query_labels'][pos]
    out=[]
    for name,coeff in COEFFICIENTS.items():
        delta=np.tensordot(np.asarray(coeff),features,axes=(0,0));groups={}
        for role,(lo,hi) in er['query_ranges'].items():
            ix=np.flatnonzero((pos>=lo)&(pos<hi))
            if len(ix):groups[role]=profiles.mean_intervals(delta[ix],families[ix])
        lo,hi=er['query_ranges']['dev'];dev=np.flatnonzero((pos>=lo)&(pos<hi));cohorts={}
        for k in np.unique(labels[dev]):
            ix=dev[labels[dev]==k]
            if len(ix)>=30:cohorts[str(int(k))]=dict(queries=len(ix),**profiles.mean_intervals(delta[ix],families[ix]))
        out.append(dict(name=name,coefficients=coeff,groups=groups,source_regions=cohorts))
    immutable(ROOT/'reports'/f'capacity-factorial-{ds}-u{u}.json',dict(status='complete',registration=bind(study.REG),
        dataset=ds,update=u,reference_rows=1000000,order=ORDER,profiles=[bind(p) for p in pp],
        feature_names=feature_names(arrays[0]),comparisons=out,evaluation=bind(erp),source_regions=bind(cp),
        validity='All four cells share exact query, truth and budget identities.',
        mechanism='Paired width effects, dimension effects and their difference of differences at fixed support/update work. Width changes compute; no same-compute claim.',
        uncertainty='Conditional source-family bootstrap on fixed exposed roles; no fit/draw uncertainty or simultaneous inference.',
        utility='Endpoint reports retain full tails, zero recovery, inverse reachability, source excess and collisions.',
        promotion='Not assessed.',elapsed_seconds=time.monotonic()-started,completed_utc=now()))


def geometry(ds):
    started=time.monotonic();study.validate()
    erp=PREV/'data'/ds/'evaluation-v1/complete.json';er=read(erp)
    pack=np.load(checked(er['alignment']['alignment_check']));x=pack['vectors'].astype(np.float64)
    x/=np.linalg.norm(x,axis=1,keepdims=True)
    roles=read(PREV/'data'/ds/'roles.json');rows=np.load(checked(roles['records']['alignment_check']['selector']))
    comp=np.load(PREV/'data'/ds/'components.u32.npy',mmap_mode='r');families=np.asarray(comp[rows])[:1024]
    oldp=PREV/'data'/ds/'projections-n4000000-v1/complete.json';old=read(oldp)
    projected=[old['models'][f'w{w}-u650874'] for w in (1024,2048)]
    projection_paths=[oldp,oldp]
    for w in (1024,2048):
        p=SECONDARY/'projections'/f'{ds}-A4000000-w{w}-d3-s42'/'complete.json'
        projected.append(read(p)['models']['650874']);projection_paths.append(p)
    values=[];rank_correlation=[];ties=[];bindings=[];inherited=[]
    for i,m in enumerate(projected):
        b=m['coordinates']['alignment_check'];bindings.append(b)
        if i<2:
            p=PREV/'reports'/f'multiscale-panel-{ds}-n4000000-w{(1024,2048)[i]}-d2-u650874-v1.json'
            v=read(p);a=np.load(checked(v['per_query']))
            assert v['inputs']['coordinates']==b
            assert np.array_equal(a['query_ids'],pack['ids'][:1024]) and np.array_equal(a['query_families'],families)
            values.append(a['metrics']);rank_correlation.append(a['rank_spearman']);ties.append(a['boundary_tied']);inherited.append(bind(p))
        elif i==2:
            p=ROOT/'reports'/f'geometry-{ds}-A4000000-w1024-d3-s42.json';v=read(p);a=np.load(checked(v['per_query']))
            assert v['projection']==bind(projection_paths[i])
            assert np.array_equal(a['query_ids'],pack['ids'][:1024]) and np.array_equal(a['query_families'],families)
            np.testing.assert_array_equal(a['baseline'],values[0])
            values.append(a['candidate']);rank_correlation.append(a['rank_spearman'][1]);ties.append(a['boundary_tied'][1]);inherited.append(bind(p))
        else:
            z=np.load(checked(b)).astype(np.float64);assert len(x)==len(z)==16384
            v,rho,tie,count=multiscale_panel.measure(x,z,1024)
            values.append(v);rank_correlation.append(rho);ties.append(tie)
    values=np.stack(values);out=[]
    for name,c in COEFFICIENTS.items():
        delta=np.tensordot(np.asarray(c),values,axes=(0,0))
        out.append(dict(name=name,coefficients=c,paired=profiles.mean_intervals(delta.reshape(1024,-1),families)))
    # Same-dimensional frame changes use an independent training alignment role.
    movement={}
    for dim,a,b in ((2,0,1),(3,2,3)):
        z0=np.load(checked(projected[a]['coordinates']['alignment_fit']))
        z1=np.load(checked(projected[b]['coordinates']['alignment_fit']))
        transform=measurement.similarity_fit(z0,z1)
        z0=np.load(checked(bindings[a]));z1=np.load(checked(bindings[b]));m=measurement.alignment_check(z0,z1,transform)
        movement[str(dim)]=dict(normalized_rms=m['normalized_rms'],reflection=m['reflection'],
            quantiles=np.quantile(m['normalized_drift'],[0,.1,.5,.9,.95,.99,1]).tolist(),
            native_quantiles=np.quantile(m['native_normalized_drift'],[0,.1,.5,.9,.95,.99,1]).tolist())
    dest=ROOT/'reports'/f'capacity-geometry-{ds}.npz'
    np.savez_compressed(dest,values=values,rank_spearman=np.asarray(rank_correlation),boundary_tied=np.asarray(ties),query_ids=pack['ids'][:1024],families=families,ks=multiscale_panel.KS)
    immutable(ROOT/'reports'/f'capacity-geometry-{ds}.json',dict(status='complete',registration=bind(study.REG),dataset=ds,
        order=ORDER,projection_manifests=[bind(p) for p in projection_paths],coordinates=bindings,inherited_measurements=inherited,per_query=bind(dest),
        ks=multiscale_panel.KS.tolist(),metric_order=['QNX','RNX','trustworthiness','continuity'],means=values.mean(1).tolist(),
        comparisons=out,width_movement=movement,movement_quantile_levels=[0,.1,.5,.9,.95,.99,1],
        scope='1024 fixed queries in the16384 alignment-check panel; not full-corpus topology. Same-dimensional alignment fits only on the separate alignment-fit role. Cross-dimensional displacement is not defined here.',
        elapsed_seconds=time.monotonic()-started,completed_utc=now()))


def density_project(ds):
    started=time.monotonic();study.validate()
    import torch
    from threadpoolctl import threadpool_limits
    from basemap.pumap.parametric_umap.core import ParametricUMAP
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True)
    name=f'{ds}-A4000000-w2048-d3-s42';fp=SECONDARY/'fits'/name/'fit.json';fit=read(fp)
    model_binding=fit['inference_models']['650874'];m=ParametricUMAP.load(str(checked({k:model_binding[k] for k in ('path','sha256')})),device='cpu');m.model.eval()
    erp=PREV/'data'/ds/'evaluation-v1/complete.json';er=read(erp);q=np.load(checked(er['queries']))
    panel=read(PREV/'data'/ds/'learning-panels-v2/complete.json');cal=np.load(checked(panel['panels']['calibration']['vectors']))
    out=SECONDARY/'capacity-density'/ds;out.mkdir(parents=True,exist_ok=True)
    source=sources.Source(ds);role=source.role('reference_clean',4000000);N=len(role);assert N==4000000
    digest=hashlib.sha256();load_s=infer_s=0.
    with threadpool_limits(limits=8):
        a=evaluate.forward(m,cal[:64]);assert np.array_equal(a,evaluate.forward(m,cal[:64][::-1].copy())[::-1])
        assert np.array_equal(a[:1],evaluate.forward(m,cal[:1]))
        assert np.array_equal(a,evaluate.forward(m,np.concatenate([cal[64:128],cal[:64]]))[64:])
        np.save(out/'queries.npy',evaluate.forward(m,q['vectors']))
        arr=np.lib.format.open_memmap(out/'clean.npy',mode='w+',shape=(N,3),dtype=np.float32)
        order=np.argsort(role.rows,kind='stable')
        for begin in range(0,N,20000):
            pos=order[begin:begin+20000];t=time.monotonic();x=role[pos];load_s+=time.monotonic()-t
            digest.update(pos.tobytes());digest.update(x.tobytes());t=time.monotonic()
            arr[pos]=evaluate.forward(m,x);infer_s+=time.monotonic()-t
        arr.flush()
    immutable(out/'complete.json',dict(status='complete',registration=bind(study.REG),dataset=ds,cell=fit['cell'],fit=bind(fp),model=model_binding,
        queries=bind(out/'queries.npy'),clean_coordinates=bind(out/'clean.npy'),evaluation=bind(erp),clean_rows=N,
        arithmetic='CPU FP32 fixed4096 padded inference; same density arithmetic as retained2D/small3D controls; clean4M prefix only.',
        source_chunk_sha256=digest.hexdigest(),source_read_seconds=load_s,inference_seconds=infer_s,source_pca_verified_rows=source.verified_rows,
        exact_reverse_singleton_mixed_parity=True,elapsed_seconds=time.monotonic()-started,completed_utc=now()))
    source.close()


def density_context(name):
    ds=name.split('-')[0];p=SECONDARY/'capacity-density'/ds/'complete.json';v=read(p)
    erp=checked(v['evaluation']);er=read(erp);q=np.load(checked(er['queries']))
    return p,v,erp,er,q,np.load(checked(v['queries'])),np.load(checked(v['clean_coordinates']),mmap_mode='r'),np.arange(v['clean_rows'],dtype=np.int64)


def density_pilot(ds):
    study.validate();density.REG=study.REG;density.context=density_context
    name=f'{ds}-A4000000-w2048-d3-s42';density.pilot(name)
    p=ROOT/'reports'/f'density-pilot-{name}.json';v=read(p)
    immutable(ROOT/'reports'/f'capacity-density-pilot-{ds}.json',dict(status='complete',registration=bind(study.REG),
        pilot=bind(p),calibration_only=True,rank_and_dual_score_seconds=v['rank_and_dual_score_seconds'],completed_utc=now()))


def density_score(ds,n):
    study.validate();n=int(n);assert n in (1000000,4000000)
    p=ROOT/'reports'/f'capacity-density-pilot-{ds}.json';v=read(p)
    predicted=4*max(1,v['rank_and_dual_score_seconds'])*(n/1e6)*math.log2(n)/math.log2(1e6)*2.5+180
    bound=1200 if n==1000000 else 3600
    dest=ROOT/'reports'/f'capacity-density-cost-{ds}-r{n}.json'
    immutable(dest,dict(status='admitted' if predicted<=bound else 'cost_limited',registration=bind(study.REG),calibration=bind(p),
        predicted_seconds=predicted,bound_seconds=bound,quality_used_for_selection=False,created_utc=now()))
    assert predicted<=bound,'Fixed cost bound exceeded; no automatic escalation'
    density.REG=study.REG;density.context=density_context
    density.score(f'{ds}-A4000000-w2048-d3-s42','clean',n)


def density_factorial(ds,n):
    study.validate();n=int(n)
    pp=[PREV/'density-scores'/f'{ds}-n4000000-w{w}-clean-r{n}.json' for w in (1024,2048)]+[
        ROOT/'density-scores'/f'{ds}-A4000000-w{w}-d3-s42-clean-r{n}.json' for w in (1024,2048)]
    rec=[read(p) for p in pp];er=read(PREV/'data'/ds/'evaluation-v1/complete.json');q=np.load(checked(er['queries']))
    out={}
    for readout in ('current','fixed_1m_targets'):
        arrays=[dict(np.load(checked(r['per_query'][readout]))) for r in rec];paired(arrays)
        values=np.stack([contrasts.features(a) for a in arrays]);families=q['families'][arrays[0]['query_pack_positions']]
        out[readout]=[dict(name=name,coefficients=coeff,paired=profiles.mean_intervals(np.tensordot(np.asarray(coeff),values,axes=(0,0)),families)) for name,coeff in COEFFICIENTS.items()]
    immutable(ROOT/'reports'/f'capacity-density-factorial-{ds}-r{n}.json',dict(status='complete',registration=bind(study.REG),
        dataset=ds,reference_policy='clean',reference_rows=n,order=ORDER,profiles=[bind(p) for p in pp],
        feature_names=feature_names(arrays[0]),readouts=out,scope='Same1024 density-dev queries and CPU-FP64 source truth;CPU-FP32 map arithmetic. Conditional family intervals. Current and original1M targets stay separate; no full-corpus width claim.',completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
