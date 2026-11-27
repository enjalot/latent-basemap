"""Shared public-source excess, tile loading and density for inserted references."""
from .common import *
from .public_source import Source
from experiments.openalex_windows_20261024.scale_readout import load,array
from experiments.benchmark_20261019.truth import array_sha256
from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
from experiments.benchmark_20261019 import metrics
import numpy as np
import sys


def substrate(s,source):
    panel=s['identity']['reference_panel'];n=s['reference_count']
    if panel.startswith('heldout-'):roles=[('ref_heldout',n)]
    elif panel.startswith('projection-'):roles=[('proj_8m',n)]
    else:
        m=s['identity']['training_rows'];assert panel==f'mixed-{m+8000000}'
        roles=[(f'train_{m//1000000}m',m),('proj_8m',8000000)]
    arrays=[source.arrays(role) for role,_ in roles]
    rows=np.concatenate([a[0][:count] for a,(_,count) in zip(arrays,roles)])
    ids=np.concatenate([a[1][:count] for a,(_,count) in zip(arrays,roles)]).astype(np.int64)
    assert len(rows)==len(ids)==n
    assert array_sha256(np.sort(ids))==s['identity']['reference_ids_set_sha256']
    return rows,ids,roles


def paths(s):
    i=s['identity'];return i['model'],i['placement'],i['reference_panel']


def tile_ranks(q,r,qi,ri,truth,qo,ro):
    """Allow empty and underfilled tiles; preserve excluded truth and top-k sentinels."""
    offsets,ids,weights=metrics._validate_truth(truth,qi,ri)
    order=np.argsort(ri,kind='stable');tp=order[np.searchsorted(ri[order],ids)]
    strict=np.full(len(ids),-1,np.int64);ties=np.zeros(len(ids),np.int64)
    top=np.full((len(q),15),-1,np.int64);dist=np.full((len(q),15),np.inf)
    groups={c:np.flatnonzero(ro==c) for c in np.unique(qo)};allowed=[];sizes=[]
    for row in range(len(q)):
        ix=groups[qo[row]];ix=ix[ri[ix]!=qi[row]];allowed.append(ri[ix]);sizes.append(len(ix))
        if not len(ix):continue
        d=metrics._map_distance(q[row],r[ix]);a,b=offsets[row:row+2]
        keep=(ro[tp[a:b]]==qo[row])&(ids[a:b]!=qi[row]);pos=tp[a:b][keep]
        if len(pos):
            td=metrics._map_distance(q[row],r[pos]);strict[a:b][keep]=np.count_nonzero(d[:,None]<td[None,:],axis=0)
            ties[a:b][keep]=np.count_nonzero(d[:,None]==td[None,:],axis=0)
        k=min(15,len(ix));cutoff=np.partition(d,k-1)[k-1];eligible=np.flatnonzero(d<=cutoff)
        selected=eligible[np.lexsort((ri[ix[eligible]],d[eligible]))][:k]
        top[row,:k]=ix[selected];dist[row,:k]=d[selected]
    rank=dict(rank_strictly_closer=strict,rank_tie_count=ties,map_top15_reference_positions=top,
        map_top15_distance_squared=dist,query_ids_sha256=array_sha256(qi),reference_ids_set_sha256=array_sha256(np.sort(ri)),
        backend='exact-fp64-within-complete-owner-tuple',distance_arithmetic='Ordered FP64 component subtraction-square-sum',tie_policy='Exact fractional equality; stable-ID diagnostic top15')
    return rank,np.r_[0,np.cumsum(sizes)].astype(np.int64),np.concatenate(allowed)


def qualify():
    rng=np.random.default_rng(2401);checks=[]
    for dim in [2,3]:
        r=rng.normal(size=(64,dim));r[3:8]=r[2];q=rng.normal(size=(5,dim))
        qi=np.arange(100,105,dtype=np.int64);ri=np.arange(64,dtype=np.int64)
        ro=np.repeat(np.arange(5),[0,1,4,16,43]);qo=np.arange(5)
        truth=dict(offsets=np.arange(0,76,15,dtype=np.int64),ids=np.tile(np.arange(15,dtype=np.int64),5),weights=np.ones(75),
            query_ids_sha256=array_sha256(qi),reference_ids_set_sha256=array_sha256(ri))
        ranks,eo,ei=tile_ranks(q,r,qi,ri,truth,qo,ro)
        kw=dict(eligible_offsets=eo,eligible_ids=ei,budgets=metrics.PRIMARY_BUDGETS,scaled_fractions=metrics.SCALED_FRACTIONS)
        fast=metrics.score_exact(q,r,qi,ri,truth,rank_result=ranks,**kw);slow=metrics.score_exact(q,r,qi,ri,truth,**kw)
        diagnostic_keys={'map_top15_reference_positions','map_top15_reference_ids','map_top15_distance_squared'}
        for key,value in fast.items():
            if isinstance(value,np.ndarray) and key not in diagnostic_keys:np.testing.assert_array_equal(value,slow[key])
        # The historical dense scorer returns before collecting diagnostic
        # top15 when a tile contains no true source neighbors. Recall is still
        # correct. Audit actual returned neighbors separately with full sorting.
        for row in range(len(q)):
            ix=np.flatnonzero((ro==qo[row])&(ri!=qi[row]));dist=metrics._map_distance(q[row],r[ix])
            take=np.lexsort((ri[ix],dist))[:15];expected=np.full(15,-1,np.int64);expected[:len(take)]=ix[take]
            np.testing.assert_array_equal(fast['map_top15_reference_positions'][row],expected)
            np.testing.assert_array_equal(fast['map_top15_distance_squared'][row,:len(take)],dist[take])
        assert fast['eligible_reference_count'].tolist()==[0,1,4,16,43]
        checks.append(dict(dimension=dim,empty_and_underfilled_tiles=True,duplicate_coordinate_ties=True,
            dense_masked_recall_oracle=True,actual_top15_full_sort_oracle=True))
    write(ROOT/'reports/score-diagnostics-qualification-v2.json',dict(status='passed',checks=checks,
        core=bind(Path(__file__)),metrics=bind(REPO/'experiments/benchmark_20261019/metrics.py'),
        dense_oracle_note='Historical dense score_exact skips diagnostic top15 when source-neighbor coverage is zero. Its recall/category values agree; actual returned neighbors are independently full-sort verified here.',completed_utc=now()))


def excess(score_path):
    sp=Path(score_path);s,a=load(sp);source=Source(s['identity']['dataset']);rows,ids,roles=substrate(s,source)
    np.testing.assert_array_equal(ids[a['map_top15_reference_positions']],a['map_top15_reference_ids'])
    q=source.vectors('dev_queries');tp=Path(s['identity']['truth']['path']);m,t=_load_truth_panel(tp.parent)
    value,receipt=metrics._top15_source_excess(source.store,rows,q,a,t['cutoff'],m['metric'])
    assert np.isfinite(value).all() and (value>=0).all();source.close()
    name,method,panel=paths(s);out=ROOT/'reports/scale-source-excess'/name/method/(panel+'.json');out.parent.mkdir(parents=True,exist_ok=True)
    np.save(out.with_suffix('.npy'),value)
    write(out,dict(status='complete',score=bind(sp),source_excess=bind(out.with_suffix('.npy')),
        summary=metrics._distance_excess_summary(value),reference_roles=roles,read_receipt=receipt,
        definition='Positive source-cosine distance excess over exact source15 cutoff for each actual returned map-top15 point;lower is better.',
        source=bind(Path(__file__)),completed_utc=now()))


def tile(score_path):
    from experiments.openalex_windows_20261024.scale_geometry import Rectangles
    qual=ROOT/'reports/score-diagnostics-qualification-v2.json';qualification=read(qual)
    assert qualification['status']=='passed' and qualification['core']==bind(Path(__file__))
    sp=Path(score_path);s,a=load(sp);fit=read(s['identity']['fit']['path']);p=read(fit['partition']['path'])
    assert bind(fit['partition']['path'])==fit['partition']
    if 'query_interactions' in fit:assert not fit['query_interactions']
    else:
        m=fit['training_rows'];assert fit['selection_roles']==p['selection_roles']==[f'train_{m//1000000}m']
        assert len(np.load(fit['coordinates']['path'],mmap_mode='r'))==m
    source=Source(s['identity']['dataset']);_,ri,_=substrate(s,source);qi=np.asarray(source.arrays('dev_queries')[1],np.int64);source.close()
    assert array_sha256(qi)==s['identity']['query_ids_sha256']
    def coordinates(bindings,count):
        parts=[]
        for b in bindings:
            assert bind(b['path'])==b;parts.append(np.load(b['path'],mmap_mode='r'))
        result=parts[0] if len(parts)==1 else np.concatenate(parts)
        return result[:count]
    q=coordinates(s['query_coordinates'],len(qi));r=coordinates(s['reference_coordinates'],len(ri))
    geo=Rectangles(p);qowners=geo.route(q)[0];rowners=geo.route(r)[0]
    if not qowners[:,0].any() and not rowners[:,0].any():qo,ro=qowners[:,1],rowners[:,1]
    else:
        # Overflow owners include every Cartesian axis; using only owner[:,1]
        # would merge distinct tiles that share the first overflow coordinate.
        _,codes=np.unique(np.concatenate([qowners,rowners]),axis=0,return_inverse=True);qo,ro=codes[:len(q)],codes[len(q):]
    tp=Path(s['identity']['truth']['path']);m,t=_load_truth_panel(tp.parent);truth={**m,**t}
    rank,eo,ei=tile_ranks(q,r,qi,ri,truth,qo,ro)
    result=metrics.score_exact(q,r,qi,ri,truth,rank_result=rank,eligible_offsets=eo,eligible_ids=ei,
        budgets=metrics.PRIMARY_BUDGETS,scaled_fractions=metrics.SCALED_FRACTIONS)
    assert (result['recall']<=result['coverage'][:,None]+1e-12).all()
    name,method,panel=paths(s);out=ROOT/'tile-scores'/name/method/panel;out.mkdir(parents=True)
    bindings={}
    for key,value in result.items():
        if isinstance(value,np.ndarray):path=out/(key+'.npy');np.save(path,value);bindings[key]=bind(path)
    write(out/'summary.json',dict(status='complete',identity=s['identity'],global_score=bind(sp),arrays=bindings,
        means=result['recall'].mean(axis=0).tolist(),differences_from_global=(result['recall']-a['recall']).mean(axis=0).tolist(),
        source_neighbor_coverage=dict(mean=float(result['coverage'].mean()),quantiles=np.quantile(result['coverage'],[0,.05,.5,.95,1]).tolist()),
        loaded_references=dict(mean=float(np.diff(eo).mean()),quantiles=np.quantile(np.diff(eo),[0,.05,.5,.95,1]).tolist()),
        zero_fraction=(result['recall']==0).mean(axis=0).tolist(),
        interpretation='Assigned tile only; exact global source15 remains denominator. FFR budget uses fullN then clips to loaded tile count. Only references and query in their frozen containing tiles are eligible.',
        qualification=bind(qual),empty_query_tiles=int((np.diff(eo)==0).sum()),under15_query_tiles=int((np.diff(eo)<15).sum()),
        full_owner_tuple_used=True,source=bind(Path(__file__)),completed_utc=now()))


def density(score_path):
    sp=Path(score_path);s,a=load(sp);source=Source(s['identity']['dataset']);_,_,roles=substrate(s,source);source.close()
    assert len(roles)==len(s['reference_coordinates'])==1
    role,n=roles[0];sr=ROOT/'data/density'/s['identity']['dataset']/f'{role}-prefix{n}/complete.json'
    d=read(sr);assert d['status']=='complete' and d['reference_count']==n
    b=s['reference_coordinates'][0];assert bind(b['path'])==b
    name,method,panel=paths(s);out=ROOT/'reports/scale-density'/name/method/(panel+'.json')
    rp=ROOT/'registrations/scale-density'/name/method/(panel+'.json')
    immutable(rp,dict(coordinates=b,source_radii=str(sr),source_radii_binding=bind(sr),output=str(out),
        score=bind(sp),reference_role=role,reference_count=n,source=bind(Path(__file__)),registered_utc=now()))


if __name__=='__main__':{'excess':excess,'tile':tile,'density':density,'qualify':qualify}[sys.argv[1]](*sys.argv[2:])
