"""Registered M2 profiles with query-selected named-depth reference maps.

Score each actual depth with its own complete membership and coordinates,
then assemble query rows at the selected deepest active ancestor. A reference's
own selected view never changes its coordinates inside a query's named view.
"""
from pathlib import Path
import gc
import math
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind, checked, read, write
from .owner_p1_profiles_v1 import unbundle
from .owner_r4_truth_v1 import bundle
from .owner_m4_truth_v1 import Rows
from .architecture_profiles_v1 import score_from_rank
from .architecture_compact_windows_v1 import point_window_rank, qualify as qualify_compact
from .architecture_tail_profiles_v1 import source_excess
from .architecture_inverse_v1 import inverse_mass_thresholds


TARGET_KEYS = ('rank_strictly_closer', 'rank_tie_count', 'rank_min_one_based', 'rank_max_one_based')
PROBS = np.array([0, .01, .05, .1, .5, .9, .95, .99, 1])


def qualification():
    """Exhaustive fallback/tie witness before opening candidate outcomes."""
    from .architecture_truth_v1 import build_truth
    qi=np.arange(100,104,dtype=np.int64); ri=np.arange(32,dtype=np.int64)
    qf=qi.copy(); rf=ri.copy()
    source_r=np.column_stack((np.arange(32)%8,np.arange(32)//8)).astype(np.float32)
    source_q=np.array([[0,0],[1,1],[2,2],[3,3]],np.float32)
    truth=build_truth(source_q,source_r,qi,ri,qf,rf,provenance={'fixture':'M2 query-selected-depth'},
        query_batch_rows=4,reference_chunk_rows=32,maximum_tied_entries=128)
    rootr=source_r; rootq=source_q
    r1=np.column_stack((np.arange(32)%7,np.arange(32)//7)).astype(np.float32)
    r2=r1[::-1].copy(); q1=source_q; q2=source_q[::-1].copy()
    qc1=np.ones(4,np.int64); rc1=np.ones(32,np.int64)
    qc2=np.array([3,3,4,3]); rc2=np.repeat(np.array([3,4]),16)
    def score(q,r,qc=None,rc=None):
        rank=point_window_rank(q,r,qi,ri,truth,query_families=qf,reference_families=rf,query_charts=qc,reference_charts=rc)
        return score_from_rank(qi,ri,truth,rank,query_families=qf,reference_families=rf,query_charts=qc,reference_charts=rc,budget_rounding_rule='ceil')
    depth=np.array([0,1,2,1]); result=compose(score(rootq,rootr),{1:score(q1,r1,qc1,rc1),2:score(q2,r2,qc2,rc2)},depth)
    for q,d in enumerate(depth):
        qm,rm,qc,rc={0:(rootq,rootr,None,None),1:(q1,r1,qc1,rc1),2:(q2,r2,qc2,rc2)}[int(d)]
        legal=np.ones(32,bool) if d==0 else rc==qc[q]
        delta=rm.astype(np.float64)-qm[q].astype(np.float64); distance=delta[:,0]**2+delta[:,1]**2
        positions=np.flatnonzero(legal); ordered=positions[np.lexsort((ri[positions],distance[positions]))]
        if not np.array_equal(result['map_top15_reference_positions'][q,:min(15,len(ordered))],ordered[:15]):
            raise AssertionError('Query-selected actual-depth coordinates disagree with exhaustive top15')
        lo,hi=truth['offsets'][q:q+2]
        for i in range(lo,hi):
            t=int(truth['ids'][i]); strict=int(np.count_nonzero(distance[legal]<distance[t])) if legal[t] else -1
            ties=int(np.count_nonzero(distance[legal]==distance[t])) if legal[t] else 0
            if (result['rank_strictly_closer'][i],result['rank_tie_count'][i])!=(strict,ties):
                raise AssertionError('Composed target CSR differs from exhaustive named view')
    # Deliberately give every reference its deeper own view. A query that fell
    # back to depth1 must still use depth1, and this witness detects the error.
    wrong=np.lexsort((ri,((r2.astype(np.float64)-q1[1])**2).sum(1)))[:15]
    if np.array_equal(wrong,result['map_top15_reference_positions'][1]):
        raise AssertionError('Fallback witness does not distinguish the forbidden reference-own-depth path')
    return dict(passed=True,queries=4,references=32,root_fallback=True,named_depth_reference_control=True,
        exhaustive_top15_and_target_intervals=True,source_and_map_ties=True)


def compose(base, pieces, depth):
    """Compose already independently validated complete profiles, not ranks."""
    depth = np.asarray(depth, np.int64)
    n = len(base['coverage'])
    if depth.shape != (n,) or np.any(depth < 0) or np.any(depth > 3):
        raise ValueError('One selected ancestor depth in0..3 per query required')
    result = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in base.items()}
    targets = np.repeat(depth, np.diff(base['truth_offsets']))
    for d in np.unique(depth):
        if d == 0:
            continue
        other = pieces[int(d)]
        for key in ('truth_offsets', 'truth_ids', 'truth_weights', 'budgets'):
            if not np.array_equal(base[key], other[key]):
                raise ValueError('Depth profiles must share exact truth/budgets')
        for key, value in result.items():
            if key in TARGET_KEYS:
                value[targets == d] = other[key][targets == d]
            elif isinstance(value, np.ndarray) and value.ndim and value.shape[0] == n:
                value[depth == d] = other[key][depth == d]
    result['selected_active_depth'] = depth.copy()
    result['map_rank_backend'] = 'independently-scored-actual-depth-profiles/query-active-ancestor-composition-v1'
    return result


def scalar_summary(values, inverse=False):
    x = np.asarray(values, np.float64)
    if x.ndim != 1 or np.isneginf(x).any():
        raise ValueError('One scalar vector without negative infinity required')
    defined = x[~np.isnan(x)]; finite = x[np.isfinite(x)]
    def clean(v):
        return 'positive_infinity' if np.isposinf(v) else float(v)
    quantiles = None
    if len(defined):
        if inverse:
            ordered = np.sort(defined)
            quantiles = [clean(ordered[max(0, math.ceil(len(ordered)*float(p))-1)]) for p in PROBS]
        else:
            if not np.isfinite(defined).all():
                raise ValueError('Only inverse-budget distributions may contain infinity')
            quantiles = np.quantile(defined, PROBS, method='linear').tolist()
    return dict(total=len(x), defined=len(defined), undefined=int(np.isnan(x).sum()),
        finite=len(finite), unreachable=int(np.isposinf(x).sum()),
        mean=None if len(defined)==0 else clean(defined.mean()), probabilities=PROBS.tolist(), quantiles=quantiles,
        quantile_rule='inverse empirical CDF including infinity' if inverse else 'NumPy linear',
        finite_conditional_quantiles=np.quantile(finite, PROBS, method='linear').tolist() if len(finite) else None)


def cohort_masks(profile, truth, cohorts, router=None, level=None):
    n = len(profile['coverage'])
    def arr(b): return np.load(checked(b), allow_pickle=False)
    radius = np.sqrt(truth['cutoff']); support = arr(cohorts['arrays']['support_distance']['query'])
    source_bins = np.searchsorted(cohorts['thresholds']['source_radius_thresholds'], radius, side='right')
    support_bins = np.searchsorted(cohorts['thresholds']['support_thresholds'], support, side='right')
    multiple = arr(cohorts['arrays']['source_family_multiplicity']) > 1
    masks = {'all': np.ones(n, bool), 'source_boundary_single': truth['boundary_source_count']==1,
        'source_boundary_multiple': truth['boundary_source_count']>1, 'source_family_single': ~multiple,
        'source_family_multiple': multiple}
    masks.update({f'source_radius_q{i+1}': source_bins==i for i in range(4)})
    masks.update({f'support_distance_q{i+1}': support_bins==i for i in range(4)})
    low, high = cohorts['thresholds']['support_calibration_range']
    masks['support_outside_calibration_range'] = (support<low)|(support>high)
    profile.update(source_radius_quartile=source_bins, support_distance_quartile=support_bins,
        source_boundary_multiple=truth['boundary_source_count']>1, source_family_multiple=multiple,
        support_distance=support)
    if router is not None:
        rule = cohorts['margin_rules'][f'{router}-L{level}']
        threshold = np.inf if rule['threshold']=='positive_infinity' else rule['threshold']
        margin = arr(cohorts['margins'][router][str(level)]['query'])
        profile['selected_prefix_margin'] = margin
        masks.update(margin_boundary=margin<threshold, margin_interior=margin>=threshold,
            margin_no_bisector=np.isposinf(margin))
        for d in range(4): masks[f'selected_depth{d}'] = profile['selected_active_depth']==d
    return masks


def summarize(profile, masks):
    result = {}
    for name, mask in masks.items():
        result[name] = dict(queries=int(mask.sum()), interval_eligible=int(mask.sum())>=32,
            scalar={key:scalar_summary(profile[key][mask]) for key in
                ('coverage','excluded_mass','eligible_reference_count','map_top15_source_excess',
                 'map_top15_source_excess_unnormalized','map_top15_source_mean_ratio')},
            per_budget={key:[scalar_summary(profile[key][mask,j]) for j in range(6)] for key in
                ('recall','conditional_recall','eligible_but_missed','zero_recovery')},
            zero_coverage_count=int((profile['coverage'][mask]==0).sum()),
            incomplete_top15_count=int((profile['map_top15_returned_count'][mask]<15).sum()),
            zero_source_denominator_count=int(profile['source_ratio_zero_denominator'][mask].sum()),
            inverse=[scalar_summary(profile['inverse_budgets'][mask,j],True) for j in range(5)])
    return result


def main(path):
    spec=read(path); out=Path(spec['output']); (out/'retained').mkdir(parents=True,exist_ok=True)
    (out/'scratch').mkdir(exist_ok=True); started=time.monotonic(); guard=threadpool_limits(1)
    qs=rs=None
    try:
        fixture=qualification(); fixture['compact_reference_rank']=qualify_compact(); write(out/'retained/composition-qualification.json',fixture)
        science=read(checked(spec['scientific'])); source=read(spec['source_result'])['result']
        books=read(spec['books_result'])['result']; exported=read(spec['projection_result'])['result']
        cohorts=read(spec['cohorts_result'])['result']; truth=unbundle(read(spec['truth_result'])['result']['truth'])
        def array(b): return np.load(checked(b),allow_pickle=False)
        qi=array(source['roles']['query']['ids']).astype(np.int64); ri=array(source['roles']['reference']['ids']).astype(np.int64)
        qf=array(source['roles']['query']['families']).astype(np.int64); rf=array(source['roles']['reference']['families']).astype(np.int64)
        qs=Rows(source['roles']['query']); rs=Rows(source['roles']['reference'])
        rootq=array(books['normalized']['query']['root']); rootr=array(books['normalized']['reference']['root'])
        raw={}; costs={}; records={}
        def actual(key, qm, rm, qc=None, rc=None):
            if key in raw: return raw[key]
            saved=out/'scratch'/f'{key}.json'
            candidates=[saved]+[Path(folder)/'scratch'/f'{key}.json' for folder in spec.get('reuse_raw_profiles',[])]
            previous=next((p for p in candidates if p.exists()),None)
            if previous is not None:
                raw[key]=unbundle(bind(previous)); return raw[key]
            t=time.monotonic()
            rank=point_window_rank(qm,rm,qi,ri,truth,query_families=qf,reference_families=rf,query_charts=qc,reference_charts=rc)
            profile=score_from_rank(qi,ri,truth,rank,query_families=qf,reference_families=rf,
                query_charts=qc,reference_charts=rc,budget_rounding_rule='ceil')
            write(saved,bundle(saved.with_suffix('.npz'),profile)); costs[key]=time.monotonic()-t
            raw[key]=profile
            write(out/'progress.json',dict(raw_depths=list(raw),completed_profiles=list(records),elapsed_seconds=time.monotonic()-started))
            return profile
        base=actual('root-all',rootq,rootr)
        routed={}; paths={}
        for router in ('RQ','URT'):
            paths[router]={role:array(books['routes'][router][role]['paths']) for role in ('query','reference')}
        for definition in science['profiles']+science['half_profiles_if_full65536']:
            name=definition['id']; arm=definition['arm']; level=definition.get('level'); router=None
            if name=='root-all': profile=compose(base,{},np.zeros(len(qi),np.int64))
            elif name.startswith('H0-'):
                d=4 if 'depth4' in name else 8
                qc=array(cohorts['H0'][str(d)]['query']); rc=array(cohorts['H0'][str(d)]['reference'])
                profile=compose(actual(name,rootq,rootr,qc,rc),{},np.zeros(len(qi),np.int64))
            else:
                router=definition.get('router','RQ'); selection=cohorts['selections'][router][str(level)]['query']
                selected=array(selection['prefix']); depth=array(selection['depth'])
                for d in np.unique(depth):
                    if d and not np.array_equal(selected[depth==d],paths[router]['query'][depth==d,int(d)-1]):
                        raise ValueError('Selected active prefix does not identify its named depth')
                endpoint=definition.get('endpoint'); endpoint=65536 if endpoint=='finalcostselected' else endpoint
                model_key=f'{arm}-u{endpoint}' if arm in ('C','A','U') else 'root'
                if model_key not in routed:
                    routed[model_key]=None if model_key=='root' else {role:array(exported['coordinates'][model_key][role]) for role in ('query','reference')}
                pieces={}
                for d in sorted(set(depth)-{0}):
                    d=int(d); qm=rootq if model_key=='root' else routed[model_key]['query'][:,d-1]
                    rm=rootr if model_key=='root' else routed[model_key]['reference'][:,d-1]
                    pieces[d]=actual(f'{router}-{model_key}-actual{d}',qm,rm,paths[router]['query'][:,d-1],paths[router]['reference'][:,d-1])
                profile=compose(base,pieces,depth); profile['selected_active_prefix']=selected
            inverse=inverse_mass_thresholds(profile,np.array([.25,.5,.75,.9,1])*15)
            excess=source_excess(qs,rs,profile,truth); difference=excess.pop('map_top15_source_excess')
            normalized=np.full(len(qi),np.nan); valid=(excess['source_top15_mean_squared_distance']>0)&np.isfinite(difference)
            normalized[valid]=difference[valid]/excess['source_top15_mean_squared_distance'][valid]
            profile.update(**excess,map_top15_source_excess=normalized,map_top15_source_excess_unnormalized=difference,
                inverse_budgets=inverse['inverse_budgets'],inverse_target_masses=inverse['target_masses'],
                inverse_full_view_mass=inverse['full_view_recovered_mass'],zero_recovery=profile['recall']==0)
            masks=cohort_masks(profile,truth,cohorts,router,level)
            directory=out/'retained'/name; directory.mkdir(exist_ok=True)
            write(directory/'profile.json',bundle(directory/'profile.npz',profile))
            write(directory/'summary.json',dict(populations=summarize(profile,masks),definition=definition,
                scope='4096 exposed development families, exact clean1M source truth; conditional on one fit/seed/books. No confirmation.',
                inverse_policy=inverse['arithmetic'],source_excess_policy=science['scoring']['source_excess'],
                selected_view_policy=science['scoring']['eligibility'],cohort_policy=science['diagnostics']['cohort_scope']))
            records[name]=dict(profile=bind(directory/'profile.json'),summary=bind(directory/'summary.json'),definition=definition)
            write(out/'progress.json',dict(raw_depths=list(raw),completed_profiles=list(records),elapsed_seconds=time.monotonic()-started))
            del profile; gc.collect()
        for level in (1,2,3):
            reference=unbundle(records[f'restricted-root-level{level}-final']['profile'])
            for arm in ('C','A','U'):
                p=unbundle(records[f'{arm}-level{level}-final']['profile'])
                for key in ('coverage','eligible_reference_count','selected_active_prefix','selected_active_depth'):
                    if not np.array_equal(p[key],reference[key]): raise ValueError('Same-view control eligibility mismatch')
        write(out/'result.json',dict(status='complete',result=dict(profiles=records,raw_depth_cost_seconds=costs,
            composition_qualification=fixture,
            scientific=spec['scientific'],source_truth=bind(spec['truth_result']),projection=bind(spec['projection_result']),cohorts=bind(spec['cohorts_result']),
            complete_profiles=len(records),same_view_eligibility_parity=True,uncertainty='Separate registered5000 paired family resamples still required.'),elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-started)); raise
    finally:
        for reader in (qs,rs):
            if reader is not None: reader.close()


if __name__=='__main__': main(sys.argv[1])
