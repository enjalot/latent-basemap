"""H50: paired global/native maps at matched4M and full clean populations."""
from .common import *
from . import full_window_population as coarse,finer_full_population as fine,capacity_full_corpus as global_full
from .hierarchy_seams import features
from .window_population_evaluate import pair,feature_names
from experiments.universality_capacity_20261028 import profiles
from experiments.benchmark_20261019 import truth
import numpy as np
import time
import sys

REG=ROOT/'registrations/hierarchy-global-window-full-v1.json'
ENROLLED=ROOT/'audits/hierarchy-global-window-full-enrollment-v1.json'
EXPERIMENT='UC-B2-H50-global-window-full-v1'
MODELS=('global','native16','native64')
COUNTS={'openalex':6275644,'monet':69722800}


def directory(ds):return ROOT/'hierarchy'/ds/'global-window-full-v1'


def registry():
    r=read(REG)
    for b in r['sources']:checked(b)
    return r


def validate(a,b):
    pair(a,b,same_coverage=False)
    for key in ('requested_budget','full_reference_count_after_self_exclusion'):
        assert np.array_equal(a[key],b[key]),key


def common_features(v):
    names=feature_names(v);assert names[13]=='mean_source_excess'
    keep=[i for i in range(len(names)) if i!=13]
    return features(v)[:,keep],[names[i] for i in keep]


def run(ds):
    start=time.monotonic();r=registry();inp=r['inputs'][ds];out=directory(ds);out.mkdir(parents=True,exist_ok=True)
    pre=read(checked(inp['support_prepare']));roles=np.load(checked(pre['roles']));sel=roles['selected_positions'];qi=roles['query_ids'][sel];families=roles['query_families'][sel]
    q=np.load(checked(read(checked(inp['evaluation']))['queries']));meta=read(checked(inp['truth']));values={};records=[];all_arrays={}
    verified=read(checked(inp['global_full_verified']))
    assert all(verified[k] for k in ('same_full_source_stream_hash','all_query_coordinates_exact','clean4m_coordinates_exact','finite_full_coordinates'))
    for n in (4000000,COUNTS[ds]):
        row=inp['profiles'][str(n)];trrecord=meta['records'][f'clean-{n}'];tr=np.load(checked(trrecord['arrays']));assert trrecord['references']==n and trrecord['policy']=='clean'
        assert truth.array_sha256(np.asarray(qi,np.int64))==trrecord['query_ids_sha256'] and np.array_equal(tr['query_ids'],qi)
        native={}
        for name in ('native16','native64'):
            rec=read(checked(row[name]));assert rec['references']==n and rec['queries']==1024 and rec['truth_manifest']==inp['truth']
            native[name]=dict(np.load(checked(rec['per_query'])))
            a=native[name];assert np.array_equal(a['query_ids'],qi) and np.array_equal(a['query_families'],families)
            assert np.array_equal(a['query_pack_positions'],roles['query_positions'][sel])
            if n==COUNTS[ds]:
                projection=read(checked(rec['projection']))
                assert projection['reference_ids_sha256']==trrecord['reference_ids_sha256']
                assert all(projection[k] for k in ('all4m_reference_coordinates_roots_owners_exact','all_query_coordinates_exact','full_reference_family_exclusions','singleton_reverse_duplicate_exact'))
            else:assert truth.array_sha256(np.asarray(roles['reference_ids'],np.int64))==trrecord['reference_ids_sha256']
        validate(native['native16'],native['native64'])
        gr=read(checked(row['global']));assert gr['truth']==inp['truth'] and gr['reference_rows']==n and gr['reference_policy']=='clean'
        g=dict(np.load(checked(gr['per_query']['current'])));pos=g['query_pack_positions'];assert np.array_equal(g['query_ids'],q['ids'][pos])
        assert np.array_equal(q['families'][pos],families) and np.array_equal(g['query_ids'],qi)
        g['query_families']=q['families'][pos]
        for key in ('query_owner','boundary','overview_boundary'):g[key]=native['native16'][key]
        values[n]=dict(global_map=g,**native)
        for name,a in values[n].items():
            validate(g,a)
            for key in ('offsets','ids','weights'):assert np.array_equal(a['truth_'+key],tr[key]),key
            assert np.array_equal(a['full_reference_count_after_self_exclusion'],tr['eligible_counts'])
            v,names=common_features(a);all_arrays[f'features_{n}_{name}']=v
        records.append(dict(references=n,profiles=row,source_truth_record=trrecord,exact_query_family_target_weight_budget_identities=True,
            global_model_and_native_map_source_arithmetic_separately_qualified=True,source_excess_scope='Global FP64 cosine excess and native FP32 cosine excess are retained descriptively in their source profiles, excluded from paired effects. Both source-target sets themselves are the identical CPUFP64 truth.'))
    first=values[4000000]['global_map'];cohorts=dict(all=np.arange(len(qi)),source_boundary=np.flatnonzero(first['boundary']),source_interior=np.flatnonzero(~first['boundary']),
        overview_boundary=np.flatnonzero(first['overview_boundary']),overview_interior=np.flatnonzero(~first['overview_boundary']))
    cohorts.update({f'original_overview_window_{i}':np.flatnonzero(first['query_owner']==i) for i in range(16)})
    comparisons=[];deltas={}
    def append(name,delta,kind,n=None,primary=False):
        groups={key:profiles.mean_intervals(delta[ix],families[ix]) for key,ix in cohorts.items() if len(ix)>=30};ci=np.asarray(groups['all']['ci95_percentile'])
        gates=dict(useful_B15=bool(ci[0,0]>.005),B2000_guard=bool(ci[2,0]>=-.005),zero_B15_guard=bool(ci[6,1]<=.01)) if kind=='system' else {}
        comparisons.append(dict(name=name,kind=kind,references=n,primary=primary,groups=groups,registered_utility=gates))
        deltas[name]=delta
    for n in (4000000,COUNTS[ds]):
        a=values[n]
        for candidate,control in [('native16','global_map'),('native64','global_map'),('native64','native16')]:
            delta=common_features(a[candidate])[0]-common_features(a[control])[0]
            append(f'{n}_{candidate}_minus_{control}',delta,'system' if control=='global_map' else 'window_count',n,n==COUNTS[ds] and control=='global_map')
    for model in ('global_map','native16','native64'):
        a,b=values[4000000][model],values[COUNTS[ds]][model]
        pair(a,b,same_truth=False,same_coverage=False,same_budgets=False)
        append(model+'_current_target_growth',common_features(b)[0]-common_features(a)[0],'growth')
    for native in ('native16','native64'):
        full=deltas[f'{COUNTS[ds]}_{native}_minus_global_map'];small=deltas[f'4000000_{native}_minus_global_map']
        delta=full-small
        assert np.array_equal(delta,deltas[native+'_current_target_growth']-deltas['global_map_current_target_growth']) or np.allclose(delta,deltas[native+'_current_target_growth']-deltas['global_map_current_target_growth'],atol=1e-12,rtol=0)
        append(native+'_relative_advantage_full_minus_4M',delta,'interaction')
    cases=[];n=COUNTS[ds];base=values[n]['global_map'];tr=np.load(checked(meta['records'][f'clean-{n}']['arrays']))
    for model in ('native16','native64'):
        candidate=values[n][model];change=candidate['recall']-base['recall']
        criteria=[('largest_B15_gain',change[:,0]),('largest_B15_loss',-change[:,0]),('largest_B2000_gain',change[:,2]),('largest_B2000_loss',-change[:,2]),('largest_excluded_source_mass',1-candidate['coverage'])]
        for criterion,score in criteria:
            i=int(np.lexsort((qi,-score))[0]);lo,hi=candidate['truth_offsets'][i:i+2]
            detail={}
            for name,a in [('global',base),(model,candidate)]:
                detail[name]=dict(recall=a['recall'][i].tolist(),coverage=float(a['coverage'][i]),requested_budget=a['requested_budget'][i].tolist(),actual_budget=a['actual_budget'][i].tolist(),
                    target_rank_min_one_based=a['rank_min_one_based'][lo:hi].tolist(),target_rank_max_one_based=a['rank_max_one_based'][lo:hi].tolist(),map_top15_ids=a['map_top15_reference_ids'][i].tolist())
            cases.append(dict(model=model,selection=criterion,query_id=int(qi[i]),query_family=int(families[i]),query_pack_position=int(candidate['query_pack_positions'][i]),
                original_overview_owner=int(candidate['query_owner'][i]),original_source_boundary=bool(candidate['boundary'][i]),original_overview_boundary=bool(candidate['overview_boundary'][i]),
                source_target_ids=candidate['truth_ids'][lo:hi].tolist(),source_target_weights=candidate['truth_weights'][lo:hi].tolist(),source15_cutoff=float(tr['cutoff'][i]),maps=detail))
    immutable(out/'cases.json',dict(status='complete',registration=bind(REG),dataset=ds,references=n,cases=cases,
        selection='Five fixed largest-effect/coverage criteria per native map, stablequeryID ties. Illustrations from exposed results, not a random sample; duplicate selections remain explicitly listed. No semantic labels or new source metadata.',completed_utc=now()))
    p=out/'per-query.npz';np.savez_compressed(p,query_ids=qi,query_families=families,**all_arrays,**{'delta_'+key:v for key,v in deltas.items()})
    immutable(out/'contrasts.json',dict(status='complete',scientific_status='complete',registration=bind(REG),dataset=ds,populations=[4000000,COUNTS[ds]],profiles=records,
        feature_names=names,comparisons=comparisons,per_query=bind(p),cases=bind(out/'cases.json'),groups_under30_not_inferred={k:len(v) for k,v in cohorts.items() if len(v)<30},
        validity='Same clean populations and exact query/family/CPUFP64 target/weight/requested-budget identities. Original canonical global CPUFP32 and native GPU kernels remain separate qualified fixed map implementations; exact4M/full overlap evidence is inherited for every system.',
        mechanism='A complete-system comparison bundles fitting support, geometry, routing, visibility and insertion. Population interactions use current source targets, combining competition and neighbor replacement. No pure full-population visibility counterfactual or matched fixed4M-target global contrast is claimed.',
        utility='Inherited useful B15 lower95%CI>.005, B2000 lower>=-.005, zeroB15 upper<=.01 are reported per native/global cell, alongside all six budgets, absolute original profiles, tails, coverage, inverse reachability, density and costs.',
        uncertainty='Conditional2000-family intervals on1024 exposed development queries and fixed fits. All original absolute outcomes were already exposed; this new paired comparison is exploratory, not confirmation, fit/draw robustness, transfer or simultaneous inference.',
        movement_and_cost='No raw displacement between unrelated map frames or causal timing ratio. Inherited map-specific movement, whole-arrival and static-index costs remain separately linked.',
        promotion='Not assessed',elapsed_seconds=time.monotonic()-start,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
