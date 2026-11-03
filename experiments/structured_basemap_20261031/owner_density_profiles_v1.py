"""Frozen2D H3/H4 density profiles: current targets and old-target competition."""
from pathlib import Path
import copy
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind,checked,read,write
from .owner_p1_profiles_v1 import unbundle
from .owner_r4_truth_v1 import bundle
from .owner_m4_truth_v1 import Rows
from .architecture_profiles_v1 import point_window_rank,score_from_rank
from .architecture_tail_profiles_v1 import source_excess,integer_inverse_budgets,common_cohorts,distribution,quantile
from .architecture_rank_v1 import truth_identity
from .architecture_truth_v1 import complete_truth_identity
from experiments.benchmark_20261019.truth import array_sha256


def extended_summary(values):
    result=distribution(values);x=np.asarray(values,np.float64);defined=x[~np.isnan(x)]
    for name,p in [('p01',.01),('p05',.05),('p10',.1),('p90',.9)]:result[name+'_among_defined']=quantile(defined,p)
    result['minimum_among_defined']=None if not len(defined) else ('positive_infinity' if np.isposinf(defined.min()) else float(defined.min()))
    return result


def summary(profile,masks):
    result={}
    for name,mask in masks.items():
        c=profile['coverage'][mask];r=profile['recall'][mask]
        result[name]=dict(queries=int(mask.sum()),scalar={k:extended_summary(profile[k][mask]) for k in
            ('coverage','excluded_mass','eligible_reference_count','map_top15_source_mean_squared_distance','source_top15_mean_squared_distance','map_top15_source_excess','map_top15_source_mean_ratio')},
            per_budget={k:[extended_summary(profile[k][mask,j]) for j in range(6)] for k in
                ('recall','conditional_recall','eligible_but_missed','zero_recovery','actual_budget')},
            zeroC=int((c==0).sum()),below_half_C=int((c<.5).sum()),
            ratio_of_sumR_to_sumC=None if c.sum()==0 else (r.sum(0)/c.sum()).tolist(),
            inverse50=extended_summary(profile['inverse_budget_50_90'][mask,0]),inverse90=extended_summary(profile['inverse_budget_50_90'][mask,1]),
            source_zero_denominator=int(profile['source_ratio_zero_denominator'][mask].sum()),incomplete_top15=int((profile['map_top15_returned_count'][mask]<15).sum()))
    return result


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);started=time.monotonic();guard=threadpool_limits(1);qs=rs=None
    try:
        science=read(checked(spec['scientific']));source=read(spec['source_result'])['result'];projection=read(spec['projection_result'])['result']
        original_binding=science['truth']['current1M']['metadata'];original=unbundle(original_binding)
        current_binding=read(spec['truth_result'])['result']['truth'];current=unbundle(current_binding)
        def array(b):return np.load(checked(b),allow_pickle=False)
        qi=array(source['query']['ids']).astype(np.int64);qf=array(source['query']['families']).astype(np.int64)
        ri=array(source['reference']['ids']).astype(np.int64);rf=array(source['reference']['families']).astype(np.int64)
        if len(qi)!=2048 or len(ri)!=4000000 or projection['nested1M_recomputed_and_bit_equal_rows']!=1000000:raise ValueError('Complete fixed nested pair required')
        if original['complete_truth_identity']!=science['truth']['current1M']['complete_truth_identity']:raise ValueError('Original target identity changed')
        regions=array(science['cohorts']['R0']['query_regions_reported'])
        first=common_cohorts(qi,original,regions);second=common_cohorts(qi,current,regions)
        masks={'all':np.ones(len(qi),bool)}
        for label,cohort in [('fixed1M',first),('current4M',second)]:
            masks.update({f'{label}_source_radius_q{i+1}':cohort['source_radius_quartile']==i for i in range(4)})
            masks[label+'_source_boundary_single']=~cohort['source_boundary_multiple'];masks[label+'_source_boundary_multiple']=cohort['source_boundary_multiple']
        masks.update({f'R0_region_{i}':regions==i for i in range(16)})
        write(out/'retained/frozen-cohorts.json',bundle(out/'retained/frozen-cohorts.npz',dict(**masks,original_truth=original_binding,current_truth=current_binding,
            policy=science['cohorts']['construction_order'])))
        # Every cohort is frozen before opening any4M coordinate-quality profile.
        fixed=copy.deepcopy(original);fixed.update(scope='fixed_original_truth_competition',original_truth_binding=original_binding,registered_density_pair=spec['scientific'],
            reference_ids_set_sha256=array_sha256(np.sort(ri)),reference_ids_ordered_sha256=array_sha256(ri),reference_families_sha256=array_sha256(rf))
        fixed['complete_truth_identity']=complete_truth_identity(fixed);fixed['rank_truth_identity']=truth_identity(fixed)
        dest=out/'retained/fixed1M-truth-at4M.json';write(dest,bundle(dest.with_suffix('.npz'),fixed));fixed_binding=bind(dest)
        qc=array(projection['query']['charts']);rc=array(projection['reference']['charts']);qs=Rows(source['query']);rs=Rows(source['reference'])
        inherited=read(checked(spec['original_profiles']))['result']['profiles'];records={};values={};costs={}
        for definition in science['profiles']:
            name=definition['profile_id'];arm=definition['model_key'];tier=definition['reference_count'];alias=definition['alias_of']
            if alias is not None:
                records[name]=dict(records[alias],definition=definition,alias_of=alias);continue
            t=time.monotonic()
            if tier==1000000:
                old_name='H3-u81920--clean' if arm=='H3' else 'H4-R3-u81920--clean';record=inherited[old_name];profile=unbundle(record['profile'])
                if profile['source_truth_identity']!=truth_identity(original) or not np.array_equal(profile['truth_ids'],original['ids']) or not np.array_equal(profile['truth_weights'],original['weights']):raise ValueError('Paid1M profile target/operator differs')
                if not np.array_equal(profile['full_declared_reference_count'],np.full(2048,1000000)):raise ValueError('Paid1M profile population differs')
                truth_binding=original_binding;reused=record['profile']
            else:
                truth=current if definition['truth_mode']=='current' else fixed;truth_binding=current_binding if definition['truth_mode']=='current' else fixed_binding
                qm=array(projection['query'][arm]);rm=array(projection['reference'][arm])
                rank=point_window_rank(qm,rm,qi,ri,truth,query_families=qf,reference_families=rf,query_charts=qc,reference_charts=rc)
                profile=score_from_rank(qi,ri,truth,rank,query_families=qf,reference_families=rf,query_charts=qc,reference_charts=rc,truth_scope=truth['scope'],budget_rounding_rule='ceil')
                profile.update(inverse_budget_50_90=integer_inverse_budgets(profile),zero_recovery=profile['recall']==0,
                    coverage_below_half=profile['coverage']<.5,**source_excess(qs,rs,profile,truth));reused=None
            directory=out/'retained'/name;directory.mkdir(exist_ok=True);write(directory/'profile.json',bundle(directory/'profile.npz',profile));write(directory/'summary.json',dict(populations=summary(profile,masks),definition=definition,
                scope='2048 fixed exposed development families. Same frozen native2D functions and R3membership, exact1M/4M cleanreferences. Current targets and original1M target competition remain separate. All cohort/tail summaries descriptive.',quantiles='Inverse empirical CDF on all defined values, including infinity; finite-only summaries separately labelled.'))
            records[name]=dict(profile=bind(directory/'profile.json'),summary=bind(directory/'summary.json'),definition=definition,source_truth=truth_binding,reused_paid_profile=reused)
            values[name]=profile;costs[name]=time.monotonic()-t
            write(out/'progress.json',dict(completed=list(records),unique_profiles=len(values),elapsed_seconds=time.monotonic()-started))
        invariants=[]
        for tier,mode in [(1000000,'current'),(4000000,'current'),(4000000,'fixed1M')]:
            a=values[f'H3-u81920--clean{tier}--{mode}'];b=values[f'H4-u81920--clean{tier}--{mode}']
            for key in ('coverage','eligible_reference_count'):
                if not np.array_equal(a[key],b[key]):raise ValueError('Same-view H3/H4 eligibility differs')
            invariants.append(dict(tier=tier,truth_mode=mode,same_view_C_payload=True))
        for arm in ('H3','H4'):
            a=values[f'{arm}-u81920--clean1000000--current'];b=values[f'{arm}-u81920--clean4000000--fixed1M']
            if not np.array_equal(a['coverage'],b['coverage']) or np.any(b['recall'][:,:3]>a['recall'][:,:3]+1e-12) or np.any(b['inverse_budget_50_90']<a['inverse_budget_50_90']):raise ValueError('Fixed-target density monotonicity failed')
            invariants.append(dict(arm=arm,fixed_target_C_equal=True,fixed_B15_B250_B2000_nonincreasing=True,inverse_nondecreasing=True))
        write(out/'result.json',dict(status='complete',result=dict(profiles=records,unique_profiles=len(values),logical_profiles=len(records),costs=costs,invariants=invariants,
            frozen_cohorts=bind(out/'retained/frozen-cohorts.json'),scientific=spec['scientific'],projection=bind(spec['projection_result']),reference_chart_counts=np.bincount(rc,minlength=16).tolist(),
            inference='Separate registered nine-block143-endpoint paired uncertainty and scientific claims review still required.'),elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-started));raise
    finally:
        for reader in (qs,rs):
            if reader is not None:reader.close()


if __name__=='__main__':main(sys.argv[1])
