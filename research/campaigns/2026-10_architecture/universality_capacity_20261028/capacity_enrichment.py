"""Expose measured model/exposure/cost identities beside quality profiles."""
from .common import *
from functools import lru_cache

BUDGET_ORDER=['B15','B250','B2000','fraction_0.01pct','fraction_0.1pct','fraction_1pct']


@lru_cache(maxsize=512)
def bound_json(path,digest):
    return read(checked(dict(path=path,sha256=digest)))


def load(b):return bound_json(b['path'],b['sha256'])


def endpoint(s):
    f=load(s['fit']);u=s['update'];exposure={};curve=None;initial=None
    for b in f['curves']:
        if Path(b['path']).name==f'u{u}.json':curve=load(b);exposure=curve['exposure']
        if Path(b['path']).name=='u0.json':initial=load(b)
    if u==f['successful_updates']:exposure=f['exposure_summary']
    pr=load(s['projection']);matches=[m for m in pr['models'].values() if m['model']['path']==s['model']['path'] and m['model']['sha256']==s['model']['sha256']]
    assert len(matches)==1,('Ambiguous model projection',s['model'])
    latency=matches[0].get('latency',{});a=exposure.get('positive_anchor',{});b=exposure.get('positive_target',{})
    all_rows=max(a.get('distinct_rows',0),b.get('distinct_rows',0))==f['actual_n']
    result=dict(encoder='MONET DINO1536 with inherited frozen PCA768' if s['dataset']=='monet' else 'OpenAlex DenseOn768',
        input_dimension=768,parameter_count=f['parameter_count'],weight_payload_fp32_bytes=f['weight_bytes_fp32'],
        serialized_inference_model_bytes=f['inference_models'][str(u)]['bytes'],actual_training_rows=f['actual_n'],training_families=f['distinct_training_families'],
        distinct_positive_anchor_rows=a.get('distinct_rows'),distinct_positive_target_rows=b.get('distinct_rows'),
        distinct_supervised_rows=f['actual_n'] if all_rows else None,
        distinct_supervised_families=f['distinct_training_families'] if all_rows else None,
        exposure_scope='Union proven complete by a positive endpoint count' if all_rows else 'Endpoint counts retained; their union is not inferred',
        positive_pair_events_at_checkpoint=a.get('events'),negative_pair_events_at_checkpoint=exposure.get('negative_anchor',{}).get('events'),
        common_schedule_horizon=650874,checkpoint_horizon_status='complete' if u==650874 else 'partial_common_schedule_checkpoint',
        parent_fit_final_updates=f['successful_updates'],parent_fit_stage_seconds=f['fit_seconds'],
        checkpoint_curve_elapsed_since_initial_seconds=(datetime.fromisoformat(curve['completed_utc'])-datetime.fromisoformat(initial['completed_utc'])).total_seconds() if curve and initial else None,
        fit_cost_scope='Parent stage time includes all its registered updates/diagnostics. Curve-window time is not full stage occupancy or an independent prefix-fit measurement.',
        raw_input_preprocessing_required='Frozen PCA plus source decoding/normalization' if s['dataset']=='monet' else 'Source decoding/normalization',
        cold_end_to_end_service_latency='not_measured',application_acceptance='not_assessed_exploratory',
        retrieval_vs_display='Native16D retrieval; no2D display claim' if s.get('dimension',2)==16 else 'Native2D; application acceptance untested',
        draw_fit_uncertainty='not_estimated_single_stream_A_seed42',quality_interval_scope='conditional_query_family_bootstrap',
        fit_report=s['fit']['path'],projection_report=s['projection']['path'])
    for batch in [1,256,4096]:
        timing=latency.get(str(batch),{})
        for q in ['p50_seconds','p95_seconds']:result[f'warm_gpu_model_only_batch{batch}_{q}']=timing.get(q)
    result['inference_timing_scope']='Warm FP32 GPU model only; synchronization included, source preprocessing/transfer/index/search/request costs excluded.'
    return result


def quality(g):
    assert set(g['budgets'])==set(BUDGET_ORDER)
    result=dict(mean_coverage=g['mean_coverage'],mean_excluded_mass=g['mean_excluded_mass'],
        source_excess_top15_candidate_mean=g['distance_excess_top15']['mean'],source_excess_top15_candidate_p99=g['distance_excess_top15']['p99'])
    for j,name in enumerate(BUDGET_ORDER):
        b=g['budgets'][name];ci=g['recall_uncertainty']['ci95_percentile'][j]
        for key in ['mean_recall','p05_recall','p50_recall','p95_recall','mean_actual_B_over_eligible_reference_count','mean_requested_B_over_full_reference_count']:result[name+'_'+key]=b[key]
        result[name+'_ci95_low'],result[name+'_ci95_high']=ci
        result[name+'_zero_fraction']=g['zero_recovery_fraction'][j]
        result[name+'_eligible_but_missed_mass']=max(0.,g['mean_coverage']-b['mean_recall'])
    iv=g['inverse_budget'];assert iv['targets']==[.1,.25,.5,.75,.9] and iv['quantile_levels']==[.1,.5,.9,.95,.99]
    for i,target in enumerate(iv['targets']):
        for j,quantile in enumerate(iv['quantile_levels']):result[f'inverse_recovery{int(target*100)}pct_query_p{int(quantile*100)}']=iv['quantiles'][i][j]
        result[f'inverse_recovery{int(target*100)}pct_unreachable_fraction']=iv['unreachable_fraction'][i]
    return result
