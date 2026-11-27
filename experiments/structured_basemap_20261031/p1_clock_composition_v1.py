"""UNADMITTED exact R4 preparation/progress composition from timing records.

This helper never authenticates files or authorizes a producer. A supervised
caller must join the complete fresh graph/code/cache/router terminal receipts,
scientific/source/event/environment identities and actual exported states.
Only then may its selected grid be used. No development quality is consulted.

The proposal's cache exclusive_feature_seconds means the exact sum of its
three original recorded components below. That old rounded aggregate is a
diagnostic field only and never enters selection or common-cost subtraction.
"""
from fractions import Fraction

from .p1_clock_math_v1 import seconds,computed_seconds,encoded,clock_parts,select_grid


FEATURE_COMPONENTS=('projection_and_cache_seconds','feature_finalization_seconds','model_state_authentication_seconds')
ARMS={'router2':'learned2','router32':'learned32'}


def checked_clock(raw,arms):
    if (not isinstance(raw,dict) or set(raw)!={'semantics','elapsed_seconds','exclusive_arm_seconds','shared_seconds','exact_arm_pipeline_seconds'} or
        raw['semantics']!='p1-unclipped-paired-clock-v1' or set(raw['exclusive_arm_seconds'])!=set(arms) or
        set(raw['exact_arm_pipeline_seconds'])!=set(arms)):
        raise ValueError('Complete original unclipped timing witness required')
    elapsed=seconds(raw['elapsed_seconds']);exclusive={arm:seconds(v) for arm,v in raw['exclusive_arm_seconds'].items()}
    shared,own=clock_parts(raw['elapsed_seconds'],raw['exclusive_arm_seconds'])
    if computed_seconds(raw['shared_seconds'])!=shared or any(computed_seconds(raw['exact_arm_pipeline_seconds'][arm])!=own[arm] for arm in arms):
        raise ValueError('Raw/decomposed clock contradiction')
    return elapsed,exclusive,shared,own


def completed_fit(fit,arms,updates):
    if (fit.get('status')!='complete' or fit.get('timing_policy')!='p1-unclipped-paired-clock-v1' or
        type(fit.get('successful_updates')) is not int or fit['successful_updates']!=81920 or
        type(fit.get('attempted_updates')) is not int or fit['attempted_updates']!=81920 or
        len(fit['history'])!=len(updates)):
        raise ValueError('Fresh complete81920 producer with exact grid required')
    previous=None
    for update,item in zip(updates,fit['history']):
        if type(item.get('successful_updates')) is not int or item['successful_updates']!=update:
            raise ValueError('Incomplete/altered serialized fit grid')
        now=checked_clock(item['raw_clock'],arms)
        if seconds(item['complete_stage_elapsed_seconds'])!=now[0]:raise ValueError('Grid elapsed mismatch')
        if previous is not None and (now[0]<previous[0] or now[2]<previous[2] or
            any(now[1][a]<previous[1][a] or now[3][a]<previous[3][a] for a in arms)):
            raise ValueError('Nonmonotone fit history')
        previous=now
    final=checked_clock(fit['final_raw_clock'],arms)
    if (seconds(fit['attributable_seconds'])!=final[0] or
        set(fit['exclusive_arm_seconds'])!=set(arms) or
        any(seconds(fit['exclusive_arm_seconds'][a])!=final[1][a] for a in arms) or
        final[0]<previous[0] or final[2]<previous[2] or final[1]!=previous[1]):
        raise ValueError('Final closure clock differs from completed fit/export')
    return final


def compose(code_result,cache_result,cache_features,router_result,supervisors):
    """Arithmetic only; inputs are authenticated complete producer records."""
    if any(record.get('status')!='complete' for record in (code_result,cache_result,cache_features,router_result)):
        raise ValueError('Unsuccessful producer cannot supply timing')
    if (cache_result.get('purpose')!='r4_codes' or cache_result.get('code_successful_updates')!=81920 or
        cache_features.get('purpose')!='r4_codes' or set(cache_features['features'])!=set(ARMS.values())):
        raise ValueError('Fresh full paired R4 code cache required')
    code_fit=code_result['fit'];router_fit=router_result['fit']
    complete_code=completed_fit(code_fit,set(ARMS.values()),[0,40960,81920])
    complete_router=completed_fit(router_fit,set(ARMS),list(range(0,81921,1024)))
    construction=code_result['timings']['own_arm_model_construction_seconds']
    model_cache=cache_result['timings']['model_preparation_seconds']
    preparation=router_result['timings']['arm_preparation']
    if set(construction)!=set(ARMS.values()) or set(model_cache)!=set(ARMS.values()) or set(preparation)!=set(ARMS):
        raise ValueError('Exact paired private preparation roster required')
    private={};pieces={};stage_private={'code':Fraction(),'cache':Fraction(),'router':Fraction()}
    for arm,code in ARMS.items():
        record=cache_features['features'][code]
        stages=dict(code=[construction[code],code_fit['final_raw_clock']['exclusive_arm_seconds'][code]],
            cache=[model_cache[code],*[record[name] for name in FEATURE_COMPONENTS]],
            router=[preparation[arm]['exclusive_preparation_seconds']])
        pieces[arm]=dict(code_model_construction=stages['code'][0],code_fit_exclusive=stages['code'][1],
            cache_model_preparation=stages['cache'][0],
            **{name:record[name] for name in FEATURE_COMPONENTS},router_preparation=stages['router'][0])
        private[arm]=list(pieces[arm].values())
        for stage,values in stages.items():stage_private[stage]+=sum((seconds(v) for v in values),Fraction())
    if set(supervisors)!={'graph','code','cache','router'}:
        raise ValueError('Complete graph/code/cache/router supervised time roster required')
    # Whole-clock containment is separate from nonnegative attribution.
    # A plausible private/shared split cannot conceal omitted completed work.
    code_setup=seconds(code_result['timings']['pre_run_setup_seconds'])
    if code_setup<sum((seconds(v) for v in construction.values()),Fraction()):
        raise ValueError('Code setup is shorter than its exclusive construction')
    cache_call=seconds(cache_result['timings']['cache_call_seconds'])
    cache_function=seconds(cache_features['timings']['function_seconds_before_receipt'])
    cache_outer=seconds(cache_result['elapsed_before_receipt_seconds'])
    cache_models=sum((seconds(v) for v in model_cache.values()),Fraction())
    cache_own_features=stage_private['cache']-cache_models
    if cache_function<cache_own_features or cache_call<cache_function or cache_outer<cache_models+cache_call:
        raise ValueError('Cache nested clocks do not contain their complete nonoverlapping work')
    router_setup=seconds(router_result['timings']['pre_run_setup_seconds'])
    engine=router_result['engine_timings']
    constructor=seconds(engine['shared_constructor_seconds']);run=seconds(engine['run_call_seconds'])
    post=seconds(engine['post_fit_exposure_and_binding_seconds']);complete=seconds(engine['complete_function_elapsed_seconds'])
    router_outer=seconds(router_result['elapsed_before_receipt_seconds'])
    if (router_setup<stage_private['router'] or run<complete_router[0] or
        complete<constructor+run+post or router_outer<router_setup+complete):
        raise ValueError('Router nested clocks omit setup, complete fit or post-fit closure')
    lower_bounds={'graph':Fraction(),'code':code_setup+complete_code[0],'cache':cache_outer,'router':router_outer}
    common=[];decomposition={}
    for stage in ('graph','code','cache','router'):
        record=supervisors[stage]
        if set(record)!={'wall_seconds','publication_wait_seconds'}:
            raise ValueError('Raw supervised wall and measured publication-wait duration required')
        wall=seconds(record['wall_seconds']);wait=seconds(record['publication_wait_seconds'])
        if wall-wait<lower_bounds[stage]:
            raise ValueError('Supervisor wall does not contain its complete producer clock: '+stage)
        private_cost=stage_private.get(stage,Fraction())
        grid=seconds(router_fit['history'][-1]['raw_clock']['elapsed_seconds']) if stage=='router' else Fraction()
        residual=wall-wait-private_cost-grid
        if residual<0:raise ValueError('Supervised stage does not contain the measured nonoverlapping work: '+stage)
        common.append(dict(name=stage+'_measured_shared',seconds=encoded(residual),
            reason='Reported supervisor wall minus measured publication wait, private components and router-grid time where applicable.'))
        for interval in ('prelaunch','final_publication'):
            common.append(dict(name=stage+'_'+interval,seconds=None,
                reason='Required shared supervisor work outside its recorded wall interval; not zero or inferred from occupied GPU time.'))
        decomposition[stage]=dict(reported_wall_seconds=record['wall_seconds'],
            measured_publication_wait_seconds=record['publication_wait_seconds'],
            exact_sum_private_seconds=encoded(private_cost),router_grid_seconds=encoded(grid),
            complete_producer_clock_lower_bound_seconds=encoded(lower_bounds[stage]),
            measured_shared_seconds=encoded(residual))
    common.append(dict(name='inherited_source_graph_families_embeddings_and_root_training',seconds=None,
        reason='Required upstream common production not measured by these fresh producers; system parent and source-information exposure remain attributed.'))
    result=select_grid(private,router_fit['history'],common)
    result.update(raw_private_components=pieces,stage_decomposition=decomposition,
        code_final_shared_closure_seconds=encoded(complete_code[0]-seconds(code_fit['history'][-1]['raw_clock']['elapsed_seconds'])),
        router_final_shared_closure_seconds=encoded(complete_router[0]-seconds(router_fit['history'][-1]['raw_clock']['elapsed_seconds'])),
        cache_component_policy='Exact sum of projection_and_cache_seconds, feature_finalization_seconds and model_state_authentication_seconds; rounded exclusive_feature_seconds is never used.',
        admission_scope='Arithmetic only. Full supervised provenance, exact exported-state joins, hardware/precision identity, whole costs and successful complete producer validation are caller prerequisites.')
    return result
