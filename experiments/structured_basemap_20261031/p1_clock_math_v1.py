"""UNADMITTED exact arithmetic for the prospectively reviewed R4 clock.

Pure metadata arithmetic. File/producer/environment authority belongs to the
supervised composer, not these primitives. No quality outcome is an input.
"""
from fractions import Fraction
import copy
import math


ARMS=('router2','router32')
SEMANTICS='p1-r4-exact-attributed-pipeline-progress-v1'


def seconds(value):
    if type(value) not in (int,float) or (type(value) is float and not math.isfinite(value)) or value<0:
        raise ValueError('Finite nonnegative recorded duration required')
    return Fraction(value)


def encoded(value):
    return dict(numerator=value.numerator,denominator=value.denominator)


def computed_seconds(value):
    """Exact rational wire format for already-computed common residuals.

    Raw recorded durations still go through seconds(), never this decoder.
    Requiring the reduced canonical form rejects contradictory encodings.
    """
    if (not isinstance(value,dict) or set(value)!={'numerator','denominator'} or
        type(value['numerator']) is not int or type(value['denominator']) is not int or
        value['numerator']<0 or value['denominator']<=0):
        raise ValueError('Canonical nonnegative computed duration required')
    answer=Fraction(value['numerator'],value['denominator'])
    if encoded(answer)!=value:raise ValueError('Computed duration is not reduced')
    return answer


def clock_parts(elapsed,exclusive):
    if not isinstance(exclusive,dict) or not exclusive or any(type(k) is not str for k in exclusive):
        raise ValueError('Named exclusive intervals required')
    total=seconds(elapsed);own={k:seconds(v) for k,v in exclusive.items()}
    shared=total-sum(own.values(),Fraction())
    if shared<0:raise ValueError('Negative un-clipped shared interval; overlapping clocks are invalid')
    return shared,{k:shared+v for k,v in own.items()}


def select_grid(private_preparation,history,common_terms):
    """Select only the registered0:1024:81920 grid using raw exact clocks.

The caller authenticates full completed paired producers and includes every
required private/common component. Unknown common terms leave absolute time
unknown; unknown private terms cannot identify a time-matched state.
"""
    if not isinstance(private_preparation,dict) or set(private_preparation)!=set(ARMS):
        raise ValueError('Exact fresh R4 pair required')
    if any(not isinstance(v,list) or not v for v in private_preparation.values()):
        raise ValueError('Explicit measured private preparation components required')
    private={arm:sum((seconds(v) for v in values),Fraction()) for arm,values in private_preparation.items()}
    if not isinstance(common_terms,list) or not common_terms:raise ValueError('Explicit common producer attribution required')
    names=set();known_common=Fraction();unknown=[]
    for term in common_terms:
        if not isinstance(term,dict) or set(term)!={'name','seconds','reason'} or type(term['name']) is not str or not term['name'] or term['name'] in names:
            raise ValueError('Unique named common component required')
        if type(term['reason']) is not str or not term['reason']:raise ValueError('Common cost scope/reason required')
        names.add(term['name'])
        if term['seconds'] is None:unknown.append(term['name'])
        elif isinstance(term['seconds'],dict):known_common+=computed_seconds(term['seconds'])
        else:known_common+=seconds(term['seconds'])
    expected=list(range(0,81921,1024))
    if not isinstance(history,list) or len(history)!=len(expected):raise ValueError('Complete registered router grid required')
    grid=[];previous_elapsed=None;previous_exclusive=None;previous_own=None;previous_shared=None
    for step,item in zip(expected,history):
        if not isinstance(item,dict) or type(item.get('successful_updates')) is not int or item['successful_updates']!=step:
            raise ValueError('Missing, duplicate or altered router grid')
        raw=item.get('raw_clock',{})
        if (not isinstance(raw,dict) or set(raw)!={'semantics','elapsed_seconds','exclusive_arm_seconds','shared_seconds','exact_arm_pipeline_seconds'} or
            raw['semantics']!='p1-unclipped-paired-clock-v1' or not isinstance(raw['exclusive_arm_seconds'],dict) or
            set(raw['exclusive_arm_seconds'])!=set(ARMS)):
            raise ValueError('Unclipped exact paired clock witness required')
        elapsed=seconds(raw['elapsed_seconds']);exclusive={k:seconds(v) for k,v in raw['exclusive_arm_seconds'].items()}
        # Read the original durations, never a stored rounded per-arm result.
        shared,own=clock_parts(raw['elapsed_seconds'],raw['exclusive_arm_seconds'])
        if (computed_seconds(raw['shared_seconds'])!=shared or
            not isinstance(raw['exact_arm_pipeline_seconds'],dict) or set(raw['exact_arm_pipeline_seconds'])!=set(ARMS) or
            any(computed_seconds(raw['exact_arm_pipeline_seconds'][a])!=own[a] for a in ARMS)):
            raise ValueError('Stored exact decomposition contradicts original durations')
        if seconds(item.get('complete_stage_elapsed_seconds'))!=elapsed:
            raise ValueError('Grid elapsed and raw timing witness differ')
        if previous_elapsed is not None and (elapsed<previous_elapsed or shared<previous_shared or any(
            exclusive[a]<previous_exclusive[a] or own[a]<previous_own[a] for a in ARMS)):
            raise ValueError('Nonmonotone cumulative timing grid')
        previous_elapsed=elapsed;previous_exclusive=exclusive;previous_own=own;previous_shared=shared
        grid.append((step,own))
    reduced_budget=max(private.values())+min(grid[-1][1].values())
    selected={};unavailable=[]
    for arm in ARMS:
        available=[(step,cost[arm]) for step,cost in grid if private[arm]+cost[arm]<=reduced_budget]
        if not available:
            selected[arm]=None;unavailable.append(arm);continue
        step,cost=available[-1];total=private[arm]+cost
        later=next(((s,c[arm]) for s,c in grid if s>step),None)
        selected[arm]=dict(successful_updates=step,private_preparation_seconds=encoded(private[arm]),
            router_stage_seconds=encoded(cost),reduced_availability_seconds=encoded(total),
            unused_budget_seconds=encoded(reduced_budget-total),
            next_grid_over_budget_seconds=None if later is None else encoded(private[arm]+later[1]-reduced_budget),
            absolute_availability_seconds=None if unknown else encoded(known_common+total),
            holds_final=step==81920)
    return dict(semantics=SEMANTICS,status='identified' if not unavailable else 'unresolved_initialized_state_unavailable',
        selected=selected,unavailable_arms=unavailable,reduced_budget_seconds=encoded(reduced_budget),
        known_common_seconds=encoded(known_common),unknown_common_terms=unknown,
        absolute_budget_seconds=None if unknown else encoded(known_common+reduced_budget),
        common_terms=copy.deepcopy(common_terms),
        interpretation='Conditional attributed progress under shared paired-producer closure. Absolute time is unknown if any common producer/launch time is unknown. Not isolated-arm launch latency or total-program cost.')
