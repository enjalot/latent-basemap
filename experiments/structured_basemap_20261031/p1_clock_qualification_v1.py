"""UNEXECUTED bounded R4 timing arithmetic fixtures, without model/data I/O.

No admission or CLI. These arithmetic fixtures need a registered post-controls
qualification alongside the actual paired CPU/CUDA instrumentation fixtures.
They do not authenticate scientific producers, exports or resource receipts.
"""
import copy
from fractions import Fraction
import math

from . import p1_clock_math_v1 as clocks


def fraction_wire(value):
    value=Fraction(value)
    return {'numerator':value.numerator,'denominator':value.denominator}


def record(index,elapsed,exclusive2,exclusive32):
    # Independent explicit two-arm decomposition used only in synthetic input.
    total=Fraction(elapsed);left=Fraction(exclusive2);right=Fraction(exclusive32)
    return dict(successful_updates=index*1024,complete_stage_elapsed_seconds=elapsed,
        raw_clock=dict(semantics='p1-unclipped-paired-clock-v1',elapsed_seconds=elapsed,
            exclusive_arm_seconds={'router2':exclusive2,'router32':exclusive32},
            shared_seconds=fraction_wire(total-left-right),
            exact_arm_pipeline_seconds={'router2':fraction_wire(total-right),
                                        'router32':fraction_wire(total-left)}))


def qualify():
    count=0
    def reject(operation):
        nonlocal count
        try:operation()
        except (ValueError,TypeError):count+=1;return
        raise AssertionError('Invalid timing evidence accepted')
    private={'router2':[10.0],'router32':[20.0]}
    history=[record(i,1+3*i,i,2*i) for i in range(81)]
    common=[dict(name='shared',seconds=123.0,reason='Synthetic common work')]
    def choose(preparation=private,grid=history,terms=common):
        return clocks.select_grid(preparation,grid,terms)
    value=choose();count+=1
    assert value['status']=='identified'
    assert value['reduced_budget_seconds']=={'numerator':101,'denominator':1}
    assert value['absolute_budget_seconds']=={'numerator':224,'denominator':1}
    assert value['selected']['router2']['successful_updates']==81920
    assert value['selected']['router2']['holds_final'] is True
    assert value['selected']['router32']['successful_updates']==40960
    assert value['selected']['router32']['unused_budget_seconds']=={'numerator':0,'denominator':1}
    assert value['selected']['router32']['next_grid_over_budget_seconds']=={'numerator':2,'denominator':1}
    huge=choose(terms=[dict(name='huge',seconds=10**400,reason='Exact common shift')]);count+=1
    assert huge['reduced_budget_seconds']==value['reduced_budget_seconds']
    assert [v['successful_updates'] for v in huge['selected'].values()]==[81920,40960]
    unknown=choose(terms=common+[dict(name='unmeasured',seconds=None,reason='Unknown common publication')]);count+=1
    assert unknown['absolute_budget_seconds'] is None and unknown['unknown_common_terms']==['unmeasured']
    assert [v['successful_updates'] for v in unknown['selected'].values()]==[81920,40960]
    assert all(v['absolute_availability_seconds'] is None for v in unknown['selected'].values())
    exact=choose(terms=[dict(name='computed',seconds={'numerator':1,'denominator':3},reason='Computed exact residual')]);count+=1
    assert exact['absolute_budget_seconds']=={'numerator':304,'denominator':3}
    mutable=copy.deepcopy(common);isolated=choose(terms=mutable);mutable[0]['seconds']=999;count+=1
    assert isolated['common_terms']==common and isolated['known_common_seconds']=={'numerator':123,'denominator':1}
    changed=choose(preparation={'router2':[100],'router32':[0]});count+=1
    assert [v['successful_updates'] for v in changed['selected'].values()]==[81920,81920]
    epsilon=2.0**-40
    late=[record(i,1+3*i+(epsilon if i>=40 else 0),i,2*i+(epsilon if i>=40 else 0)) for i in range(81)]
    chosen=choose(grid=late);count+=1
    assert chosen['selected']['router32']['successful_updates']==39936
    early=[record(i,101+3*i,i,100+2*i) for i in range(81)]
    unavailable=choose(preparation={'router2':[0],'router32':[0]},grid=early);count+=1
    assert unavailable['status']=='unresolved_initialized_state_unavailable'
    assert unavailable['selected']['router32'] is None and unavailable['selected']['router2']['successful_updates']==81920
    # Exact binary64 arithmetic differs from prematurely rounded sum/subtract.
    shared,own=clocks.clock_parts(1.0,{'a':0.1,'b':0.2});count+=1
    assert shared==Fraction(1)-Fraction(0.1)-Fraction(0.2)
    assert own['a']==Fraction(1)-Fraction(0.2)
    reject(lambda:clocks.clock_parts(1,{'a':0.8,'b':0.8}))
    for invalid in [True,-1,float('nan'),float('inf'),float('-inf'),None,'1',{'numerator':1,'denominator':1}]:
        reject(lambda invalid=invalid:clocks.seconds(invalid))
    for invalid in [{'numerator':2,'denominator':6},{'numerator':1,'denominator':0},
                    {'numerator':True,'denominator':1},{'numerator':1,'denominator':1.0},
                    {'numerator':-1,'denominator':3},{'numerator':1,'denominator':3,'extra':0}]:
        reject(lambda invalid=invalid:clocks.computed_seconds(invalid))
    for preparation in [{'router2':[None],'router32':[1]}, {'router2':[],'router32':[1]},
                        {'router2':[1]}, {'router2':[1],'router32':[1],'other':[1]}]:
        reject(lambda preparation=preparation:choose(preparation=preparation))
    for grid in [history[:-1],history+[history[-1]],history[:40]+[history[39]]+history[41:]]:
        reject(lambda grid=grid:choose(grid=grid))
    mutations=[
        lambda x:x[40].update(successful_updates=True),
        lambda x:x[40].update(complete_stage_elapsed_seconds=122),
        lambda x:x[40]['raw_clock'].update(semantics='old-clipped'),
        lambda x:x[40]['raw_clock'].update(shared_seconds={'numerator':2,'denominator':1}),
        lambda x:x[40]['raw_clock']['exact_arm_pipeline_seconds'].update(router2={'numerator':999,'denominator':1}),
        lambda x:x[40]['raw_clock']['exclusive_arm_seconds'].update(other=0),
        lambda x:x[40]['raw_clock'].update(extra=0),
        lambda x:x.__setitem__(40,record(40,119,40,80)),
        lambda x:x.__setitem__(40,record(40,121,38,80)),
        lambda x:x.__setitem__(40,record(40,121,40,100)),
        lambda x:x.__setitem__(40,record(40,110,40,60)),
    ]
    for change in mutations:
        bad=copy.deepcopy(history);change(bad);reject(lambda bad=bad:choose(grid=bad))
    # All elapsed/exclusive/own cumulative values increase; only shared falls.
    overlapping=[record(i,10+3*i,i,i) for i in range(81)]
    overlapping[40]=record(40,130,41,41)
    reject(lambda:choose(grid=overlapping))
    for terms in [[],common*2,[dict(name='missing',seconds=0)],
                  [dict(name='bad',seconds=-1,reason='Invalid duration')]]:
        reject(lambda terms=terms:choose(terms=terms))
    return dict(status='passed',assertion_groups=count,semantics=clocks.SEMANTICS,
        numerical_model_training=False,
        limitations=['No supervised producer/export/environment authentication',
                    'No actual CPU/CUDA or resumed timing path qualification',
                    'No deployment latency, storage or complete-cost measurement'])
