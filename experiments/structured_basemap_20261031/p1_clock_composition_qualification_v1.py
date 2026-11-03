"""UNEXECUTED exact composition fixtures; no real producers or admission."""
import copy
from fractions import Fraction

from . import p1_clock_composition_v1 as composition


def raw(elapsed,left,right,names):
    def wire(value):
        value=Fraction(value);return dict(numerator=value.numerator,denominator=value.denominator)
    return dict(semantics='p1-unclipped-paired-clock-v1',elapsed_seconds=elapsed,
        exclusive_arm_seconds={names[0]:left,names[1]:right},
        shared_seconds=wire(Fraction(elapsed)-Fraction(left)-Fraction(right)),
        exact_arm_pipeline_seconds={names[0]:wire(Fraction(elapsed)-Fraction(right)),
                                    names[1]:wire(Fraction(elapsed)-Fraction(left))})


def fit(updates,clocks):
    return dict(status='complete',timing_policy='p1-unclipped-paired-clock-v1',
        successful_updates=81920,attempted_updates=81920,
        history=[dict(successful_updates=k,complete_stage_elapsed_seconds=c['elapsed_seconds'],raw_clock=copy.deepcopy(c))
                 for k,c in zip(updates,clocks)],final_raw_clock=copy.deepcopy(clocks[-1]),
        attributable_seconds=clocks[-1]['elapsed_seconds'],exclusive_arm_seconds=copy.deepcopy(clocks[-1]['exclusive_arm_seconds']))


def inputs():
    code_names=('learned2','learned32');router_names=('router2','router32')
    code=dict(status='complete',timings=dict(own_arm_model_construction_seconds={'learned2':1,'learned32':2},pre_run_setup_seconds=4),
        fit=fit([0,40960,81920],[raw(1,0,0,code_names),raw(16,5,10,code_names),raw(31,10,20,code_names)]))
    cache=dict(status='complete',purpose='r4_codes',code_successful_updates=81920,
        timings=dict(model_preparation_seconds={'learned2':3,'learned32':4},cache_call_seconds=21),elapsed_before_receipt_seconds=30)
    features=dict(status='complete',purpose='r4_codes',timings=dict(function_seconds_before_receipt=20),features={
        'learned2':dict(projection_and_cache_seconds=5,feature_finalization_seconds=1,model_state_authentication_seconds=1,exclusive_feature_seconds=7),
        'learned32':dict(projection_and_cache_seconds=6,feature_finalization_seconds=2,model_state_authentication_seconds=1,exclusive_feature_seconds=9)})
    router=dict(status='complete',timings=dict(pre_run_setup_seconds=10,arm_preparation={
        'router2':dict(exclusive_preparation_seconds=2),'router32':dict(exclusive_preparation_seconds=3)}),
        engine_timings=dict(shared_constructor_seconds=1,run_call_seconds=246,
            post_fit_exposure_and_binding_seconds=5,complete_function_elapsed_seconds=252),elapsed_before_receipt_seconds=270,
        fit=fit(list(range(0,81921,1024)),[raw(1+3*i,i,2*i,router_names) for i in range(81)]))
    code['fit'].update(final_raw_clock=raw(33,10,20,code_names),attributable_seconds=33)
    router['fit'].update(final_raw_clock=raw(245,80,160,router_names),attributable_seconds=245)
    supervisors={key:dict(wall_seconds=wall,publication_wait_seconds=wait) for key,wall,wait in
        [('graph',10,1),('code',50,1),('cache',40,2),('router',300,1)]}
    return [code,cache,features,router,supervisors]


def qualify():
    original=inputs();result=composition.compose(*original)
    assert result['status']=='identified'
    assert result['known_common_seconds']=={'numerator':93,'denominator':1}
    assert result['reduced_budget_seconds']=={'numerator':119,'denominator':1}
    assert result['absolute_budget_seconds'] is None and len(result['unknown_common_terms'])==9
    assert result['selected']['router2']['successful_updates']==81920
    assert result['selected']['router32']['successful_updates']==40960
    assert result['selected']['router2']['private_preparation_seconds']=={'numerator':23,'denominator':1}
    assert result['selected']['router32']['private_preparation_seconds']=={'numerator':38,'denominator':1}
    assert result['code_final_shared_closure_seconds']=={'numerator':2,'denominator':1}
    assert result['router_final_shared_closure_seconds']=={'numerator':4,'denominator':1}
    for key,expected in [('graph',9),('code',16),('cache',15),('router',53)]:
        assert result['stage_decomposition'][key]['measured_shared_seconds']=={'numerator':expected,'denominator':1}
    changed=copy.deepcopy(original);changed[4]['graph']['wall_seconds']=10**400
    large=composition.compose(*changed)
    assert [v['successful_updates'] for v in large['selected'].values()]==[81920,40960]
    changed=copy.deepcopy(original);changed[2]['features']['learned2']['exclusive_feature_seconds']=999999
    assert composition.compose(*changed)==result,'Rounded derived aggregate entered scientific selection'
    changed=copy.deepcopy(original);owned=composition.compose(*changed)
    changed[0]['timings']['own_arm_model_construction_seconds']['learned2']=999
    assert owned==result,'Caller metadata mutation changed the returned timing record'
    # A hand boundary where using the old rounded aggregate changes the state.
    boundary=inputs();code,cache,features,router,supervisors=boundary
    for name in ('learned2','learned32'):
        code['timings']['own_arm_model_construction_seconds'][name]=0
        cache['timings']['model_preparation_seconds'][name]=0
        for component in composition.FEATURE_COMPONENTS:features['features'][name][component]=0
    code['fit']=fit([0,40960,81920],[raw(0,0,0,('learned2','learned32')) for _ in range(3)])
    for name in ('router2','router32'):router['timings']['arm_preparation'][name]['exclusive_preparation_seconds']=0
    for name,value in zip(composition.FEATURE_COMPONENTS,(.1,.2,.3)):features['features']['learned2'][name]=value
    rounded=.1+.2+.3
    router['fit']=fit(list(range(0,81921,1024)),[
        raw(0 if i==0 else rounded+(i-1)/100,0,0 if i==0 else rounded+(i-1)/100,('router2','router32')) for i in range(81)])
    exact_result=composition.compose(*boundary)
    assert exact_result['selected']['router32']['successful_updates']==0
    rounded_input=copy.deepcopy(boundary)
    for name,value in zip(composition.FEATURE_COMPONENTS,(rounded,0,0)):rounded_input[2]['features']['learned2'][name]=value
    assert composition.compose(*rounded_input)['selected']['router32']['successful_updates']==1024
    failures=0
    changes=[
        lambda v:v[0].update(status='failed'),
        lambda v:v[0]['fit'].update(successful_updates=40960),
        lambda v:v[0]['fit'].update(attempted_updates=81921),
        lambda v:v[0]['fit'].update(timing_policy='old-clipped'),
        lambda v:v[0]['fit']['history'].pop(1),
        lambda v:v[1].update(code_successful_updates=40960),
        lambda v:v[2]['features'].pop('learned2'),
        lambda v:v[0]['timings']['own_arm_model_construction_seconds'].update(learned2=None),
        lambda v:v[3]['fit']['history'].pop(40),
        lambda v:v[3]['fit'].update(attributable_seconds=999),
        lambda v:v[4].pop('graph'),
        lambda v:v[4]['code'].update(wall_seconds=1),
        lambda v:v[4]['cache'].update(publication_wait_seconds=-1),
        lambda v:v[4]['router'].update(quality_selected_stop=81920),
        lambda v:v[4]['code'].update(wall_seconds=35),
        lambda v:v[4]['router'].update(wall_seconds=267),
        lambda v:v[0]['fit'].update(final_raw_clock=raw(100,10,20,('learned2','learned32')),attributable_seconds=100),
        lambda v:v[3]['fit'].update(final_raw_clock=raw(500,80,160,('router2','router32')),attributable_seconds=500),
        lambda v:v[2]['timings'].update(function_seconds_before_receipt=15),
        lambda v:v[1]['timings'].update(cache_call_seconds=19),
        lambda v:v[1].update(elapsed_before_receipt_seconds=27),
        lambda v:v[4]['cache'].update(wall_seconds=31),
        lambda v:v[3]['engine_timings'].update(run_call_seconds=240),
        lambda v:v[3]['engine_timings'].update(complete_function_elapsed_seconds=247),
        lambda v:v[3].update(elapsed_before_receipt_seconds=257),
    ]
    for change in changes:
        bad=inputs();change(bad)
        try:composition.compose(*bad)
        except (ValueError,TypeError,KeyError):failures+=1
        else:raise AssertionError('Invalid completed timing composition accepted')
    return dict(status='passed',malformed_cases_rejected=failures,
        hand_private_and_common_cost_oracles=True,exact_component_boundary_distinguishes_rounded_aggregate=True,
        unknown_common_absolute_cost_preserved=True,common_shift_invariant=True,returned_metadata_owned=True,
        scope='Synthetic timing arithmetic only; no real producer/export/source/hardware authentication or execution admission.')
