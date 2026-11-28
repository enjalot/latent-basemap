"""UNINSTALLED native synthetic qualification for P4 trainer and serving.

No CLI or dataset discovery. Run only inside an independently admitted
single-thread numerical stage. Tiny synthetic source/graph inputs do not
measure real1M graph/source loading, full working sets or full-card cost.
"""
from __future__ import annotations

import copy
import os
import math
from pathlib import Path

import numpy as np
import torch

from basemap.pumap.parametric_umap.models.mlp import ResidualBottleneckMLP
from . import p4_components_v1 as components
from . import p4_events_v1 as events
from . import p4_training_v5 as training
from .p4_model_assets_v2 import PointMap, construct
from .p1_model_assets_v2 import load_exact_state
from . import p4_observer_v7 as observations


def require(condition,message):
    if not bool(condition):raise AssertionError(message)


def rejected(function,label):
    try:function()
    except (ValueError,RuntimeError,FloatingPointError,FileExistsError,BaseExceptionGroup):return label
    raise AssertionError('Invalid P4 operation was accepted: '+label)


def make(stage,device,output,*,warm_models=None,observer=None,observe=False):
    # Initialization uses a scoped CPU generator; construction has no persistent
    # global RNG side effect. The exact fitted fixture uses unchanged modules.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(27110031)
        source=torch.randn((37,768),dtype=torch.float32)*.1
        source=source/torch.linalg.vector_norm(source,dim=1,keepdim=True)
        parent=components.FrozenParent(ResidualBottleneckMLP(768,1024,3,num_layers=3,neck_fraction=.75))
        roster=training.ROSTERS[stage]
        models={name:construct(name,1.) for name in roster}
    if stage=='residual':
        if warm_models is None:raise ValueError('Actual completed warm producers required in residual fixture')
        joint,control=components.clone_joint_and_control(warm_models['warm-JC'])
        models=dict(J=joint,C=control,R_HX=copy.deepcopy(warm_models['warm-R_HX']))
        require(all(a is not b and torch.equal(a,b) for a,b in zip(joint.parameters(),control.parameters())),
            'Actual warm J/C copy is aliased or unequal')
    rows=[sorted({(i+1)%37,(i+2)%37,(i+36)%37}) for i in range(37)]
    offsets=[0]
    for row in rows:offsets.append(offsets[-1]+len(row))
    stream=events.Events(torch.tensor(offsets,device=device,dtype=torch.int64),
        torch.tensor([v for row in rows for v in row],device=device,dtype=torch.int64),
        torch.arange(37,device=device,dtype=torch.int64)+1000,stage=stage,
        identity={'synthetic_graph':'37-cycle-3-neighbors-v1'})
    identity={key:{'qualification_fixture':key} for key in (
        'scientific_registration','stage_registration','source_role','source_graph',
        'parent','calibration','implementation','precision','initializers')}
    identity['fixture']='p4-native-synthetic-paired-trainer-v3'
    if observe:
        if observer is not None:raise ValueError('One explicit observer required')
        fixed=observations.make_fixed_packs(stream.offsets.cpu().numpy(),stream.targets.cpu().numpy(),stream.ids.cpu().numpy())
        observer=observations.Observer(fixed,dict(fixture='fixed37-source-observer-native-v1'))
    fit=training.PairedFit({k:v.to(device) for k,v in models.items()},source.to(device),parent.to(device),
        stream,{k:1. for k in models},identity,output,mode='qualification',selected_endpoint=128,observer=observer)
    for name in fit.models:fit.validate_optimizer(name,0,.001)
    return fit


def numerical_state(fit):
    return dict(models={k:v.state_dict() for k,v in fit.models.items()},
        optimizers={k:v.state_dict() for k,v in fit.optimizers.items()},
        stream=fit.stream.state_dict(),statistics=fit.statistics,observer=None if fit.observer is None else fit.observer.state_dict())


def check_resume(stage,device,output,*,warm_models=None):
    continuous=make(stage,device,output/'continuous',warm_models=warm_models,observe=stage=='residual');first=make(stage,device,output/'prefix',warm_models=warm_models,observe=stage=='residual')
    warm_display_initial={k:{n:v.detach().cpu().clone() for n,v in m.state_dict().items()
        if n.startswith(('display.','decoder_input.'))} for k,m in first.models.items()} if stage=='warm' else None
    prefix_update=8 if stage=='residual' else 64
    expected=continuous.run();prefix=first.run(stop_after=prefix_update)
    require(expected['status']=='complete' and prefix['status']=='safely_checkpointed','Wrong complete/prefix statuses')
    require(first.saved_update==prefix_update and first.stream.successful_updates==prefix_update,'No committed prefix boundary')
    resumed=make(stage,device,output/'resumed',warm_models=warm_models,observe=stage=='residual')
    resumed.restore(first.output/'latest.pt',first.tape_path,expected_start=prefix_update,
        prior_occupied_seconds=prefix['occupied_seconds'])
    actual=resumed.run()
    require(actual['status']=='complete' and actual['successful_updates']==128,'Continuation did not reach exact endpoint')
    a=training.tree_digest(numerical_state(continuous));b=training.tree_digest(numerical_state(resumed))
    require(a==b,'Continuous/resumed model/optimizer/events/statistics differ')
    require(continuous.tape_path.read_bytes()==resumed.tape_path.read_bytes(),'Serialized accepted-event tape differs')
    require(expected['event_hash_chain']==actual['event_hash_chain'],'Accepted event chain differs')
    require(actual['occupied_seconds']>=prefix['occupied_seconds'],'Prior occupied interval disappeared')
    require(set(actual['exclusive_seconds'])==set(continuous.models),'Missing actual arm cost')
    require(all(not p.requires_grad and p.grad is None for p in resumed.parent.parameters()),'Parent entered training graph')
    if stage=='warm':
        for name,values in warm_display_initial.items():
            require(all(torch.equal(v,resumed.models[name].state_dict()[k].cpu()) for k,v in values.items()),
                'Warm stage changed a display block')
    if stage=='residual':
        initial=torch.load(first.output/'C-u0.pt',map_location='cpu',weights_only=False)['model']
        require(any(not torch.equal(initial[k],resumed.models['C'].state_dict()[k].cpu())
            for k in initial if k.startswith('encoder.')),'Actual C encoder did not continue learning')
    observer_checks=None if stage!='residual' else check_observer_evidence(first,continuous,resumed)
    return dict(status='passed',stage=stage,accepted_updates=128,prefix=prefix_update,numerical_state_sha256=a,observer_checks=observer_checks,
        tape_sha256=actual['accepted_tape_sha256'],event_hash_chain=actual['event_hash_chain'],
        continuous_seconds=expected['occupied_seconds'],prefix_seconds=prefix['occupied_seconds'],
        resumed_cumulative_seconds=actual['occupied_seconds']),resumed


def check_failure(device,output,*,warm_models,fault):
    failed=make('residual',device,output/'partial-failure',warm_models=warm_models)
    before=training.state_identity(failed.models)
    target='C' if fault=='exception' else 'J'
    original=failed.optimizers[target].step
    def fail(*args,**kwargs):
        if fault=='exception':raise FloatingPointError('Injected failure after J update, before C optimizer')
        value=original(*args,**kwargs)
        next(iter(failed.optimizers['J'].state.values()))['exp_avg_sq'].flatten()[0]=float('inf')
        return value
    failed.optimizers[target].step=fail
    try:rejected(failed.run,'partial-optimizer-'+fault)
    finally:failed.optimizers[target].step=original
    require(training.state_identity(failed.models)!=before,'Fault did not occur after an actual model change')
    require(failed.stream.successful_updates==0 and failed.saved_update==0,'Partial update advanced safe cursor')
    require(failed.tape_path.read_bytes()==b'','Partial update entered accepted tape')
    require(failed.failure['in_memory_state_resumable'] is False,'Failed state claims resumability')
    rejected(failed.checkpoint,'checkpoint-partial');rejected(failed.step,'repeat-partial')
    restored=make('residual',device,output/'after-failure',warm_models=warm_models)
    restored.restore(failed.output/'latest.pt',failed.tape_path,expected_start=0,
        prior_occupied_seconds=failed.elapsed())
    restored.run(stop_after=1)
    clean=make('residual',device,output/'clean-one',warm_models=warm_models);clean.run(stop_after=1)
    require(training.tree_digest(numerical_state(restored))==training.tree_digest(numerical_state(clean)),
        'Resuming last safe boundary differs from clean first update')
    return dict(status='passed',actual_partial_model_change=True,no_partial_event_or_tape_commit=True,
        last_safe_checkpoint=0,exact_clean_first_update_after_new_attempt=True)


def check_restore_rejection(device,output):
    initial=make('warm',device,output/'initial');record=initial.run(stop_after=1)
    checkpoint=torch.load(initial.output/'latest.pt',map_location='cpu',weights_only=False)
    results=[]
    fields=('identity','successful_updates','stream','latent_lengths','moment','step','betas','eps','weight_decay','foreach','fused','state_roster')
    for index,field in enumerate(fields):
        bad=copy.deepcopy(checkpoint)
        if field=='identity':bad[field]['fixture']='changed'
        elif field=='successful_updates':bad[field]=2
        elif field=='stream':bad[field]['anchor_counts'][0]+=1
        elif field=='latent_lengths':bad[field]['warm-JC']=2.
        else:
            state=bad['optimizers']['warm-JC'];key=next(iter(state['state']))
            if field=='moment':state['state'][key]['exp_avg_sq'].flatten()[0]=float('inf')
            elif field=='step':state['state'][key]['step'].fill_(2.)
            elif field=='state_roster':del state['state'][key]
            else:state['param_groups'][0][field]={'betas':(.8,.999),'eps':1e-6,'weight_decay':.02,'foreach':True,'fused':True}[field]
        path=output/f'malformed-{index}.pt';training.atomic_torch_save(path,bad)
        fit=make('warm',device,output/f'reject-{index}')
        try:
            results.append(rejected(lambda:fit.restore(path,initial.tape_path,expected_start=1,
                prior_occupied_seconds=record['occupied_seconds']),'resume-'+field))
            rejected(fit.run,'run-after-rejected-'+field)
            require(fit.failure is not None,'Rejected restore left healthy instance')
        finally:
            if not fit.tape.closed:fit.tape.close();fit.closed=True
    return dict(status='passed',rejected=results,failed_restore_poisoned=True)


def freeze(model):
    model.eval();model.requires_grad_(False);return model


def check_serving(fit,output):
    output.mkdir();source=fit.source.detach().cpu().numpy().copy()
    parent=PointMap(fit.parent);overview=parent.project(source)['coordinates'];result={}
    for arm,model in fit.models.items():
        frozen=freeze(copy.deepcopy(model));mapper=PointMap(fit.parent,frozen)
        baseline=mapper.project(source,include_code=True)
        require(np.array_equal(mapper.project(source,state=0)['coordinates'],overview),'s0 changed exact parent')
        reverse=np.arange(len(source))[::-1].copy()
        reordered=mapper.project(source[reverse].copy(),include_code=True)
        for key in baseline:require(np.array_equal(reordered[key],baseline[key][reverse]),'Canonical order dependence '+arm+'/'+key)
        for row in (0,7,31):
            singleton=mapper.project(source[row:row+1],include_code=True)
            for key in baseline:require(np.array_equal(singleton[key][0],baseline[key][row]),'Singleton dependence '+arm+'/'+key)
        rows=np.array([31,7,31,0,18,7],np.int64)
        mixed=mapper.project(source[rows].copy(),include_code=True)
        for key in baseline:require(np.array_equal(mixed[key],baseline[key][rows]),'Mixed/duplicate dependence '+arm+'/'+key)
        path=output/(arm+'.pt');training.atomic_torch_save(path,training.cpu_copy(frozen.state_dict()))
        restored=construct(arm,float(frozen.display.radius));load_exact_state(restored,torch.load(path,map_location='cpu',weights_only=False))
        replay=PointMap(fit.parent,freeze(restored.to(fit.device))).project(source,include_code=True)
        for key in baseline:require(np.array_equal(replay[key],baseline[key]),'Serialized serving changed '+arm+'/'+key)
        # Equal bytes with a different Parameter must still invalidate a fixed
        # serving object. Restoration below is only within this fixture copy.
        module=next(m for m in frozen.modules() if isinstance(m,torch.nn.Linear))
        original=module.weight;module.weight=torch.nn.Parameter(original.detach().clone(),requires_grad=False)
        rejected(lambda:mapper.project(source),'replaced-serving-parameter-'+arm)
        module.weight=original
        if isinstance(frozen,components.BottleneckResidual):
            previous=frozen.stop_display;frozen.stop_display=not previous
            rejected(lambda:mapper.project(source),'changed-serving-configuration-'+arm)
            frozen.stop_display=previous
        with torch.no_grad():next(frozen.parameters()).add_(0)
        rejected(lambda:mapper.project(source),'mutated-serving-state-'+arm)
        result[arm]=dict(parent_exact=True,canonical_order_singleton_mixed_duplicate_reload_exact=True,
            mutation_rejected=True,coordinate_sha256=__import__('hashlib').sha256(baseline['coordinates'].tobytes()).hexdigest())
    return dict(status='passed',arms=result,scope='Actual full-shape parent/new modules on37synthetic canonical points; real inherited-parent/source/calibration remains unqualified.')


def check_finalization(device,output):
    fit=make('warm',device,output/'failed-flush')
    real=fit.tape
    class FailingFlush:
        def flush(self):raise OSError('Injected tape flush failure')
        def __getattr__(self,name):return getattr(real,name)
    fit.tape=FailingFlush()
    try:fit.run()
    except BaseExceptionGroup as error:
        require(len(error.exceptions)==2,'Original and final flush errors were not both preserved')
    else:raise AssertionError('Finalization fixture unexpectedly succeeded')
    require(real.closed and fit.closed,'Flush failure skipped actual close')
    require(fit.stream.successful_updates==0 and fit.failure['in_memory_state_resumable'] is False,
        'I/O failure advanced or left a reusable attempt')
    return dict(status='passed',no_updates=True,underlying_descriptor_closed=True,both_failures_preserved=True)


def check_observer_evidence(prefix,continuous,resumed):
    state=prefix.observer.state_dict();end=resumed.observer.state_dict();results=[]
    require(set(end['checkpoints'])=={'0','128'},'Required initial/final observer checkpoints missing')
    require(len(end['actual_steps'])==16 and len(end['gradient_norms'])==3,'Required native observation cadence missing')
    require(end['windows'][0]['count']==128 and end['windows'][0]['attempted_count']==128,'Actual observer window counts differ')
    require(training.tree_digest(end)==training.tree_digest(continuous.observer.state_dict()),'Resumed observations differ from continuous')
    for fault in ('packs','actual_omitted','actual_duplicate','gradient_omitted','checkpoint_omitted','pair_omitted',
                  'active_lr','active_missing_loss','active_nan_loss'):
        test=observations.Observer(prefix.observer.packs,prefix.observer.identity);test.bind(prefix)
        bad=training.cpu_copy(state if fault not in ('gradient_omitted',) else end)
        u=prefix.stream.successful_updates if fault!='gradient_omitted' else 128
        if fault=='packs':bad['fixed_packs_sha256']='0'*64
        elif fault=='actual_omitted':bad['actual_steps'].pop()
        elif fault=='actual_duplicate':bad['actual_steps'].append(copy.deepcopy(bad['actual_steps'][-1]))
        elif fault=='gradient_omitted':bad['gradient_norms'].pop()
        elif fault=='checkpoint_omitted':del bad['checkpoints']['0']
        elif fault=='pair_omitted':bad['checkpoints']['0']['arms']['J']['pairs'].pop()
        elif fault=='active_lr':bad['active_window']['learning_rates'][0]=.002
        elif fault=='active_missing_loss':del bad['active_window']['losses']['J'][0]['latent']
        else:bad['active_window']['losses']['J'][0]['latent']=float('nan')
        results.append(rejected(lambda:test.load_state_dict(bad,successful_updates=u),'observer-'+fault))
    zero=observations.gradient_record({'p':np.array([1.])},{'p':np.array([0.])})['p']
    require(zero['weighted_norm_ratio'] is None and zero['cosine'] is None,'Zero latent norm did not preserve undefined policy')
    require(observations.fraction(0,0)==dict(count=0,denominator=0,fraction=None,status='empty_denominator'),
        'Empty diagnostic denominator fabricated a fraction')
    probe=observations.Observer(prefix.observer.packs,prefix.observer.identity);probe.bind(prefix)
    probe.packs[0]['left'][0]+=1
    rejected(probe.state_dict,'mutated-fixed-pack')
    for checkpoint in end['checkpoints'].values():
        for arm in checkpoint['arms'].values():
            require(arm['state1_parent_equal_rows']['denominator']==37 and arm['state1_parent_equal_components']['denominator']==111,
                'Missing state1 parent equality population')
            require(arm['undefined_gradient_cosines']==arm['undefined_weighted_norm_ratios'],'Undefined-count policy differs')
    return dict(status='passed',resume_state_exact=True,initial_final_checkpoint_observers=2,
        required_actual_steps=16,final_gradient_arm_records=3,malformed_rejections=results,
        empty_denominator_and_zero_norm_qualified=True,
        scope='37 synthetic canonical points with actual full-shape modules; actual residual updates and all16 fixed diagnostic packs. No real population prevalence or production cost.')


def check_binding_failure(device,output):
    class FailingObserver:
        def bind(self,fit):
            self.fit=fit
            raise ValueError('Injected observer binding failure')
    observer=FailingObserver()
    rejected(lambda:make('warm',device,output/'binding-failure',observer=observer),'observer-bind')
    fit=observer.fit
    require(fit.tape.closed and fit.closed,'Failed observer binding leaked writable tape')
    require(fit.failure is not None and not fit.failure['in_memory_state_resumable'],'Failed binding did not poison attempt')
    require(fit.stream.successful_updates==0,'Binding failure performed updates')
    return dict(status='passed',descriptor_closed=True,attempt_poisoned=True,no_updates=True)


def check_entry_failure(device,output):
    fit=make('warm',device,output/'entry-clock-failure')
    original=training.synchronized_time
    def fail(*args,**kwargs):raise RuntimeError('Injected CUDA/clock setup failure')
    training.synchronized_time=fail
    try:rejected(fit.run,'entry-clock')
    finally:training.synchronized_time=original
    require(fit.tape.closed and fit.closed and fit.failure is not None,'Failed entry setup leaked an unpoisoned attempt')
    require(fit.stream.successful_updates==0 and fit.failure['in_memory_state_resumable'] is False,'Entry failure performed updates')
    return dict(status='passed',descriptor_closed=True,attempt_poisoned=True,no_updates=True)


def check_observer_scalar_arithmetic():
    # Independent small exact cases: do not use a second Observer as the oracle.
    q=np.zeros((4,768),np.float64);n=q.copy();b=q.copy()
    n[:,0]=[1,1,2,3];b[:,0]=[2,2,2,2]
    yq=np.zeros((4,3),np.float64);yn=yq.copy();yb=yq.copy()
    yn[:,0]=[10,3.8,20,20];yb[:,0]=[1,0,0,0]
    result=observations.inversion_record(q,n,b,yq,yn,yb,1.,7)
    require(result['pack']==7 and result['total']==4 and result['source_verified']==2
        and result['source_ties']==1 and result['other_source_order']==1 and result['parent_inversions']==2,
        'Source ordering/tie/inversion denominator differs from scalar oracle')
    require(result['inversion_mask'].tolist()==[True,True,False,False],'Invalid source order entered inversion denominator')
    require(result['ball_certified']==dict(count=1,denominator=2,fraction=.5,status='defined')
        and result['box_certified']==dict(count=2,denominator=2,fraction=1.,status='defined')
        and result['either_certified']==dict(count=2,denominator=2,fraction=1.,status='defined'),'Independent ball/box certificate counts differ')
    half=1/math.sqrt(3)
    expected_box=[10-2*half-math.sqrt((1+2*half)**2+2*(2*half)**2),3.8-2*half-2.,18-2*half,18-2*half]
    require(np.array_equal(result['source_qn'].numpy(),np.array([1.,1.,4.,9.]))
        and np.array_equal(result['source_qb'].numpy(),np.array([4.,4.,4.,4.])),'Ordered source squared distances differ')
    require(np.allclose(result['parent_gap'].numpy(),[9.,3.8,20.,20.],rtol=0,atol=1e-14)
        and np.allclose(result['box_gap'].numpy(),expected_box,rtol=0,atol=1e-14),'Scalar gap arithmetic differs')
    empty=observations.inversion_record(q[2:],n[2:],b[2:],yq[2:],yn[2:],yb[2:],1.,8)
    require(empty['parent_inversions']==0 and empty['either_certified']['fraction'] is None,'Empty inversion denominator fabricated prevalence')
    gradient=observations.gradient_record({'p':np.array([1.,2.])},{'p':np.array([-3.,1.])})['p']
    expected=dict(display_norm=math.sqrt(5),latent_norm=math.sqrt(10),dot=-1.,
        cosine=-1/math.sqrt(50),weighted_norm_ratio=.1*math.sqrt(2),competition_proxy=4.9)
    require(all(math.isclose(gradient[k],v,rel_tol=0,abs_tol=1e-14) for k,v in expected.items()),'Independent gradient arithmetic differs')
    delta=observations.actual_delta_record(np.array([1.,2.]),np.array([.25,-.5]))
    require(delta['display_gradient_dot_actual_delta']==-.75
        and delta['actual_delta_norm']==math.sqrt(.3125),'Actual-step sign/dot/norm arithmetic differs')
    equality=observations.parent_equality(np.array([[0,0,0],[1,2,3],[4,5,6]]),
        np.array([[0,0,0],[1,2,4],[7,8,9]]))
    require(equality['state1_parent_equal_rows']==dict(count=1,denominator=3,fraction=1/3,status='defined')
        and equality['state1_parent_equal_components']==dict(count=5,denominator=9,fraction=5/9,status='defined'),'Parent equality row/component counts differ')
    return dict(status='passed',independent_controlled_triples=4,source_orders=['strict','tie','reverse'],
        ball_and_box_certificate_counts_qualified=True,box_stronger_than_ball_case=True,empty_denominator=True,
        gradient_and_actual_delta_oracles=True,parent_equality_rows_and_components=True,
        scope='Small controlled FP64 arithmetic cases; not a prevalence or convergence claim.')


def run_fixture_suite(device,output):
    output=Path(output)
    if output.exists():raise FileExistsError('Fresh owned fixture directory required')
    output.mkdir(parents=True)
    warm,warm_fit=check_resume('warm',device,output/'warm')
    residual,fit=check_resume('residual',device,output/'residual',warm_models=warm_fit.models)
    return dict(status='passed',observer_scalar_arithmetic=check_observer_scalar_arithmetic(),warm_resume=warm,residual_resume=residual,
        partial_failure=check_failure(device,output/'failures',warm_models=warm_fit.models,fault='exception'),
        nonfinite_moment=check_failure(device,output/'moment-failure',warm_models=warm_fit.models,fault='moment'),
        failed_finalization=check_finalization(device,output/'finalization'),
        failed_binding=check_binding_failure(device,output/'binding'),
        failed_entry=check_entry_failure(device,output/'entry'),
        restore_rejection=check_restore_rejection(device,output/'rejects'),
        serving=check_serving(fit,output/'serving'),
        workload=dict(committed_packs=517,partially_attempted_packs=2,successful_optimizer_steps=1296,backward_calls=1300,per_device=True,
            additional_observer_autograd_calls='Four complete checkpoint diagnostics:4*16*3*(32+3) interface derivatives plus4*16*3*2 fixed-pack loss derivatives;32 observed actual packs*3 display derivatives. These are observations, no optimizer steps.'),
        scope='Native synthetic committed model/optimizer/event resume and fixed-state serving only. No scientific quality, source1Mgraph, full production observer/working-set or complete-cost admission.')
