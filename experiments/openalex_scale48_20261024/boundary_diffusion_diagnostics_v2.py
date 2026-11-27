"""Resolve R31's diagnostic baseline key to the frozen R33 bulk12 control."""
from .common import *
from . import boundary_diffusion_routing as experiment
from . import bulk_window_diagnostics as original
from .queue_phase_v11 import injected
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate as validate_job
import sys

QUAL=ROOT/'reports/boundary-diffusion-diagnostics-qualification-v2.json'
REG=ROOT/'registrations/boundary-diffusion-diagnostics-admission-v2.json'


def reader(support,count):
    path=experiment.case(support,count)['scores']
    def adapted(name):
        value=read(name)
        if Path(name)==path:
            assert set(value['scores'])==set(experiment.ARMS) and 'owner_only' not in value['scores']
            return dict(value,scores=dict(value['scores'],owner_only=value['scores']['bulk12_replay']))
        return value
    return adapted


def routine(support,count):
    def publish(path,value):
        immutable(path,dict(value,diagnostic_baseline_adapter=bind(Path(__file__)),
            diagnostic_baseline_qualification=bind(QUAL),diagnostic_baseline_admission=bind(REG)))
    return injected(original.run,experiment=experiment,read=reader(support,count),immutable=publish)


def validate():
    experiment.validate();q=read(QUAL)
    assert q['status']=='passed' and q['source']==bind(Path(__file__))
    for b in q['bindings']:assert bind(b['path'])==b
    assert read(REG)['qualification']==bind(QUAL)


def run(support,count):
    validate();function=routine(support,count)
    assert function.__code__ is original.run.__code__;function(support,count)


def hook(identifier,argv,**kwargs):
    argv=list(argv)
    if argv[2:4]==[MODULE+'.boundary_diffusion_routing','diagnostics']:
        argv[2:4]=[MODULE+'.boundary_diffusion_diagnostics_v2','run'];identifier+='-baseline-v2'
        kwargs=dict(kwargs,dependencies=[*kwargs['dependencies'],QUAL,REG])
    return job(identifier,argv,**kwargs)


def successor(submit=hook):
    identifier='r33-support2m-ref1m-diagnostics';item=read(ROOT/'queue'/(identifier+'.json'));spec=read(item['job']['path'])
    submit(identifier,spec['argv'],seconds=spec['seconds'],threads=spec['threads'],memory=spec['memory_gib'],
        disk=spec['disk_gib'],outputs=spec['expected_outputs'],dependencies=item['dependencies'],priority=item['priority'],env=spec['env'])


def qualify():
    experiment.validate();c=experiment.case(*experiment.CASES[0]);index=read(c['scores'])
    alias=reader(*experiment.CASES[0])(c['scores'])
    assert set(alias['scores'])==set(experiment.ARMS)|{'owner_only'}
    assert alias['scores']['owner_only']==index['scores']['bulk12_replay']
    assert {k:v for k,v in alias.items() if k!='scores'}=={k:v for k,v in index.items() if k!='scores'}
    for k in experiment.ARMS:assert alias['scores'][k]==index['scores'][k]
    first=read(alias['scores']['owner_only']['path']);assert first['truth']==read(index['scores']['bulk12_replay']['path'])['truth']
    for support,count in experiment.CASES:
        f=routine(support,count);assert f.__code__ is original.run.__code__
        assert all(f.__globals__[k] is v for k,v in original.run.__globals__.items() if k not in ['experiment','read','immutable'])
    identifier='r33-support2m-ref1m-diagnostics';rp=ROOT/'jobs'/identifier/'receipt.json';receipt=read(rp)
    assert receipt['status']=='failed' and not c['diagnostics'].exists()
    assert not (c['folder']/'diagnostics').exists()
    stored={};jobs={};calls=[]
    def publish(path,value):
        key=str(path);assert key not in stored;stored[key]=json.loads(json.dumps(value))
    def fake_bind(path):
        if str(path) in stored:return dict(path=str(path),sha256='fixture')
        return bind(path) if Path(path).exists() else dict(path=str(path),sha256='fixture')
    def capture(identifier,argv,**kwargs):
        spec=dict(id=identifier,argv=list(map(str,argv)),gpu=False,is_fit=False,
            seconds=kwargs['seconds'],threads=kwargs['threads'],memory_gib=kwargs['memory'],disk_gib=kwargs['disk'],
            expected_outputs=list(map(str,kwargs['outputs'])),env=kwargs.get('env',{}))
        validate_job(spec,read(ROOT/'campaign.json'));row=dict(spec=spec,dependencies=list(map(str,kwargs['dependencies'])),priority=kwargs['priority'])
        if identifier in jobs:assert jobs[identifier]==row
        else:jobs[identifier]=row
        calls.append(identifier)
    adapter=injected(hook,job=capture);successor(adapter)
    stage=injected(experiment.stage,job=adapter,immutable=publish,bind=fake_bind)
    for support,count in experiment.CASES[1:]:
        assert not experiment.case(support,count)['registration'].exists();stage(support,count)
    assert len(calls)==16 and len(jobs)==15
    outputs=[p for j in jobs.values() for p in j['spec']['expected_outputs']];assert len(outputs)==len(set(outputs))
    assert sum(j['spec']['argv'][2]==MODULE+'.boundary_diffusion_diagnostics_v2' for j in jobs.values())==4
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),
        bindings=[bind(experiment.__file__),bind(original.__file__),bind(experiment.MASTER),bind(experiment.QUAL),bind(rp)],
        baseline_alias_is_exact_existing_bulk12_score_binding=True,no_persisted_index_changed=True,
        original_diagnostics_code_object_and_all_numerical_globals_unchanged=True,
        failed_job_had_no_partial_diagnostic_arrays=True,unique_virtual_jobs=len(jobs),
        all_three_conditional_transfers_and_all_five_policies_retained=True,
        four_diagnostic_jobs_use_adapter_other_numerical_commands_resources_unchanged=True,
        no_real_jobs_written=True,no_transfer_quality_opened=True,completed_utc=now()))
    print('R33 baseline metadata alias qualified;15 unique repair/transfer jobs.',flush=True)


def admit():
    q=read(QUAL);assert q['status']=='passed' and q['source']==bind(Path(__file__))
    immutable(REG,dict(status='admitted',source=bind(Path(__file__)),qualification=bind(QUAL),
        initial_decision=bind(experiment.BASE/'transfer-admitted.json'),
        correction='In memory only, resolve the inherited diagnostic owner_only baseline key to the existing bulk12_replay score. No score or metric arithmetic changes.',registered_utc=now()))
    identifier='r33-support2m-ref1m-diagnostics'
    immutable(ROOT/'queue-cancelled'/(identifier+'.json'),dict(successor=identifier+'-baseline-v2',admission=bind(REG),
        reason='Original diagnostic baseline label differs from R33 control; failed before outputs.',cancelled_utc=now()))
    successor()
    for support,count in experiment.CASES[1:]:injected(experiment.stage,job=hook)(support,count)
    print('R33 initial diagnostic repaired and complete matched transfer roster queued.',flush=True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
