"""Preserve R31 leaf metadata repair and bound transferred CPU scoring to600s."""
from .common import *
from . import bulk_window_routing_v2 as repaired
from .queue_phase_v11 import injected
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate as validate_job
import sys

original=repaired.original
QUAL=ROOT/'reports/bulk-window-transfer-backfill-qualification-v3.json'
REG=ROOT/'registrations/bulk-window-transfer-backfill-admission-v3.json'


def hook(identifier,argv,**kwargs):
    if list(argv)[2:4]==[MODULE+'.bulk_window_routing','score']:
        assert kwargs['seconds']==1200;kwargs=dict(kwargs,seconds=600)
    kwargs=dict(kwargs,dependencies=[*kwargs['dependencies'],QUAL,REG])
    return injected(repaired.job_hook,job=job)(identifier,argv,**kwargs)


def validate():
    repaired.validate();q=read(QUAL)
    assert q['status']=='passed' and q['source']==bind(Path(__file__))
    for b in q['bindings']:assert bind(b['path'])==b
    assert read(REG)['qualification']==bind(QUAL)


def stage(support,count):
    validate();assert tuple(map(int,[support,count])) in original.CASES[1:]
    function=injected(original.stage,job=hook)
    assert function.__code__ is original.stage.__code__;function(support,count)


def qualify():
    repaired.validate();decision=read(original.BASE/'transfer-admitted.json')
    assert decision['transfer_admitted'] and decision['registration']==bind(original.MASTER)
    rp=ROOT/'jobs/r31-support2m-ref1m-score-600s-v2/receipt.json';receipt=read(rp)
    assert receipt['status']=='complete' and receipt['wall_seconds']<60
    stored={};jobs=[]
    def save(path,value):
        key=str(path);assert key not in stored;stored[key]=value
    def fake_bind(path):
        if str(path) in stored:return dict(path=str(path),sha256='fixture')
        return bind(path) if Path(path).exists() else dict(path=str(path),sha256='fixture')
    def capture(identifier,argv,**kwargs):
        spec=dict(id=identifier,argv=list(map(str,argv)),gpu=False,is_fit=False,
            seconds=kwargs['seconds'],threads=kwargs['threads'],memory_gib=kwargs['memory'],disk_gib=kwargs['disk'],
            expected_outputs=list(map(str,kwargs['outputs'])),env=kwargs.get('env',{}))
        validate_job(spec,read(ROOT/'campaign.json'));jobs.append(dict(spec=spec,dependencies=list(map(str,kwargs['dependencies']))))
    adapter=injected(hook,job=capture)
    function=injected(original.stage,job=adapter,immutable=save,bind=fake_bind)
    for support,count in original.CASES[1:]:
        c=original.case(support,count);assert not c['registration'].exists();function(support,count)
    assert len(jobs)==12
    for v in jobs:
        s=v['spec'];argv=s['argv']
        if argv[3]=='route':assert argv[2]==MODULE+'.bulk_window_routing_v2' and s['seconds']==600
        elif argv[3]=='score':assert argv[2]==MODULE+'.bulk_window_routing' and s['seconds']==600
    assert sum(v['spec']['argv'][3]=='score' for v in jobs)==3
    ids=[v['spec']['id'] for v in jobs];outputs=[p for v in jobs for p in v['spec']['expected_outputs']]
    assert len(ids)==len(set(ids)) and len(outputs)==len(set(outputs))
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),
        bindings=[bind(repaired.__file__),bind(original.__file__),bind(repaired.QUAL),bind(repaired.REG),bind(original.MASTER),bind(rp)],
        initial_transfer_decision=bind(original.BASE/'transfer-admitted.json'),
        virtual_transfer_jobs=len(jobs),all_three_remaining_cells_and_all_six_policies_retained=True,
        stage_code_object_and_all_numerical_commands_unchanged=True,leaf_metadata_route_adapter_preserved=True,
        only_transferred_score_maximum_seconds_reduced_1200_to_600=True,
        initial_measured_score_wall_seconds=receipt['wall_seconds'],
        no_new_runtime_forecast_or_completion_guarantee=True,no_new_transfer_window_quality_opened=True,
        no_real_jobs_registered=True,completed_utc=now()))
    print('R31 complete-roster transfer qualified with600-second CPU score bounds.',flush=True)


def admit():
    q=read(QUAL);assert q['status']=='passed' and q['source']==bind(Path(__file__))
    immutable(REG,dict(status='admitted',source=bind(Path(__file__)),qualification=bind(QUAL),
        initial_gate=bind(original.BASE/'transfer-admitted.json'),
        correction='Keep qualified leaf metadata normalization; reduce only each new CPU scorer maximum wall limit from1200to600seconds for existing bounded backfill.',registered_utc=now()))
    for support,count in original.CASES[1:]:stage(support,count)
    print('R31 all three matched transfers queued with the full six-policy roster.',flush=True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
