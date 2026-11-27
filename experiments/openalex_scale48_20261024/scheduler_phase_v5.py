"""Preserve enforcement while applying four hash-bound output reservations."""
from .common import *
from . import scheduler_phase_v4 as previous
from . import neural_disk_reservation as policy
from .queue_phase_v11 import injected
from datetime import timedelta
from types import SimpleNamespace
import tempfile
import sys

QUAL=ROOT/'reports/scheduler-phase-v5-qualification-v1.json'
effective=policy.effective


def effective_limits(spec,contract,root,active):
    adjusted=effective(spec)
    states=[dict(s,spec=effective(s['spec'])) for s in active]
    return previous.adapted_limits()(adjusted,contract,root,states)


def annotated_write(path,value):
    if Path(path).name=='receipt.json':
        value=dict(value,output_reservation_policy=bind(policy.REG),output_reservation_qualification=bind(QUAL),
            output_reservation_adapter=bind(Path(__file__)),original_spec_and_numerical_command_preserved=True)
    previous.annotated_write(path,value)


def adapted_run():return injected(previous.adapted_run(),limits=effective_limits,write=annotated_write)


def qualify():
    q=read(policy.QUAL);assert q['status']=='passed' and q['source']==bind(policy.__file__)
    assert read(previous.QUAL)['source']==bind(previous.__file__)
    original_spec=read(q['jobs'][policy.IDS[0]]['spec']['path'])
    use=lambda s:policy.effective(s,q['jobs'])
    with tempfile.TemporaryDirectory(prefix='neural-disk-limits-',dir=ROOT/'data') as temp:
        root=Path(temp);cap=dict(host_memory_job_aggregate_gib=102,host_available_floor_gib=20,
            cpu_threads_total_cap=24,data_free_floor_gib=60,root_free_floor_gib=20,
            new_disk_bytes_cap=110*1024**3,cpu_core_hours_cap=880,gpu_stage_hours_cap=40)
        stamp=datetime.now(timezone.utc);contract=dict(deadline_utc=(stamp+timedelta(hours=48)).isoformat(),
            new_fit_cutoff_utc=(stamp+timedelta(hours=45)).isoformat(),resources=cap)
        cpu=dict(id='fixture-cpu',spec=dict(id='fixture-cpu',gpu=False,is_fit=True,seconds=100,
            memory_gib=64,threads=4,disk_gib=.2))
        def gate(spec,active,allocated=109,free=1000,contract=contract):
            fn=injected(previous.adapted_limits(),disk_used=lambda _:allocated*1024**3,
                memory_available=lambda:1000*1024**3,
                shutil=SimpleNamespace(disk_usage=lambda _:SimpleNamespace(free=free*1024**3)))
            return fn(spec,contract,root,active)
        assert gate(original_spec,[cpu])=='campaign disk budget'
        assert gate(use(original_spec),[cpu]) is None
        assert gate(use(original_spec),[cpu],allocated=109.31)=='campaign disk budget'
        assert gate(use(original_spec),[cpu],free=60.69)=='data free-space reserve'
        # Reducing an active bound reservation uses the same immutable spec check.
        active=dict(id=original_spec['id'],spec=original_spec)
        small=dict(id='fixture-diagnostic',gpu=False,is_fit=False,seconds=100,memory_gib=2,threads=1,disk_gib=.1)
        assert gate(small,[active])=='campaign disk budget'
        assert gate(small,[dict(active,spec=use(original_spec))]) is None
        checks=0
        for changed in [dict(small,memory_gib=103),dict(small,threads=25),dict(small,seconds=200000)]:
            assert gate(changed,[],allocated=0)==gate(use(changed),[],allocated=0) is not None;checks+=1
        for amount in [0,100,109,111]:
            assert gate(small,[],allocated=amount)==gate(use(small),[],allocated=amount);checks+=1
    assert adapted_run().__code__ is previous.adapted_run().__code__
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),previous=bind(previous.__file__),
        previous_qualification=bind(previous.QUAL),policy=bind(policy.__file__),policy_qualification=bind(policy.QUAL),
        same_numerical_run_code_object=True,unbound_resource_check_replays=checks,
        new_and_active_bound_reservations_checked=True,global_disk_and_free_floor_boundaries_preserved=True,
        job_specs_receipt_ids_and_numerical_argv_unchanged=True,completed_utc=now()))
    print('Scheduler output-reservation adapter qualified.',flush=True)


def main():
    q=read(QUAL);assert q['status']=='passed' and q['source']==bind(Path(__file__))
    for key in ['previous','previous_qualification','policy','policy_qualification']:assert bind(q[key]['path'])==q[key]
    assert read(policy.REG)['qualification']==bind(policy.QUAL)
    injected(previous.original.main,run=adapted_run())()


if __name__=='__main__':
    if sys.argv[1:]==['qualify']:qualify()
    else:main()
