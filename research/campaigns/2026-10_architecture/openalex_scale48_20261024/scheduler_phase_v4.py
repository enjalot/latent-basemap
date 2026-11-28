"""The existing enforcing scheduler with unique-inode allocated-disk accounting."""
from .common import *
from . import scheduler_phase_v3 as original
from . import physical_storage as storage
from .queue_phase_v11 import injected
from datetime import timedelta
from types import SimpleNamespace
import tempfile
import sys


QUAL=ROOT/'reports/scheduler-phase-v4-qualification-v1.json'


def annotated_write(path,value):
    if Path(path).name=='receipt.json':
        value=dict(value,disk_accounting=dict(policy='unique allocated file inodes',
            adapter=bind(Path(__file__)),qualification=bind(QUAL),counter=bind(storage.__file__)))
    original.write(path,value)


def adapted_limits():return injected(original.limits,disk_used=storage.disk_used)
def adapted_run():return injected(original.run,disk_used=storage.disk_used,limits=adapted_limits(),write=annotated_write)


def qualify():
    q=read(storage.QUAL);assert q['status']=='passed' and q['source']==bind(storage.__file__)
    assert adapted_limits().__code__ is original.limits.__code__
    assert adapted_run().__code__ is original.run.__code__
    with tempfile.TemporaryDirectory(prefix='scheduler-storage-',dir=ROOT/'data') as temp:
        root=Path(temp);a=root/'a';a.write_bytes(bytes(range(256))*32);(root/'b').hardlink_to(a)
        physical=storage.disk_used(root);logical=original.disk_used(root);assert physical<logical
        cap=dict(host_memory_job_aggregate_gib=102,host_available_floor_gib=20,
            cpu_threads_total_cap=24,data_free_floor_gib=60,root_free_floor_gib=20,
            new_disk_bytes_cap=physical,cpu_core_hours_cap=880,gpu_stage_hours_cap=40)
        contract=dict(deadline_utc=(datetime.now(timezone.utc)+timedelta(hours=2)).isoformat(),resources=cap)
        spec=dict(is_fit=False,seconds=1,threads=1,memory_gib=1,disk_gib=0,gpu=False)
        fake=dict(memory_available=lambda:1024*1024**3,
            shutil=SimpleNamespace(disk_usage=lambda p:SimpleNamespace(free=1024*1024**3)))
        old=injected(original.limits,**fake);new=injected(adapted_limits(),**fake)
        assert old(spec,contract,root,[])=='campaign disk budget'
        assert new(spec,contract,root,[]) is None
        smaller=dict(contract,resources=dict(cap,new_disk_bytes_cap=physical-1))
        assert new(spec,smaller,root,[])=='campaign disk budget'
        for change in [dict(threads=25),dict(memory_gib=103),dict(seconds=10000)]:
            assert old(dict(spec,**change),contract,root,[])==new(dict(spec,**change),contract,root,[]) is not None
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),original=bind(original.__file__),
        counter=bind(storage.__file__),counter_qualification=bind(storage.QUAL),
        run_and_limits_original_code_objects=True,unique_allocation_boundary_checked=True,
        thread_memory_deadline_gates_unchanged=True,all_resource_caps_unchanged=True,
        receipt_adds_accounting_provenance_only=True,completed_utc=now()))
    print('Unique-inode scheduler accounting qualified')


def main():
    q=read(QUAL);assert q['status']=='passed' and q['source']==bind(Path(__file__))
    for key in ['original','counter','counter_qualification']:assert bind(q[key]['path'])==q[key]
    injected(original.main,run=adapted_run())()


if __name__=='__main__':
    if sys.argv[1:]==['qualify']:qualify()
    else:main()
