"""Apply the existing qualified label-only repair to later dynamic admissions."""
from .common import *
from . import bounded_metric_job_ids as repair
import fcntl
import os
import time

REG=ROOT/'registrations/metric-label-maintenance-v1.json'


def run():
    lock=(ROOT/'.metric-label-maintenance.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    q=read(repair.QUAL);r=read(repair.REG)
    assert q['status']=='passed' and q['source']==r['source']==bind(repair.__file__)
    if not REG.exists():
        immutable(REG,dict(status='registered',source=bind(Path(__file__)),existing_policy=bind(repair.REG),
            existing_qualification=bind(repair.QUAL),interval_seconds=20,
            scope='Check only for newly queued labels exceeding120characters. Invoke the unchanged qualified sweep, which refuses fits and started/receipt-dependent work. Original arguments, resources, numerical outputs and prerequisites remain exact; only the label gets an audited alias.',
            stop_at=read(ROOT/'campaign.json')['deadline_utc'],registered_utc=now()))
    assert read(REG)['source']==bind(Path(__file__))
    write(ROOT/'metric-label-maintenance.json',dict(pid=os.getpid(),source=bind(Path(__file__)),registration=bind(REG),started_utc=now()))
    while time.time()<datetime.fromisoformat(read(REG)['stop_at']).timestamp():
        pending=[]
        for p in (ROOT/'queue').glob('*.json'):
            if len(p.stem)<=120 or (ROOT/'queue-cancelled'/p.name).exists():continue
            if not (ROOT/'jobs'/p.stem/'state.json').exists() and not (ROOT/'jobs'/p.stem/'receipt.json').exists():pending.append(p)
        if pending:
            print(now(),'new overlong labels',len(pending),flush=True);repair.sweep()
        time.sleep(20)
    print(now(),'campaign deadline reached; label maintenance complete',flush=True)


if __name__=='__main__':run()
