"""Keep bounded workers alive if the queue's reporting/accounting path faults."""
from .common import *
from . import queue_v3 as parent
from .operational import contract
import math,time,traceback

REG=ROOT/'registrations/operations-controller-guard-v4.json'


def validate_records(records):
    for name,value in records:
        if 'cpu_seconds' not in value:continue
        assert isinstance(value.get('category'),str) and isinstance(value.get('card'),str), f'Accounting schema: {name}'
        for key in ('cpu_seconds','gpu_stage_seconds'):
            number=float(value.get(key,0));assert math.isfinite(number) and number>=0, f'Accounting value: {name}/{key}'


def validate_ledger():
    validate_records([(str(p),read(p)) for p in (ROOT/'accounting').glob('*.json')])


def guarded(call):
    try:call();return None
    except Exception:return traceback.format_exc()


def main():
    r=read(REG)
    for b in r['sources']:checked(b)
    faults=0
    while datetime.now(timezone.utc)<datetime.fromisoformat(contract()['deadline_utc']):
        # A malformed ledger blocks new admission. Existing independent
        # schedulers continue enforcing their own time/resource/deadline caps.
        problem=guarded(validate_ledger)
        if problem is None:
            problem=guarded(parent.main)
            if problem is None:return
        faults+=1
        value=dict(status='admission_held_for_review',registration=bind(REG),pid=os.getpid(),faults_this_process=faults,
            traceback=problem,updated_utc=now(),policy='No new work until the ledger/controller path is valid. Existing bounded worker processes are not signalled.')
        write(ROOT/'controller-fault.json',value)
        with (ROOT/'audits/controller-faults-v4.jsonl').open('a') as f:f.write(json.dumps(value)+'\n')
        time.sleep(20)


if __name__=='__main__':main()
