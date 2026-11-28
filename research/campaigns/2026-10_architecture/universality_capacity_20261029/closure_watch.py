"""Observe the existing deadline service; never starts jobs or alters authority."""
from .common import *
from .operational import contract
import resource
import signal
import subprocess
import time


def units():
    names=['basemap-universality-capacity-batch2.service',
           'basemap-universality-capacity-batch2-closeout.timer',
           'basemap-universality-capacity-batch2-closeout.service',
           'basemap-universality-capacity-batch2-report.service']
    command=['systemctl','--user','show',*names,'-p','Id','-p','ActiveState','-p','SubState','-p','MainPID','-p','Result','-p','ExecMainStatus']
    result=subprocess.run(command,capture_output=True,text=True,timeout=10,check=True)
    return [dict(line.split('=',1) for line in block.splitlines() if '=' in line) for block in result.stdout.strip().split('\n\n')]


def run():
    initial=resource.getrusage(resource.RUSAGE_SELF);children=resource.getrusage(resource.RUSAGE_CHILDREN);started=time.monotonic()
    deadline=datetime.fromisoformat(contract()['deadline_utc']);stop=deadline.timestamp()+180
    charge=ROOT/'accounting/closure-watch-v1.json';assert not charge.exists()
    signal.signal(signal.SIGTERM,lambda signum,frame:exit(143))
    previous=None;last_log=0
    print(json.dumps(dict(status='watching_existing_deadline_service',pid=os.getpid(),deadline_utc=deadline.isoformat(),numerical_work_authorized=False)),flush=True)
    try:
        while time.time()<stop:
            state=units();receipt=ROOT/'reports/batch2-closeout-v1.json'
            observed=dict(observed_utc=now(),watch_pid=os.getpid(),units=state,closeout_receipt_present=receipt.exists())
            write(ROOT/'reports/closure-watch-live-v1.json',observed)
            signature=json.dumps(dict(units=state,receipt=receipt.exists()),sort_keys=True)
            if signature!=previous or time.monotonic()-last_log>=300:
                print(json.dumps(observed),flush=True);previous=signature;last_log=time.monotonic()
            by={a['Id']:a for a in state}
            if receipt.exists() and all(by[n]['ActiveState'] in ('inactive','failed') for n in ['basemap-universality-capacity-batch2.service','basemap-universality-capacity-batch2-closeout.service','basemap-universality-capacity-batch2-report.service']):
                immutable(ROOT/'reports/closure-observed-v1.json',dict(status='observed_terminal_closure',observed_utc=now(),closure=bind(receipt),units=state,scope='Observation only; final scientific/resource completion verification remains the agent responsibility.'))
                print(json.dumps(dict(status='terminal_closure_observed',receipt=str(receipt),audit_status=read(receipt)['audit_status'])),flush=True);return
            time.sleep(20)
        print(json.dumps(dict(status='closeout_observation_timeout',utc=now(),deadline_utc=deadline.isoformat())),flush=True)
    finally:
        usage=resource.getrusage(resource.RUSAGE_SELF);child=resource.getrusage(resource.RUSAGE_CHILDREN)
        cpu=usage.ru_utime+usage.ru_stime-initial.ru_utime-initial.ru_stime+child.ru_utime+child.ru_stime-children.ru_utime-children.ru_stime
        immutable(charge,dict(id='closure-watch-v1',category='preparation',card='shared',cpu_seconds=cpu+.1,gpu_stage_seconds=0,wall_seconds=time.monotonic()-started,updated_utc=now(),basis='Measured CPU for observing the existing deadline service; no numerical/GPU work or extension.'))


if __name__=='__main__':run()
