"""Register and activate the guarded controller without stopping live workers."""
from .common import *
from . import queue_v4 as guarded
from .scheduler_v3 import admission_lock,alive
import subprocess,time,sys


def run():
    unit=Path('/home/enjalot/.config/systemd/user/basemap-universality-capacity-batch2.service')
    before=unit.read_text();assert MODULE+'.queue_v3' in before and 'KillMode=control-group' in before
    final=before.replace(MODULE+'.queue_v3',MODULE+'.queue_v4');temporary=final.replace('KillMode=control-group','KillMode=process')
    audit=ROOT/'audits/controller-guard-v4';audit.mkdir(parents=True,exist_ok=True)
    for name,value in [('unit-before.service',before),('unit-handoff.service',temporary),('unit-final.service',final)]:
        p=audit/name;assert not p.exists();p.write_text(value)
    valid=[('fixture',dict(cpu_seconds=1.,gpu_stage_seconds=0.,category='preparation',card='shared'))]
    guarded.validate_records(valid)
    rejected=[]
    for value in (dict(cpu_seconds=1),dict(cpu_seconds=-1,category='preparation',card='shared'),dict(cpu_seconds=float('nan'),category='preparation',card='shared')):
        try:guarded.validate_records([('invalid_fixture',value)])
        except (AssertionError,ValueError):rejected.append(True)
        else:raise AssertionError('Invalid accounting accepted')
    def fixture():raise KeyError('intentional guard fixture')
    assert 'intentional guard fixture' in guarded.guarded(fixture)
    assert guarded.guarded(lambda:None) is None
    guarded.validate_ledger()
    sources=[__file__,guarded.__file__,guarded.parent.__file__,RUNTIME/'progress.py',RUNTIME/'scheduler.py',RUNTIME/'scheduler_v3.py',RUNTIME/'common.py',RUNTIME/'operational.py']
    qualification=audit/'qualification.json';immutable(qualification,dict(status='passed',valid_ledger_accepted=True,invalid_fixtures_rejected=len(rejected),
        controller_exception_is_returned_without_termination=True,current_ledger_valid=True,created_utc=now()))
    immutable(guarded.REG,dict(status='registered',experiment_id='UC-B2-controller-guard-v4',created_utc=now(),sources=[bind(p) for p in sources],
        incident=bind(ROOT/'registrations/operations-accounting-restart-recovery-v1.json'),qualification=bind(qualification),
        unit_before=bind(audit/'unit-before.service'),unit_handoff=bind(audit/'unit-handoff.service'),unit_final=bind(audit/'unit-final.service'),
        change='Wrap the unchanged v3queue. Validate accounting before entry; catch ordinary controller/report exceptions in the persistent service process. Invalid ledger holds admission and records fault, without signalling independent bounded workers. Retry controller path every20seconds after review/correction.',
        boundary='No change to numerical algorithms, scheduler resource admission, leases, deadlines, budget arithmetic, job identities or timeouts. BaseException/system termination remains a shutdown. FinalKillMode remainscontrol-group for existing deadlinecloseout.',
        activation='Temporarily setKillMode=process and reload, restart only the queue controller, verify existing live worker identities or completed receipts, then restoreKillMode=control-group without another restart.'))
    live=[]
    with admission_lock(ROOT):
        for p in (ROOT/'jobs').glob('*/state.json'):
            s=read(p)
            if s['status']=='running' and (alive(s.get('child',{})) or alive(s.get('controller',{}))):live.append(s)
        immutable(audit/'live-before.json',dict(observed_utc=now(),states=live))
        tmp=unit.with_suffix('.service.tmp');tmp.write_text(temporary);os.replace(tmp,unit)
        subprocess.run(['systemctl','--user','daemon-reload'],check=True)
        try:
            subprocess.run(['systemctl','--user','restart',unit.name],check=True,timeout=30)
        finally:
            tmp.write_text(final);os.replace(tmp,unit);subprocess.run(['systemctl','--user','daemon-reload'],check=True)
    time.sleep(1)
    preserved=[]
    for s in live:
        receipt=ROOT/'jobs'/s['id']/'receipt.json'
        ok=receipt.exists() or (alive(s.get('child',{})) and alive(s.get('controller',{})))
        assert ok,s['id'];preserved.append(dict(id=s['id'],terminal_receipt=receipt.exists(),same_child_alive=alive(s.get('child',{})),same_controller_alive=alive(s.get('controller',{}))))
    status=subprocess.run(['systemctl','--user','show',unit.name,'--property=MainPID,ActiveState,KillMode,ExecStart'],check=True,capture_output=True,text=True).stdout
    assert 'ActiveState=active' in status and 'KillMode=control-group' in status and MODULE+'.queue_v4' in status
    immutable(audit/'activation.json',dict(status='complete',registration=bind(guarded.REG),unit=bind(unit),preserved=preserved,systemd=status,completed_utc=now()))
    print(json.dumps(dict(status='complete',workers_preserved=len(preserved),systemd=status),indent=2))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
