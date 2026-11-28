"""Owner-directed durable execution: measured costs, independent task queues.

Scientific registrations are reviewed; ordinary engineering repairs do not need
a second approval chain. Reuses the campaign GPU locks, lease and power guard.
"""
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
import fcntl
import json
import os
import resource
import shutil
import signal
import subprocess
import sys
import time
import traceback

from .durable_common import ROOT, REPO, PYTHON, MODULE, bind, read, write, now
from .operations_b_v2 import acquire_gpu, coordinate, THREAD_KEYS

RUN=ROOT/'owner-execution'
GIB=1024**3


def receipts():
    yield from (read(p) for p in (ROOT/'jobs').glob('*/receipt.json'))
    yield from (read(p) for p in (RUN/'jobs').glob('*/receipt.json'))


def spent(card=None):
    rows=[v for v in receipts() if v.get('phase')=='B' and (card is None or v.get('card_id')==card)]
    rows.extend(read(p) for p in (ROOT/'accounting').glob('*.json')
        if (v:=read(p)).get('phase')=='B' and (card is None or v.get('card_id',v.get('pending_card_id'))==card))
    return dict(gpu=sum(v.get('gpu_stage_seconds',0) for v in rows),
        cpu=sum(v.get('charged_cpu_seconds',v.get('cpu_seconds',0)) for v in rows))


def allocated(path):
    return sum(p.stat().st_blocks*512 for p in Path(path).rglob('*') if p.is_file())


def active():
    return [read(p) for p in (RUN/'jobs').glob('*/state.json') if read(p)['status']=='running']


def admit(spec):
    state=read(ROOT/'state.json')
    if state['goal_status']!='active':raise RuntimeError('Goal is not active')
    if not state['phase_a_complete']:raise RuntimeError('Controls barrier is not complete')
    deadline=datetime.fromisoformat(spec['deadline_utc']).timestamp()
    if time.time()+spec['seconds']+30>deadline:raise RuntimeError('Registered numerical stop would be exceeded')
    a=active();totals=spent();card=spent(spec['card_id'])
    if sum(v['spec']['workers'] for v in a)+spec['workers']>4:raise BlockingIOError('Numerical CPU workers busy')
    if sum(v['spec']['host_gib'] for v in a)+spec['host_gib']>32:raise BlockingIOError('Aggregate host reservation busy')
    same=[v for v in a if v['spec']['card_id']==spec['card_id']]
    if sum(v['spec']['host_gib'] for v in same)+spec['host_gib']>spec['card_host_gib']:
        raise BlockingIOError('Card host reservation busy')
    if spec['gpu'] and any(v['spec']['gpu'] for v in a):raise BlockingIOError('GPU worker busy')
    reserved_gpu=sum(v['spec']['seconds']+30 for v in a if v['spec']['gpu'])
    reserved_cpu=sum((v['spec']['seconds']+30)*v['spec']['workers'] for v in a)
    own_gpu=spec['seconds']+30 if spec['gpu'] else 0
    own_cpu=(spec['seconds']+30)*spec['workers']
    if totals['gpu']+reserved_gpu+own_gpu>48*3600:raise RuntimeError('Architecture GPU ceiling')
    if totals['cpu']+reserved_cpu+own_cpu>(240-8)*3600:raise RuntimeError('Architecture CPU ceiling including closeout')
    if card['gpu']+sum(v['spec']['seconds']+30 for v in same if v['spec']['gpu'])+own_gpu>spec['card_gpu_seconds']:
        raise RuntimeError('Card GPU ceiling')
    if card['cpu']+sum((v['spec']['seconds']+30)*v['spec']['workers'] for v in same)+own_cpu>spec['card_cpu_seconds']:
        raise RuntimeError('Card CPU ceiling')
    if spec['retained_gib']>2 or spec['scratch_gib']>20:raise ValueError('Owner storage ceiling')
    for volume in ('/data','/data2'):
        extra=sum(v['spec']['retained_gib']+v['spec']['scratch_gib'] for v in a)+spec['retained_gib']+spec['scratch_gib']
        if shutil.disk_usage(volume).free<(60+(extra if volume=='/data2' else 0))*GIB:
            raise RuntimeError('60GiB volume floor including reserved new writes')
    for dep in spec['dependencies']:
        p=RUN/'jobs'/dep/'receipt.json'
        if not p.exists() or read(p)['status']!='complete':raise BlockingIOError('Producer incomplete: '+dep)


def supervise(path):
    spec=read(path);folder=RUN/'jobs'/spec['id'];folder.mkdir(parents=True,exist_ok=True)
    if (folder/'receipt.json').exists():return
    started=time.monotonic();gpu_started=None;child=None;reason=None;code=None
    first=resource.getrusage(resource.RUSAGE_SELF)
    first_children=resource.getrusage(resource.RUSAGE_CHILDREN)
    with ExitStack() as stack:
        lock=stack.enter_context((RUN/'admission.lock').open('a'));fcntl.flock(lock,fcntl.LOCK_EX)
        admit(spec)
        used={v['cpu'] for v in active()};cpu=next(c for c in sorted(os.sched_getaffinity(0)) if c not in used)
        os.sched_setaffinity(0,{cpu})
        lease=None;fds=()
        if spec['gpu']:
            gpu_started=time.monotonic()
            lease,legacy=acquire_gpu(stack,dict(id=spec['id'],seconds=spec['seconds'],device_gib=spec['device_gib'],is_fit=spec['operation'] in ('code','router')))
            fds=lease.pass_fds()+legacy
        write(folder/'state.json',dict(status='running',pid=os.getpid(),spec=spec,cpu=cpu,started_utc=now()))
        fcntl.flock(lock,fcntl.LOCK_UN)
        env=dict(os.environ,**{k:'1' for k in THREAD_KEYS},PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',
            CUDA_VISIBLE_DEVICES='0' if spec['gpu'] else '',NVIDIA_TF32_OVERRIDE='0',CUBLAS_WORKSPACE_CONFIG=':4096:8')
        if lease:env.update(BASEMAP_GPU_LEASE_FD=str(lease.fileno()),BASEMAP_GPU_LEASE_TOKEN=lease.token)
        try:
            for b in spec['sources'].values():
                p=Path(b['path'])
                if bind(p)!=b:raise ValueError('Execution source changed: '+str(p))
            with (folder/'stdout.log').open('ab',buffering=0) as log:
                child=subprocess.Popen([PYTHON,'-B','-m',spec.get('worker_module',MODULE+'.owner_r4_worker_v1'),str(path)],
                    cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=fds)
                last_scan=0;last_heartbeat=0
                while child.poll() is None:
                    elapsed=time.monotonic()-started
                    if elapsed>spec['seconds']:reason='task wall bound'
                    if read(ROOT/'state.json')['goal_status']!='active':reason='owner pause'
                    if time.monotonic()-last_scan>15:
                        last_scan=time.monotonic()
                        if min(shutil.disk_usage(v).free for v in ('/data','/data2'))<60*GIB:reason='volume floor'
                        out=Path(spec['output'])
                        if allocated(out/'retained')>spec['retained_gib']*GIB:reason='retained storage bound'
                        if allocated(out/'scratch')>spec['scratch_gib']*GIB:reason='scratch storage bound'
                    if lease and time.monotonic()-last_heartbeat>60:
                        coordinate(dict(id=spec['id'],seconds=spec['seconds'],device_gib=spec['device_gib'],is_fit=True));last_heartbeat=time.monotonic()
                    if reason:
                        os.killpg(child.pid,signal.SIGTERM)
                        try:child.wait(timeout=20)
                        except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL)
                        break
                    time.sleep(1)
                code=child.wait()
            if code and reason is None:reason='worker exited '+str(code)
        except BaseException:
            reason=traceback.format_exc()
            if child is not None and child.poll() is None:
                os.killpg(child.pid,signal.SIGTERM)
                try:child.wait(timeout=20)
                except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
        finally:
            own=resource.getrusage(resource.RUSAGE_SELF);children=resource.getrusage(resource.RUSAGE_CHILDREN)
            cpu_seconds=(own.ru_utime+own.ru_stime-first.ru_utime-first.ru_stime+
                children.ru_utime+children.ru_stime-first_children.ru_utime-first_children.ru_stime)
            gpu_seconds=time.monotonic()-gpu_started if gpu_started is not None else 0
            result_path=Path(spec['output'])/'result.json'
            complete=code==0 and result_path.exists() and read(result_path)['status']=='complete'
            receipt=dict(schema='owner-measured-task-v1',id=spec['id'],phase='B',card_id=spec['card_id'],
                bucket_id=spec['bucket_id'],status='complete' if complete else 'failed',returncode=code,reason=reason,
                gpu_stage_seconds=gpu_seconds,charged_cpu_seconds=cpu_seconds,
                measured_child_cpu_seconds=children.ru_utime+children.ru_stime-first_children.ru_utime-first_children.ru_stime,
                elapsed_seconds=time.monotonic()-started,completed_utc=now(),spec=bind(path),
                result=bind(result_path) if result_path.exists() else None,
                scientific_rejection=False,accounting='Measured process CPU including supervised children; occupied GPU lease time; no fixed allowance.')
            write(folder/'receipt.json',receipt)
            write(folder/'state.json',dict(status=receipt['status'],pid=os.getpid(),spec=spec,cpu=cpu,completed_utc=now()))


def controller():
    RUN.mkdir(exist_ok=True)
    accounting=ROOT/'accounting'/'owner-controller.json'
    prior_cpu=read(accounting)['cpu_seconds'] if accounting.exists() else 0
    with (RUN/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while read(ROOT/'state.json')['goal_status']=='active':
            statuses=[]
            for p in sorted((RUN/'queue').glob('*.json')):
                spec=read(p);folder=RUN/'jobs'/spec['id']
                if (folder/'receipt.json').exists():continue
                if (folder/'state.json').exists() and read(folder/'state.json')['status']=='running':continue
                unit='basemap-owner-'+spec['id'].lower().replace('_','-')
                active_unit=subprocess.run(['systemctl','--user','is-active',unit],capture_output=True,text=True).stdout.strip()
                if active_unit in ('active','activating'):continue
                try:admit(spec)
                except (BlockingIOError,RuntimeError,ValueError) as e:
                    statuses.append(dict(task=spec['id'],waiting=str(e)));continue
                command=['systemd-run','--user','--unit='+unit,'--property=Restart=no',
                    '--property=RuntimeMaxSec='+str(spec['seconds']+60),'--property=TimeoutStopSec=25',
                    '--property=KillMode=control-group','--property=Nice=19','--property=CPUQuota=100%',
                    '--property=MemoryMax='+str(int(spec['host_gib']*GIB)),'--property=MemorySwapMax=0',
                    '--working-directory='+str(REPO)]
                command += ['--setenv='+k+'=1' for k in THREAD_KEYS]
                command += ['--setenv=PYTHONDONTWRITEBYTECODE=1',PYTHON,'-B','-m',MODULE+'.owner_queue_v2','run',str(p)]
                launch=subprocess.run(command,capture_output=True,text=True)
                write(folder/'launch.json',dict(command=command,returncode=launch.returncode,
                    stdout=launch.stdout,stderr=launch.stderr,utc=now()))
                # At most one admission per scan avoids stale reservation races;
                # subsequent scans can start independent CPU/GPU tasks.
                break
            write(RUN/'status.json',dict(updated_utc=now(),active=[v['spec']['id'] for v in active()],
                waiting=statuses,spent=spent(),process=bind(RUN/'policy.json')))
            own=resource.getrusage(resource.RUSAGE_SELF);children=resource.getrusage(resource.RUSAGE_CHILDREN)
            write(accounting,dict(phase='B',cpu_seconds=prior_cpu+own.ru_utime+own.ru_stime+children.ru_utime+children.ru_stime,
                gpu_stage_seconds=0,basis='Measured owner controller CPU; workers settled separately.',updated_utc=now()))
            time.sleep(5)


if __name__=='__main__':
    if sys.argv[1]=='controller':controller()
    else:
        path=Path(sys.argv[2])
        try:supervise(path)
        except BaseException:
            spec=read(path);folder=RUN/'jobs'/spec['id']
            if not (folder/'receipt.json').exists():
                usage=resource.getrusage(resource.RUSAGE_SELF);children=resource.getrusage(resource.RUSAGE_CHILDREN)
                write(folder/'receipt.json',dict(id=spec['id'],phase='B',card_id=spec['card_id'],bucket_id=spec['bucket_id'],
                    status='failed',reason=traceback.format_exc(),gpu_stage_seconds=0,
                    charged_cpu_seconds=usage.ru_utime+usage.ru_stime+children.ru_utime+children.ru_stime,
                    completed_utc=now(),scientific_rejection=False,scope='Supervisor setup failure before worker launch.'))
                write(folder/'state.json',dict(status='failed',spec=spec,pid=os.getpid()))
            raise
