"""Durable bounded CPU/GPU queues. Never selects or retries a scientific job.

All jobs need immutable prospective specs. Interrupted jobs remain charged at
their full reservation until independently reconciled. One worker means one
affinity core and one numerical-library thread, including subprocesses.
"""
from .common import *
from contextlib import ExitStack, contextmanager
from datetime import timedelta
from zoneinfo import ZoneInfo
import fcntl
import math
import re
import resource
import shutil
import signal
import subprocess
import sys
import time
import traceback
from experiments.universality_capacity_20261029.scheduler_v3 import (
    process, alive, group_memory, memory_available, disk_used, gpu_snapshot, stop_group)

COORD = LABS/'coordination/gpu-basemap-structured.json'
GUARD = Path('/data/latent-basemap/sandbox/overseer-codex/gpu-electricity-september-2026/control.py')
THREAD_KEYS = ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
               'NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMBA_NUM_THREADS','BLIS_NUM_THREADS']


@contextmanager
def locked(name):
    with (ROOT/name).open('a') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def outstanding():
    result = []
    for path in sorted((ROOT/'queue').glob('*/*.json')):
        item = read(path)
        spec = read(checked(item['spec']))
        if not (ROOT/'jobs'/spec['id']/'receipt.json').exists():
            result.append(spec)
    return result


def spending(phase, extra=None):
    cpu = gpu = 0.
    done = set()
    for path in (ROOT/'jobs').glob('*/receipt.json'):
        r = read(path)
        if r['phase'] == phase:
            done.add(r['id']); cpu += r['charged_cpu_seconds']; gpu += r['gpu_stage_seconds']
    specs = {s['id']:s for s in outstanding() if s['phase']==phase}
    if extra: specs[extra['id']] = extra
    for s in specs.values():
        if s['id'] not in done:
            cpu += s['cpu_seconds_bound']; gpu += s['gpu_seconds_bound']
    for p in (ROOT/'accounting').glob('*.json'):
        r = read(p)
        if r['phase']==phase:
            cpu += r['cpu_seconds']; gpu += r.get('gpu_stage_seconds',0)
    return dict(cpu_seconds=cpu,gpu_stage_seconds=gpu)


def usage():
    return disk_used(ROOT)+disk_used(DOCS)+disk_used(RUNTIME)


def owned_usage(phase):
    if phase=='B':return disk_used(ROOT/'phase-b')
    return usage()-disk_used(ROOT/'phase-b')


def retained_commitment(phase, candidate=None):
    # Numerical retention is conservatively committed before execution. A
    # reviewed retirement may later release it; ordinary process exit may not.
    specs={}
    for p in (ROOT/'specs').glob('*.json'):
        v=read(p)
        if v['phase']==phase:specs[v['id']]=v
    if candidate:specs[candidate['id']]=candidate
    return sum(v['retained_gib_bound'] for v in specs.values())


def validate(s):
    assert re.fullmatch('[a-zA-Z0-9][a-zA-Z0-9_.-]{0,119}',s['id'])
    assert s['phase'] in ['A','B'] and s['kind'] in ['qualification','production','closeout']
    assert s['workers'] in [1,2,3,4] and s['library_threads']==1
    assert isinstance(s['gpu'],bool) and isinstance(s['argv'],list) and all(isinstance(a,str) for a in s['argv'])
    assert s['argv'][0] in [PYTHON,'/data/latent-basemap/cuml-env/bin/python']
    for k in ['seconds','memory_gib','device_gib','new_disk_gib','cpu_seconds_bound','gpu_seconds_bound']:
        assert math.isfinite(s[k]) and s[k]>=0
    assert s['seconds']>0 and 0<s['memory_gib']<=32 and s['device_gib']<=27
    assert s['cpu_seconds_bound'] >= (s['seconds']+20)*s['workers']+30
    assert s['gpu_seconds_bound'] >= ((s['seconds']+20) if s['gpu'] else 0)
    assert s['outputs'] and s['sources']
    for b in [s['registration'],*s['sources']]: checked(b)
    for dep in s.get('dependencies',[]):
        p = checked(dep) if 'sha256' in dep else Path(dep['path'])
        assert p.exists(), f'Missing dependency {p}'
        if 'status' in dep: assert read(p)['status']==dep['status'],f'Invalid dependency {p}'
    state=read(ROOT/'state.json')
    if s['phase']=='A':
        assert not state['phase_a_complete'] and not state['phase_b_numerical_authorized'],'Controls phase closed'
    if s['phase']=='B':
        assert state['phase_a_complete'] and state['phase_b_numerical_authorized']
        completion=read(checked(state['controls_completion']));review=read(checked(state['controls_review']))
        assert completion['status']=='complete' and review['status']=='passed'
        assert not review['unresolved_material_objections'] and review['completion']==state['controls_completion']
        for output in s['outputs']:
            assert Path(output).is_relative_to(ROOT/'phase-b'),'B numerical output must be phase-owned'
    if s['kind']=='production':
        review=read(checked(s['admission_review']))
        assert review['status']=='passed' and not review['unresolved_material_objections']
        assert review['registration']==s['registration']
        checked(s['measured_forecast'])
    if s['kind']=='qualification':
        tranche=read(checked(s['registration']))['qualification_tranche']
        assert tranche['id']==s['tranche_id'] and tranche['phase']==s['phase']
        if tranche['ordinal']==1:
            assert tranche['gpu_seconds_cap']<=360 and tranche['cpu_seconds_cap']<=3600
            assert tranche['wall_seconds_cap']<=1800 and tranche['workers_cap']<=2
            assert tranche['host_gib_cap']<=8 and tranche['scratch_gib_cap']<=1
            assert tranche['retained_receipts_mib_cap']<=64
        else:
            assert tranche['ordinal']==2 and tranche['prospective_cost_only_continuation']
        assert s['seconds']+20<=tranche['wall_seconds_cap']
        cohort={v['id']:v for v in outstanding() if v.get('tranche_id')==s['tranche_id']}
        cohort[s['id']]=s
        spent_cpu=spent_gpu=0.
        for p in (ROOT/'jobs').glob('*/receipt.json'):
            r=read(p);v=read(p.parent/'spec.json')
            if v.get('tranche_id')==s['tranche_id']:
                spent_cpu+=r['charged_cpu_seconds'];spent_gpu+=r['gpu_stage_seconds'];cohort.pop(r['id'],None)
        for p in (ROOT/'accounting').glob('*.json'):
            r=read(p)
            if r.get('tranche_id')==s['tranche_id']:
                spent_cpu+=r['cpu_seconds'];spent_gpu+=r.get('gpu_stage_seconds',0)
        assert spent_cpu+sum(v['cpu_seconds_bound'] for v in cohort.values())<=tranche['cpu_seconds_cap']
        assert spent_gpu+sum(v['gpu_seconds_bound'] for v in cohort.values())<=tranche['gpu_seconds_cap']
    cap=read(ROOT/'ledger.json')['budgets'][s['phase']]
    assert retained_commitment(s['phase'],s)<=cap['retained_gib'],'Per-phase retained commitments'
    assert retained_commitment('A',s if s['phase']=='A' else None)+retained_commitment('B',s if s['phase']=='B' else None)<=10,'Combined retained commitments'
    spent=spending(s['phase'],s)
    reserve=cap.get('protected_closeout_cpu_core_hours',0) if s['kind']!='closeout' else 0
    assert spent['cpu_seconds'] <= (cap['cpu_core_hours']-reserve)*3600,'CPU budget incl outstanding commitments'
    assert spent['gpu_stage_seconds'] <= cap['gpu_stage_hours']*3600,'GPU budget incl outstanding commitments'


def coordinate(s=None):
    old=read(COORD) if COORD.exists() else {}
    previous=old.get('current',[])
    same=bool(s and previous and previous[0].get('job_id')==s['id'])
    started=previous[0]['started'] if same else now()
    eta=previous[0]['eta'] if same else (datetime.fromisoformat(started)+timedelta(seconds=s['seconds']+20)).isoformat() if s else None
    write(COORD,dict(agent='basemap-structured',updated=now(),current=[] if s is None else [
        dict(job_id=s['id'],pid=os.getpid(),gpu_profile='saturating',vram_gb=s['device_gib'],
             preemptible=bool(s.get('is_fit')),started=started,eta=eta,
             description='Controls-first Structured Basemap: '+s['id'])],
        pending=old.get('pending',[]),requests=old.get('requests',[]),responses=old.get('responses',[]),
        notes='Separate A16/B48 GPU-stage-hour budgets. Dual legacy locks and OFD lease; four single-thread workers.'))


def acquire_gpu(stack,s):
    subprocess.run(['/usr/bin/python3',str(GUARD),'condition','--unit','basemap-structured-20261031.service'],check=True,capture_output=True)
    fds=[]
    for p in ['/data/latent-basemap/sandbox/.gpu.lock','/data/latent-basemap/.gpu_lease']:
        handle=stack.enter_context(open(p,'a')); fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB); fds.append(handle.fileno())
    for path in COORD.parent.glob('gpu-*.json'):
        if path==COORD:continue
        r=read(path)
        assert not r.get('current'),f'Other GPU current reservation: {path}'
        for p in r.get('pending',[]):
            earliest=p.get('earliest_start')
            assert earliest and datetime.fromisoformat(earliest.replace('Z','+00:00')).timestamp()>time.time()+s['seconds']+20, f'Other GPU pending reservation: {path}'
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True,timeout=10)
    assert not apps.strip(),'Existing GPU process'
    from basemap.run_controller import GpuLease
    lease=stack.enter_context(GpuLease(controller_id='structured-'+s['id']))
    coordinate(s);stack.callback(coordinate)
    return lease,tuple(fds)


def reconcile_orphans():
    # An independent supervisor path. A killed job monitor never allows an
    # inherited lease/worker to continue unobserved until its ordinary timeout.
    with locked('.admission.lock'):
        for p in (ROOT/'jobs').glob('*/state.json'):
            r=read(p)
            if r['status']!='running' or alive(r['controller']):continue
            if alive(r.get('child',{})):
                try:os.killpg(r['child']['pid'],signal.SIGTERM)
                except ProcessLookupError:pass
                time.sleep(1)
                try:os.killpg(r['child']['pid'],signal.SIGKILL)
                except ProcessLookupError:pass
            s=r['spec'];receipt=p.parent/'receipt.json'
            if not receipt.exists():
                write(receipt,dict(id=s['id'],phase=s['phase'],status='interrupted_requires_review',
                    reason='Independent controller stopped orphan process group; full reservation charged pending reconciliation.',
                    spec=bind(p.parent/'spec.json'),started_utc=r['started_utc'],ended_utc=now(),
                    charged_cpu_seconds=s['cpu_seconds_bound'],gpu_stage_seconds=s['gpu_seconds_bound'],outputs=[]))
            r.update(status=read(receipt)['status'],updated_utc=now());write(p,r)
            if s['gpu']:
                current=read(COORD).get('current',[])
                if current and current[0]['job_id']==s['id']:coordinate()


def run(path):
    s=read(path);folder=ROOT/'jobs'/s['id'];folder.mkdir(parents=True,exist_ok=True)
    child=None;started=None;reason=None;rc=None;lease=None;peak_ram=peak_device=0;gpu_started=None
    with ExitStack() as stack:
        with locked('.admission.lock'):
            queued=read(ROOT/'queue'/('gpu' if s['gpu'] else 'cpu')/(s['id']+'.json'))
            assert bind(path)==queued['spec'],'Executed spec differs from queued binding'
            validate(s)
            assert not (folder/'state.json').exists(),'No automatic restart of an attempted job'
            active=[]
            for p in (ROOT/'jobs').glob('*/state.json'):
                r=read(p)
                if r['status']=='running':
                    assert alive(r['controller']) or alive(r.get('child',{})),f'Orphan attempt needs review: {p}'
                    active.append(r)
            assert sum(r['spec']['workers'] for r in active)+s['workers']<=4,'Worker reservations'
            assert sum(r['spec']['memory_gib'] for r in active)+s['memory_gib']<=32,'Host reservations'
            assert memory_available()>(s['memory_gib']+4)*GIB,'Available RAM'
            cap=read(ROOT/'ledger.json')['budgets'][s['phase']]['physical_gib']
            phase_cap=cap
            if s['phase']=='B':
                assert owned_usage('A')<=6*GIB,'Retained controls ownership cap at B'
                cap=12
            disk_bound=usage()+sum(r['spec']['new_disk_gib'] for r in active)*GIB+s['new_disk_gib']*GIB
            assert disk_bound<=cap*GIB,'Physical storage with outstanding reservations'
            assert owned_usage(s['phase'])+sum(r['spec']['new_disk_gib'] for r in active if r['phase']==s['phase'])*GIB+s['new_disk_gib']*GIB<=phase_cap*GIB,'Per-phase physical ownership'
            if s['kind']=='qualification':
                tranche=read(checked(s['registration']))['qualification_tranche']
                assert sum(r['spec']['workers'] for r in active)+s['workers']<=tranche['workers_cap'],'Probe worker reservations'
                assert sum(r['spec']['memory_gib'] for r in active)+s['memory_gib']<=tranche['host_gib_cap'],'Probe host reservations'
                assert disk_bound<=tranche['scratch_gib_cap']*GIB+64*1024**2,'Probe scratch reservation'
                all_probe_specs={v['id']:v for v in outstanding() if v.get('tranche_id')==s['tranche_id']}
                all_probe_specs[s['id']]=s
                assert sum(v['retained_gib_bound'] for v in all_probe_specs.values())*1024<=tranche['retained_receipts_mib_cap']
                earlier=[read(p) for p in (ROOT/'jobs').glob('*/state.json') if read(p)['spec'].get('tranche_id')==s['tranche_id']]
                beginning=time.time()
                if earlier:
                    beginning=min(datetime.fromisoformat(v['started_utc']).timestamp() for v in earlier)
                    assert time.time()+s['seconds']+20<=beginning+tranche['wall_seconds_cap'],'Probe elapsed wall cap'
            for volume in ['/data','/data2']:
                assert shutil.disk_usage(volume).free>(60+s['new_disk_gib']+sum(r['spec']['new_disk_gib'] for r in active))*GIB,'Free-space floor'
            with locked('.state.lock'):
                state=read(ROOT/'state.json')
                if state['numerical_started_utc'] is None:
                    state.update(numerical_started_utc=now(),phase_a_wall_stop_utc=(datetime.now(timezone.utc)+timedelta(hours=96)).isoformat(),
                        phase_a_wall_stop_basis='Provisional maximum; replace with measured complete critical-path stop before production',phase='A_qualification')
                    write(ROOT/'state.json',state)
            deadline=state['phase_a_wall_stop_utc'] if s['phase']=='A' else s['deadline_utc']
            if s['kind']=='qualification':
                deadline=min(datetime.fromisoformat(deadline),datetime.fromtimestamp(beginning+tranche['wall_seconds_cap'],timezone.utc)).isoformat()
            assert time.time()+s['seconds']+20 < datetime.fromisoformat(deadline).timestamp(),'Wall stop'
            used={c for a in active for c in a['cpu_affinity']}
            cpus=sorted(set(os.sched_getaffinity(0))-used)[:s['workers']]
            assert len(cpus)==s['workers']
            immutable(folder/'spec.json',s)
            # Retain only bound source bytes, before launch. No recursive data hashing.
            for b in s['sources']:
                p=checked(b);dest=ROOT/'code'/b['sha256'];dest.parent.mkdir(exist_ok=True)
                if not dest.exists():
                    temp=dest.with_name(dest.name+f'.{os.getpid()}.tmp');shutil.copyfile(p,temp)
                    assert sha(temp)==b['sha256'];os.replace(temp,dest)
                assert sha(dest)==b['sha256'],'Corrupt source snapshot'
            record=dict(id=s['id'],phase=s['phase'],status='running',spec=s,controller=process(os.getpid()),cpu_affinity=cpus,started_utc=now(),updated_utc=now())
            write(folder/'state.json',record)
            if s['gpu']:
                assert not any(a['spec']['gpu'] for a in active),'One GPU task'
                gpu_started=time.monotonic()
                lease,legacy=acquire_gpu(stack,s)
            else:legacy=()
        env=dict(os.environ,**{k:'1' for k in THREAD_KEYS},PYTHONUNBUFFERED='1',NVIDIA_TF32_OVERRIDE='0',CUBLAS_WORKSPACE_CONFIG=':4096:8')
        env['CUDA_VISIBLE_DEVICES']='0' if s['gpu'] else ''
        env['STRUCTURED_JOB_ID']=s['id']
        fds=()
        if lease:
            env.update(BASEMAP_GPU_LEASE_FD=str(lease.fileno()),BASEMAP_GPU_LEASE_TOKEN=lease.token)
            fds=lease.pass_fds()+legacy
        argv=['taskset','--cpu-list',','.join(map(str,cpus)),'nice','-n','10','timeout','--signal=TERM','--kill-after=15s',str(s['seconds'])+'s',*s['argv']]
        before=resource.getrusage(resource.RUSAGE_SELF);started=time.monotonic()
        try:
            with (folder/'stdout.log').open('ab',buffering=0) as log:
                child=subprocess.Popen(argv,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=fds)
            record['child']=process(child.pid);write(folder/'state.json',record)
            with (folder/'resources.jsonl').open('a',buffering=1) as samples:
                while child.poll() is None:
                    elapsed=time.monotonic()-started;ram=group_memory(child.pid);peak_ram=max(peak_ram,ram)
                    sample=dict(utc=now(),elapsed_seconds=elapsed,rss_bytes=ram)
                    if lease:
                        lease.verify_current();sample['gpu']=gpu_snapshot();peak_device=max(peak_device,sample['gpu']['memory_bytes']);coordinate(s)
                    samples.write(json.dumps(sample)+'\n')
                    if elapsed>s['seconds']+16 or time.time()>=datetime.fromisoformat(deadline).timestamp():reason='runtime/wall stop'
                    elif ram>s['memory_gib']*GIB:reason='host memory cap'
                    elif peak_device>s['device_gib']*GIB:reason='device memory cap'
                    elif usage()>cap*GIB:reason='physical storage cap'
                    elif owned_usage(s['phase'])>phase_cap*GIB:reason='per-phase physical storage cap'
                    elif s['kind']=='qualification' and usage()>tranche['scratch_gib_cap']*GIB+64*1024**2:reason='probe scratch cap'
                    elif min(shutil.disk_usage(v).free for v in ['/data','/data2'])<60*GIB:reason='free-space floor'
                    elif memory_available()<4*GIB:reason='host available floor'
                    if s['kind']=='qualification':
                        scratch=sum(disk_used(Path(p)) for p in tranche['owned_scratch_directories'])
                        if scratch>tranche['scratch_gib_cap']*GIB:reason='probe owned scratch cap'
                        if usage()-scratch>tranche['retained_receipts_mib_cap']*1024**2:reason='probe retained receipts cap'
                    own=resource.getrusage(resource.RUSAGE_SELF)
                    if elapsed*s['workers']+own.ru_utime+own.ru_stime > s['cpu_seconds_bound']-20*s['workers']-5:reason='task CPU charge bound'
                    if s['gpu'] and time.monotonic()-gpu_started>s['gpu_seconds_bound']-20:reason='task GPU charge bound'
                    if reason:break
                    record.update(updated_utc=now(),elapsed_seconds=elapsed);write(folder/'state.json',record);time.sleep(2)
            if reason:stop_group(child)
            rc=child.wait()
            if rc!=0:reason=reason or f'exit {rc}'
            for output in s['outputs']:
                if not Path(output).exists():reason=reason or f'missing {output}'
            for b in s['sources']:checked(b)
        except BaseException:
            reason=traceback.format_exc()
        finally:
            stop_group(child)
            try:outputs=[bind(p) for p in s['outputs'] if Path(p).exists()]
            except BaseException:
                outputs=[];reason=reason or 'Output identity failure: '+traceback.format_exc()
            # Release actual GPU ownership before stopping its charge clock.
            stack.close()
            elapsed=time.monotonic()-started;after=resource.getrusage(resource.RUSAGE_SELF)
            monitor_cpu=after.ru_utime+after.ru_stime
            receipt=dict(id=s['id'],phase=s['phase'],status='failed' if reason else 'complete',reason=reason,returncode=rc,
                spec=bind(folder/'spec.json'),started_utc=record['started_utc'],ended_utc=now(),wall_seconds=elapsed,
                charged_cpu_seconds=elapsed*s['workers']+monitor_cpu+1,gpu_stage_seconds=time.monotonic()-gpu_started if s['gpu'] else 0,
                cpu_charge_policy='Allocated single-thread worker cores for full stage wall time, plus measured supervisor CPU. Failed/idle allocated intervals charged identically.',
                peak_sampled_rss_bytes=peak_ram,peak_sampled_device_bytes=peak_device,
                outputs=outputs)
            write(folder/'receipt.json',receipt);record.update(status=receipt['status'],reason=reason,updated_utc=now());write(folder/'state.json',record)
    return 1 if reason else 0


def brief(force=False):
    with locked('.state.lock'):
        state=read(ROOT/'state.json');last=datetime.fromisoformat(state['last_brief_utc'])
        if not force and (datetime.now(timezone.utc)-last).total_seconds()<5.5*3600:return
        stamp=datetime.now(ZoneInfo('America/New_York')).strftime('%Y-%m-%d %H:%M %Z')
        receipts=[read(p) for p in sorted((ROOT/'jobs').glob('*/receipt.json'))]
        lines=['# Research brief — '+stamp,'',f"Phase: {state['phase']}. Controls complete: {state['phase_a_complete']}.",'',
               'This automated brief reports execution changes. Scientific conclusions require the linked question records and reviewed analyses.','']
        for phase in ['A','B']:
            rs=[r for r in receipts if r['phase']==phase]
            lines.append(f"- {phase}: {sum(r['gpu_stage_seconds'] for r in rs)/3600:.4f} GPU-stage h; {sum(r['charged_cpu_seconds'] for r in rs)/3600:.4f} allocated CPU-core h from terminal jobs. Outstanding reservations are in the execution snapshot.")
        lines += ['', 'Attempts since the preceding brief:']
        new=[r for r in receipts if datetime.fromisoformat(r['ended_utc'])>last]
        lines += [f"- {r['id']}: {r['status']}; {r.get('reason') or 'receipt available'}." for r in new] or ['- No new terminal attempt.']
        default_next=('Execute admitted architecture questions; preserve all eight families and mandatory dimension/density investigations.' if state['phase_b_numerical_authorized'] else 'Finish controls qualification, measured admission, four complete fits and matched analyses; obtain independent completion review.')
        lines += ['', 'Next: '+state.get('next_work',default_next), '', 'Changed conclusions and reviewer objections: see the dated [learning journal](../journal.md) and per-question records. A completed task receipt alone is not a scientific conclusion.', '', '[Questions](../questions.md) · [Resource rules](../resources.md) · [Research report](../report.md)']
        target=DOCS/'briefs'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'.md');target.write_text('\n'.join(lines)+'\n')
        state.update(last_brief_utc=now(),updated_utc=now());write(ROOT/'state.json',state)


def controller():
    admission=read(checked(read(ROOT/'state.json')['controller_review']))
    assert admission['status']=='passed' and not admission['unresolved_material_objections']
    assert admission['controller_source']==bind(__file__)
    with (ROOT/'.controller.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        children={};initial=resource.getrusage(resource.RUSAGE_SELF);last_cpu=initial.ru_utime+initial.ru_stime
        while read(ROOT/'state.json')['goal_status']=='active':
            reconcile_orphans()
            for ident,p in list(children.items()):
                if p.poll() is not None:del children[ident]
            for spec in outstanding():
                folder=ROOT/'jobs'/spec['id']
                if spec['id'] in children or (folder/'state.json').exists():continue
                try:validate(spec)
                except Exception as exc:
                    write(ROOT/'admission-holds'/(spec['id']+'.json'),dict(updated_utc=now(),reason=str(exc)));continue
                folder.mkdir(parents=True,exist_ok=True)
                queued=read(ROOT/'queue'/('gpu' if spec['gpu'] else 'cpu')/(spec['id']+'.json'))
                item=checked(queued['spec'])
                with (folder/'scheduler.log').open('ab',buffering=0) as log:
                    children[spec['id']]=subprocess.Popen([PYTHON,'-m',MODULE+'.operations','run',str(item)],cwd=REPO,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            brief()
            usage_=resource.getrusage(resource.RUSAGE_SELF);total=usage_.ru_utime+usage_.ru_stime
            phase='B' if read(ROOT/'state.json')['phase_b_numerical_authorized'] else 'A'
            charge=ROOT/'accounting'/('controller-'+phase+'.json');prior=read(charge)['cpu_seconds'] if charge.exists() else 0
            write(charge,dict(phase=phase,cpu_seconds=prior+total-last_cpu,gpu_stage_seconds=0,basis='Measured controller CPU only; job supervisors charged in their receipts.',updated_utc=now()));last_cpu=total
            write(ROOT/'execution.json',dict(updated_utc=now(),A=spending('A'),B=spending('B'),physical_bytes=usage(),outstanding=[s['id'] for s in outstanding()]))
            time.sleep(20)


if __name__=='__main__':
    try:result=globals()[sys.argv[1]](*sys.argv[2:])
    except BaseException:
        if sys.argv[1]=='run':
            s=read(sys.argv[2]);r=resource.getrusage(resource.RUSAGE_SELF)
            folder=ROOT/'jobs'/s['id']
            if not (folder/'receipt.json').exists() and (folder/'state.json').exists():
                write(folder/'receipt.json',dict(id=s['id'],phase=s['phase'],status='failed_setup_requires_review',
                    reason=traceback.format_exc(),spec=bind(folder/'spec.json'),started_utc=read(folder/'state.json')['started_utc'],ended_utc=now(),
                    charged_cpu_seconds=s['cpu_seconds_bound'],gpu_stage_seconds=s['gpu_seconds_bound'],outputs=[],
                    charge_basis='Conservative full reservation for incomplete setup settlement; no additional admission charge.'))
                state=read(folder/'state.json');state.update(status='failed_setup_requires_review',updated_utc=now());write(folder/'state.json',state)
            elif not (folder/'receipt.json').exists():
                write(ROOT/'accounting'/f'admission-{s["id"]}-{os.getpid()}.json',dict(phase=s['phase'],cpu_seconds=r.ru_utime+r.ru_stime+1,
                    gpu_stage_seconds=0,tranche_id=s.get('tranche_id'),reason=traceback.format_exc(),basis='Failed preflight supervisor CPU before any running state/reservation; no numerical attempt.',updated_utc=now()))
        raise
    if isinstance(result,int):sys.exit(result)
