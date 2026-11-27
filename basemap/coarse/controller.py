"""One GPU queue and three CPU workers, with cgroup accounting and durable receipts."""
import os,sys,json,time,subprocess,hashlib,shutil,signal
from pathlib import Path
from datetime import datetime,timezone
CONFIG=json.loads(Path(sys.argv[1]).read_text())
ROOT=Path(CONFIG['root']);DOC=Path(CONFIG['doc']);COORD=Path(CONFIG['coordination']);PY=CONFIG['python']
MODULE_DIR=Path(__file__).resolve().parent
def write(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def now():return datetime.now(timezone.utc).isoformat()
def cgroup_cpu():
    cg=Path('/proc/self/cgroup').read_text().strip().split('::')[-1]
    s=dict(line.split() for line in (Path('/sys/fs/cgroup')/cg.lstrip('/')/'cpu.stat').read_text().splitlines())
    return int(s['usage_usec'])/1e6
def main():
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:8]);start=time.monotonic();cpu0=cgroup_cpu();running={};stop=False;reason=None
    prior=list((ROOT/'receipts').glob('*.json'));paid_gpu=sum(json.loads(p.read_text())['gpu_stage_seconds'] for p in prior)
    paid_fit=sum(json.loads(p.read_text())['gpu_stage_seconds'] for p in prior if json.loads(p.read_text())['spec']['operation'] in ['fit','pair_fit'])
    previous=json.loads((ROOT/'accounting.json').read_text()) if (ROOT/'accounting.json').exists() else {}
    cpu_prior=previous.get('cpu_core_seconds',0.);last_coord=-100.;last_gpu=-100.
    def stopping(*_):
        nonlocal stop,reason;stop=True;reason='signal'
    signal.signal(signal.SIGTERM,stopping);signal.signal(signal.SIGINT,stopping)
    while True:
        for key,item in list(running.items()):
            rc=item['process'].poll()
            if rc is None:continue
            elapsed=time.monotonic()-item['tick'];charge=elapsed if item['spec']['gpu'] else 0.;paid_gpu+=charge
            if item['spec']['operation'] in ['fit','pair_fit']:paid_fit+=charge
            write(ROOT/'receipts'/f'{key}.json',dict(task=key,spec=item['spec'],started_utc=item['started'],finished_utc=now(),wall_seconds=elapsed,gpu_stage_seconds=charge,exit_code=rc,source_sha256=item['sha'],status='complete' if rc==0 else 'failed'))
            item['log'].close();del running[key]
        cpu=cpu_prior+cgroup_cpu()-cpu0
        gpu=paid_gpu+sum(time.monotonic()-v['tick'] for v in running.values() if v['spec']['gpu'])
        fit=paid_fit+sum(time.monotonic()-v['tick'] for v in running.values() if v['spec']['gpu'] and v['spec']['operation'] in ['fit','pair_fit'])
        free={p:shutil.disk_usage(p).free for p in ['/data','/data2']}
        if cpu>=143900:stop=True;reason='CPU ceiling'
        if gpu>=28700:stop=True;reason='GPU-stage ceiling'
        if min(free.values())<=61*1024**3:stop=True;reason='storage guard'
        write(ROOT/'status.json',dict(updated_utc=now(),cpu_core_seconds=cpu,gpu_stage_seconds=gpu,fit_gpu_stage_seconds=fit,wall_seconds=time.monotonic()-start,active={k:dict(pid=v['process'].pid,started_utc=v['started'],spec=v['spec']) for k,v in running.items()},free_bytes=free,stopping=stop,reason=reason))
        # Frequent metering survives a controller failure; final file is separate.
        write(ROOT/'accounting-live.json',dict(updated_utc=now(),cpu_core_seconds=cpu,gpu_stage_seconds=gpu,fit_gpu_stage_seconds=fit))
        if time.monotonic()-last_coord>=30:
            state=json.loads(COORD.read_text());state.update(updated=now(),current=[dict(job_id=k,pid=v['process'].pid,desc=v['spec']['operation'],gpu_profile='saturating',vram_gb=29,started=v['started'],preemptible=False) for k,v in running.items() if v['spec']['gpu']],notes='Registered coarse campaign work; measured status and spending in artifact status.json. Caps8 GPU-stage/40 CPU-core hours. CPU measurement must be reviewed and committed before GPU admission. Local own-file commits authorized; no pushes.');write(COORD,state);last_coord=time.monotonic()
        if time.monotonic()-last_gpu>=30:
            p=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5)
            with (ROOT/'gpu-observations.jsonl').open('a') as f:f.write(json.dumps(dict(utc=now(),active=list(running),csv=p.stdout.strip(),returncode=p.returncode))+'\n')
            last_gpu=time.monotonic()
        if stop:
            for v in running.values():
                if not v.get('termination_sent'):v['process'].terminate();v['termination_sent']=time.monotonic()
                elif time.monotonic()-v['termination_sent']>30:v['process'].kill()
            if not running:break
        else:
            specs=sorted((ROOT/'queue').glob('*.json'))
            for path in specs:
                spec=json.loads(path.read_text());key=spec['id']
                if key in running or (ROOT/'receipts'/f'{key}.json').exists():continue
                if any(not Path(p).exists() for p in spec.get('requires_files',[])):continue
                if any(not (ROOT/'receipts'/f'{d}.json').exists() or json.loads((ROOT/'receipts'/f'{d}.json').read_text())['exit_code']!=0 for d in spec.get('depends',[])):continue
                if spec['gpu'] and any(v['spec']['gpu'] for v in running.values()):continue
                if not spec['gpu'] and sum(not v['spec']['gpu'] for v in running.values())>=3:continue
                if spec['gpu'] and gpu+spec.get('upper_seconds',spec.get('timeout',7200))>28700:continue
                script=MODULE_DIR/(spec.get('module','tasks')+'.py');log=(ROOT/'logs'/f'{key}.log').open('a')
                if spec['gpu']:
                    gate=ROOT/'gpu-admission.json'
                    if not gate.exists():raise RuntimeError('GPU blocked before committed measurement gate')
                    state=json.loads(COORD.read_text());state.update(updated=now(),current=[dict(job_id=key,desc=spec['operation'],gpu_profile='saturating',vram_gb=29,started=now(),preemptible=False)]);write(COORD,state)
                p=subprocess.Popen([PY,'-m','basemap.coarse.'+spec.get('module','tasks'),str(path)],stdout=log,stderr=subprocess.STDOUT,env=os.environ.copy())
                running[key]=dict(process=p,log=log,spec=spec,tick=time.monotonic(),started=now(),sha={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in MODULE_DIR.glob('*.py')})
            if (ROOT/'queue-closed').exists() and not running:
                unfinished=[p.name for p in specs if not (ROOT/'receipts'/f'{json.loads(p.read_text())["id"]}.json').exists()]
                write(ROOT/'queue-final.json',dict(unfinished=unfinished,finished_utc=now()));break
        for v in running.values():
            if time.monotonic()-v['tick']>v['spec'].get('timeout',7200) and not v.get('termination_sent'):v['process'].terminate();v['termination_sent']=time.monotonic()
        time.sleep(2)
    write(ROOT/'accounting.json',dict(completed_utc=now(),cpu_core_seconds=cpu_prior+cgroup_cpu()-cpu0,gpu_stage_seconds=paid_gpu,fit_gpu_stage_seconds=paid_fit,wall_seconds=time.monotonic()-start,reason=reason,scope='Cgroup CPU includes controller/numerical children/failures; GPU and fitting stages are child lifetimes, not utilization. Interactive authoring/reviews and historical inputs are outside these numerical charges.'))
if __name__=='__main__':main()
