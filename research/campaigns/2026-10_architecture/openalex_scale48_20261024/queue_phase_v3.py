"""Persistent independent job queues; numerical jobs retain scheduler admission.

Each immutable queue item names prerequisites and a reviewed job spec. Failed
dependencies stay blocked for manager diagnosis; no automatic scientific retry.
"""
from __future__ import annotations
import fcntl
import sys
import time
from datetime import datetime
from .common import *
from .memory_phases import memory_limit, transition
import subprocess

def start(path):
    jp=read(path)
    log=ROOT/'jobs'/f"{jp['id']}.controller.log"
    with log.open('ab',buffering=0) as f:
        child=subprocess.Popen([PYTHON,'-m',MODULE+'.scheduler_phase_v3','--spec',str(path)],
            cwd=REPO,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    return dict(pid=child.pid,job_id=jp['id'],controller_log=str(log))

def enqueue(job, *, dependencies=(), priority=100):
    s=read(job); item=dict(id=s['id'],job=bind(job),dependencies=list(map(str,dependencies)),priority=priority)
    immutable(ROOT/'queue'/f"{s['id']}.json",item)

def run():
    (ROOT/'queue').mkdir(exist_ok=True)
    handle=(ROOT/'.queue.lock').open('a');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    deadline=datetime.fromisoformat(read(ROOT/'campaign.json')['deadline_utc']).timestamp()
    children={}
    while time.time()<deadline:
        limits=read(ROOT/'campaign.json')['resources']
        active=[];blocked=[];gpu_attempted=False
        from .scheduler import alive
        running=[]
        for state_path in (ROOT/'jobs').glob('*/state.json'):
            state=read(state_path)
            if state['status']=='running' and (alive(state.get('controller',{})) or alive(state.get('child',{}))):
                running.append(state)
        transition(running)
        used_memory=sum(memory_limit(s) for s in running)
        used_threads=sum(s['spec']['threads'] for s in running)
        has_gpu=any(s['spec']['gpu'] for s in running)
        items=[(p,read(p)) for p in (ROOT/'queue').glob('*.json')]
        ready_gpu=[]
        for p,item in items:
            if (ROOT/'jobs'/item['id']/'receipt.json').exists() or (ROOT/'queue-cancelled'/f"{item['id']}.json").exists():continue
            job=read(item['job']['path'])
            if job['gpu'] and all(Path(d).exists() for d in item['dependencies']):ready_gpu.append((item['priority'],item['id'],job))
        pending=min(ready_gpu,key=lambda v:(v[0],v[1])) if ready_gpu and not has_gpu else None
        hold_memory=pending[2]['memory_gib'] if pending else 0
        hold_threads=pending[2]['threads'] if pending else 0
        launched_memory=launched_threads=0
        # Give a ready GPU job first opportunity, and reserve its actual
        # resource request while existing CPU jobs finish. This prevents a
        # stream of new scores from filling all slots ahead of that job.
        items.sort(key=lambda pair:(not read(pair[1]['job']['path'])['gpu'],pair[1]['priority'],pair[0].name))
        for p,item in items:
            folder=ROOT/'jobs'/item['id']
            if (ROOT/'queue-cancelled'/f"{item['id']}.json").exists():continue
            if (folder/'receipt.json').exists():continue
            state=read(folder/'state.json') if (folder/'state.json').exists() else {}
            if state.get('status')=='running' and (alive(state.get('controller',{})) or alive(state.get('child',{}))):
                active.append(item['id']);continue
            if any(not Path(dep).exists() for dep in item['dependencies']):
                blocked.append(dict(id=item['id'],reason='missing prerequisite'));continue
            if state and state.get('status') not in ('deferred',):
                blocked.append(dict(id=item['id'],reason='interrupted job needs review'));continue
            job=read(item['job']['path']);is_gpu=job['gpu']
            if is_gpu:
                if has_gpu:
                    blocked.append(dict(id=item['id'],reason='GPU job already active'));continue
                if gpu_attempted:continue
                gpu_attempted=True
            elif (used_memory+launched_memory+job['memory_gib']+hold_memory>limits['host_memory_job_aggregate_gib'] or
                  used_threads+launched_threads+job['threads']+hold_threads>limits['cpu_threads_total_cap']):
                reason='capacity reserved for ready GPU job '+pending[1] if pending else 'waiting for CPU/RAM capacity'
                blocked.append(dict(id=item['id'],reason=reason));continue
            if time.time()-children.get(item['id'],0)<30:continue
            assert bind(item['job']['path'])==item['job']
            start(item['job']['path']);children[item['id']]=time.time()
            if not is_gpu:
                launched_memory+=job['memory_gib'];launched_threads+=job['threads']
            time.sleep(.2)
        write(ROOT/'queue-status.json',dict(updated_utc=now(),active=active,blocked=blocked,
            reserved_for_ready_gpu=pending[1] if pending else None))
        time.sleep(10)
    write(ROOT/'queue-status.json',dict(status='deadline_reached',updated_utc=now()))

if __name__=='__main__':run()
