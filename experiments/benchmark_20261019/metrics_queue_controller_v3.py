"""Fail-closed one-at-a-time scheduler controller for the temporary metrics pool."""
from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable

SCHEMA = 'metrics-queue-registry-v3'
HARD_METRICS_CAPS = {'threads': 10, 'memory_gib': 20.0}
HARD_GLOBAL_CAPS = {'threads': 24, 'memory_gib': 88.0}

def _positive_resource(value: Any, name: str, *, integer: bool = False) -> float | int:
    if isinstance(value, bool): raise ValueError(f'{name} must be positive finite')
    if integer:
        if not isinstance(value, int) or value <= 0: raise ValueError(f'{name} must be positive finite integer')
        return value
    if not isinstance(value, (int, float)) or not math.isfinite(float(value)) or float(value) <= 0:
        raise ValueError(f'{name} must be positive finite')
    return float(value)

def sha256(path: Path) -> str:
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''): h.update(block)
    return h.hexdigest()

def _scheduler_spec_arg(argv: list[str]) -> str | None:
    try: i=argv.index('-m')
    except ValueError: return None
    if i+1>=len(argv) or argv[i+1]!='experiments.benchmark_20261019.scheduler': return None
    try: return argv[argv.index('--spec')+1]
    except (ValueError,IndexError): return None

def discover_live_jobs(proc_root: Path=Path('/proc')) -> list[dict[str,Any]]:
    jobs=[]
    for entry in proc_root.iterdir():
        if not entry.name.isdigit(): continue
        try: argv=[x.decode(errors='strict') for x in (entry/'cmdline').read_bytes().split(b'\0') if x]
        except (FileNotFoundError,PermissionError,ProcessLookupError,UnicodeDecodeError): continue
        sp=_scheduler_spec_arg(argv)
        if sp is None: continue
        p=Path(sp)
        try: raw=p.read_bytes(); spec=json.loads(raw)
        except Exception as e: raise RuntimeError(f'cannot bind live scheduler PID {entry.name} spec {sp}: {e}') from e
        jobs.append({'pid':int(entry.name),'id':str(spec.get('id','')),'spec_path':str(p),'spec_sha256':hashlib.sha256(raw).hexdigest(),'threads':int(spec['threads']),'memory_gib':float(spec['memory_gib'])})
    return sorted(jobs,key=lambda x:x['pid'])

def check_candidate(spec_path:Path,registry:dict[str,Any],live_jobs:list[dict[str,Any]])->dict[str,Any]:
    raw=spec_path.read_bytes(); spec=json.loads(raw); cid=str(spec.get('id',''))
    if not cid: raise ValueError('candidate spec has no id')
    if registry.get('schema')!=SCHEMA: raise ValueError('wrong queue registry schema')
    if spec.get('gpu') is not False: raise ValueError('metrics candidate must explicitly set gpu=false')
    if registry.get('candidate_id')!=cid: raise ValueError('registry candidate ID mismatch')
    owned=registry.get('metrics_owned_job_ids')
    if not isinstance(owned,list) or len(owned)!=len(set(owned)) or cid not in owned: raise ValueError('candidate is not uniquely listed in explicit metrics-owned ID registry')
    expected=registry.get('expected_live_scheduler_ids'); actual=[x['id'] for x in live_jobs]
    if not isinstance(expected,list) or len(expected)!=len(set(expected)): raise ValueError('registry lacks a unique live scheduler snapshot')
    if sorted(expected)!=sorted(actual): raise ValueError('live scheduler IDs changed since queue registry snapshot')
    for job in live_jobs:
        _positive_resource(job.get('threads'), f"live job {job.get('id')} threads", integer=True)
        _positive_resource(job.get('memory_gib'), f"live job {job.get('id')} memory_gib")
    if cid in actual: raise ValueError('candidate job ID is already live')
    active=[x for x in live_jobs if x['id'] in set(owned)]
    if sorted(registry.get('metrics_active_job_ids',[]))!=sorted(x['id'] for x in active): raise ValueError('explicit active metrics-owned IDs do not match live jobs')
    required=[Path(p) for p in registry.get('required_guard_reports',[])]
    for p in required:
        if not p.is_file(): raise ValueError(f'required dependency guard report is missing: {p}')
        report=json.loads(p.read_text())
        if report.get('status')!='passed' or report.get('failures'): raise ValueError(f'required dependency guard did not pass: {p}')
    outputs=spec.get('expected_outputs')
    if not isinstance(outputs,list) or not outputs: raise ValueError('candidate spec has no expected outputs')
    existing=[p for p in outputs if Path(p).exists()]
    if existing: raise ValueError(f'candidate outputs already exist: {existing}')
    used={'threads':sum(x['threads'] for x in active),'memory_gib':sum(x['memory_gib'] for x in active)}
    global_used={'threads':sum(x['threads'] for x in live_jobs),'memory_gib':sum(x['memory_gib'] for x in live_jobs)}
    cand={'threads':_positive_resource(spec.get('threads'),'candidate threads',integer=True),'memory_gib':_positive_resource(spec.get('memory_gib'),'candidate memory_gib')}
    mc=registry.get('metrics_caps',HARD_METRICS_CAPS); gc=registry.get('global_caps',HARD_GLOBAL_CAPS)
    for name,caps,hard in [('metrics_caps',mc,HARD_METRICS_CAPS),('global_caps',gc,HARD_GLOBAL_CAPS)]:
        if not isinstance(caps,dict): raise ValueError(f'{name} must be an object')
        for key in ('threads','memory_gib'):
            val=_positive_resource(caps.get(key),f'{name}.{key}',integer=(key=='threads'))
            if val>hard[key]: raise ValueError(f'{name} may not exceed hard cap {key}={hard[key]}')
    ma={'threads':used['threads']+cand['threads'],'memory_gib':used['memory_gib']+cand['memory_gib']}; ga={'threads':global_used['threads']+cand['threads'],'memory_gib':global_used['memory_gib']+cand['memory_gib']}
    if ma['threads']>mc['threads'] or ma['memory_gib']>mc['memory_gib']: raise ValueError(f'metrics pool reservation exceeded: {ma} > {mc}')
    if ga['threads']>gc['threads'] or ga['memory_gib']>gc['memory_gib']: raise ValueError(f'global reservation exceeded: {ga} > {gc}')
    return {'schema':'metrics-prelaunch-decision-v3','decision':'admitted','captured_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'candidate':{'id':cid,'spec_path':str(spec_path.resolve()),'spec_sha256':hashlib.sha256(raw).hexdigest(),'resources':cand,'expected_outputs_absent':outputs},'registry':{'candidate_id':cid,'metrics_owned_job_ids':owned,'expected_live_scheduler_ids':expected},'required_guard_reports':[{'path':str(p.resolve()),'sha256':sha256(p)} for p in required],'live_scheduler_jobs':live_jobs,'metrics_current_reserved':used,'metrics_after_launch_reserved':ma,'metrics_caps':mc,'global_current_reserved':global_used,'global_after_launch_reserved':ga,'global_caps':gc}

def execute(spec_path:Path,registry_path:Path,decision_path:Path,*,discover:Callable[[],list[dict[str,Any]]]=discover_live_jobs,launch:Callable[[list[str]],int]|None=None)->dict[str,Any]:
    if decision_path.exists(): raise FileExistsError(decision_path)
    registry=json.loads(registry_path.read_text()); live=discover(); decision=check_candidate(spec_path,registry,live)
    decision['registry_file']={'path':str(registry_path.resolve()),'sha256':sha256(registry_path)}
    decision_path.parent.mkdir(parents=True,exist_ok=True)
    with decision_path.open('x') as f: json.dump(decision,f,indent=2,sort_keys=True);f.write('\n')
    argv=[sys.executable,'-m','experiments.benchmark_20261019.scheduler','--root',registry['campaign_root'],'--spec',str(spec_path.resolve())]
    rc=(launch or (lambda a:subprocess.run(a,check=False).returncode))(argv)
    return {'decision_path':str(decision_path),'decision_sha256':sha256(decision_path),'scheduler_returncode':int(rc),'scheduler_id':json.loads(spec_path.read_text())['id']}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--registry',type=Path,required=True);p.add_argument('--spec',type=Path,required=True);p.add_argument('--decision',type=Path,required=True);a=p.parse_args()
    r=execute(a.spec,a.registry,a.decision);print(json.dumps(r,sort_keys=True))
    if r['scheduler_returncode']: raise SystemExit(r['scheduler_returncode'])
if __name__=='__main__': main()
