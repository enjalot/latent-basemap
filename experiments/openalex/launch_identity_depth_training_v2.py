"""Launch the already prepared four-case comparison after qualification and timing review."""
from datetime import datetime,timezone
import ast
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

C=Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
S=C/'identity-depth-training-v2'
CODE=C/'identity-depth-training-code-v2'
P=C/'identity-depth-cuda-v1'
DEADLINE=1792283067


def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def now():return datetime.now(timezone.utc).isoformat()
def new(p,j):
    with Path(p).open('x') as f:json.dump(j,f,indent=2);f.write('\n')
def alive(j):
    p=Path(f'/proc/{j["pid"]}/stat')
    if not p.exists():return False
    f=p.read_text().rsplit(')',1)[1].split()
    return f[19]==str(j['start_ticks']) and f[0]!='Z'


def run():
    assert not any((S/n).exists() for n in ['launch.json','window.json','decision.json','terminal.json'])
    plan,execution=read(S/'contract.json'),read(S/'execution.json')
    assert read(S/'preparation.json')['status']=='passed'
    review,qualification,terminal=read(P/'post-preflight-review.json'),read(P/'complete.json'),read(P/'terminal.json')
    assert review['status']=='passed' and terminal['status']=='complete' and terminal['all_workers_exited']
    assert review['complete_sha256']==sha(P/'complete.json')
    assert plan['preflight_review_sha256']==sha(P/'post-preflight-review.json')
    assert execution['contract_sha256']==sha(S/'contract.json')
    assert execution['manifest_sha256']==sha(CODE/'manifest.json')
    for fn,digest in read(CODE/'manifest.json').items():
        assert sha(CODE/fn)==digest
        if fn.endswith('.py'):ast.parse((CODE/fn).read_text())
    for phase in ['initial','resume']:assert not alive(read(P/f'{phase}-launch.json'))
    assert not alive(read(C/'nce-kernel-noise-training-v1/fit-launch.json'))
    forecast=qualification['forecast_four100K_fits_seconds_50percent_plus600']
    assert forecast==review['forecast_four100K_seconds']==plan['measured_fit_forecast_seconds']
    assert plan['fit_elapsed_cap_seconds']==10800 and plan['minimum_final_scoring_reserve_seconds']==1200
    current=time.time();old_window=read(C/'identity-depth-training-v1/window.json')
    fit_deadline=old_window['fit_deadline_timestamp']
    assert fit_deadline==plan['inherited_fit_deadline_timestamp'] and DEADLINE==old_window['deadline_timestamp']
    assert current+forecast<fit_deadline,'Remaining fit window no longer covers qualified forecast'
    assert shutil.disk_usage(C).free>=153*2**30
    available=int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))*1024
    assert available>=16*2**30
    # Actual GPU acquisition remains in the qualified worker under both shared locks.
    coordination=[]
    for p in Path('/home/enjalot/code/latent-labs/coordination').glob('gpu-*.json'):
        if p.name=='gpu-openalex.json':continue
        j=read(p);coordination.append({'file':p.name,'sha256':sha(p),'updated':j['updated'],
            'current':j.get('current',[]),'pending':j.get('pending',[])})
        assert not j.get('current') and not j.get('pending'),'Review a new other-owner reservation before launch'
    window={'utc':now(),'deadline_timestamp':DEADLINE,'fit_deadline_timestamp':fit_deadline,
        'fit_elapsed_cap_seconds':10800,'minimum_final_scoring_reserve_seconds':1200,
        'measured_fit_forecast_seconds':forecast,'campaign_deadline_timestamp':1792283127}
    new(S/'window.json',window)
    decision={'status':'admit_fixed_four_case_depth_production','utc':now(),**execution,
        'window_sha256':sha(S/'window.json'),'preflight_review_sha256':sha(P/'post-preflight-review.json'),
        'preparation_sha256':sha(S/'preparation.json'),'source_sha256':sha(Path(__file__)),
        'other_owner_coordination':coordination,'forecast_plus_scoring_fits_original_campaign':True,
        'prior_GPU_and_canary_workers_exited':True,'unrelated_CPU_scoring_not_a_gate':True,
        'scientific_intent_unchanged':True,'final_test_queries_used':False}
    new(S/'decision.json',decision)
    # Execute the real worker preamble through roles(), stopping structurally before its GPU context.
    prefix_check="""import ast,json,sys
import worker
from pathlib import Path
tree=ast.parse(Path(worker.__file__).read_text())
body=next(n.body for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
stop=next(i for i,n in enumerate(body) if isinstance(n,ast.With))
assert stop==8
prefix=ast.fix_missing_locations(ast.Module(body=body[:stop],type_ignores=[]))
exec(compile(prefix,worker.__file__,'exec'),worker.__dict__)
assert 'torch' not in sys.modules
assert len(worker.train_ids)==2000000 and len(worker.eval_ids)==2005000
print(json.dumps({'status':'passed','actual_admission_and_input_and_role_checks':True,'GPU_context_entered':False}))
"""
    checked=subprocess.run(['/home/enjalot/code/latent-basemap/.venv/bin/python','-c',prefix_check],
        cwd=CODE,env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',
            MKL_NUM_THREADS='2',NUMEXPR_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1'),capture_output=True,text=True,timeout=120)
    assert checked.returncode==0,checked.stderr
    qualification=json.loads(checked.stdout)
    new(S/'pre-GPU-entry-check.json',{'utc':now(),**qualification,'decision_sha256':sha(S/'decision.json'),
        'manifest_sha256':sha(CODE/'manifest.json'),'actual_full_preamble_executed':True})
    with (S/'controller.log').open('x') as log:
        child=subprocess.Popen(['/home/enjalot/code/latent-basemap/.venv/bin/python','-u',str(CODE/'watch.py')],
            stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True,
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',
                MKL_NUM_THREADS='2',NUMEXPR_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1'))
    launch={'utc':now(),'pid':child.pid,'start_ticks':Path(f'/proc/{child.pid}/stat').read_text().rsplit(')',1)[1].split()[19],
        **execution,'decision_sha256':sha(S/'decision.json'),'window_sha256':sha(S/'window.json')}
    new(S/'launch.json',launch)
    print(json.dumps({'launch':launch,'forecast_seconds':forecast,'fit_deadline_UTC':datetime.fromtimestamp(fit_deadline,timezone.utc).isoformat()}))


if __name__=='__main__':run()
