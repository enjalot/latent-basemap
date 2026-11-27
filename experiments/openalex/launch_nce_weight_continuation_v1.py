"""Launch frozen qualification or production without extending the campaign window."""
import argparse
import ast
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

C=Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
S=C/'nce-weight-continuation-v1'
Q=S/'qualification'
CODE=C/'nce-weight-continuation-code-v1'
PY='/home/enjalot/code/latent-basemap/.venv/bin/python'


def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def now():return datetime.now(timezone.utc).isoformat()
def new(p,j):
    with Path(p).open('x') as f:json.dump(j,f,indent=2);f.write('\n')
def alive(j):
    p=Path(f'/proc/{j["pid"]}/stat')
    if not p.exists():return False
    x=p.read_text().rsplit(')',1)[1].split()
    return x[0]!='Z' and x[19]==str(j['start_ticks'])


def run(phase):
    target=Q if phase=='qualification' else S
    assert not any((target/n).exists() for n in ['launch.json','window.json','decision.json','terminal.json'])
    plan,ex=read(S/'contract.json'),read(S/'execution.json')
    assert sha(S/'contract.json')==ex['contract_sha256']
    assert sha(CODE/'manifest.json')==ex['manifest_sha256']
    for folder,h in {str(CODE):ex['manifest_sha256'],**plan['dependency_manifests_sha256']}.items():
        folder=Path(folder);assert sha(folder/'manifest.json')==h
        for fn,digest in read(folder/'manifest.json').items():assert sha(folder/fn)==digest
    assert read(S/'preparation.json')['status']=='passed'
    assert not alive(read(C/'identity-depth-training-v2/fit-launch.json'))
    coordination=[]
    for p in Path('/home/enjalot/code/latent-labs/coordination').glob('gpu-*.json'):
        if p.name=='gpu-openalex.json':continue
        j=read(p);assert not j.get('current') and not j.get('pending')
        coordination.append({'path':str(p),'sha256':sha(p),'current':j.get('current',[]),'pending':j.get('pending',[])})
    assert shutil.disk_usage(C).free>=153*2**30
    available=int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))*1024
    assert available>=16*2**30
    if phase=='qualification':
        deadline=min(time.time()+600,plan['fit_deadline_timestamp'])
        assert deadline-time.time()>=300
        window={'utc':now(),'deadline_timestamp':deadline,'campaign_deadline_timestamp':1792283127}
        status='admit_training_only_CUDA_qualification'
        script='qualification_watch.py'
        review=None
    else:
        terminal=read(Q/'terminal.json');qualification=read(Q/'complete.json')
        assert terminal['status']=='complete' and terminal['all_workers_exited']
        assert terminal['complete_sha256']==sha(Q/'complete.json')
        assert qualification['initial_complete_sha256']==sha(Q/'initial-complete.json')
        for f in ['launch.json','initial-launch.json','resume-launch.json']:assert not alive(read(Q/f))
        initial=read(Q/'initial-complete.json')
        for case in plan['cases']:
            name=case['name'];a=initial['cases'][name];b=qualification['cases'][name]
            assert b['status']=='passed' and a['first_loss_and_all_gradients_exact']
            assert a['first_scientific_state_exact_vs_parent'] and a['initial_full_state_preserved']
            assert b['full4_vs_fresh_process_split2plus2_exact']
            assert a['parent_input_unchanged'] and b['parent_input_unchanged']
            assert b['restored_optimizer_counters']=={'model_step':400004,'normalizer_step':100004}
        for d,k in [(2,'native'),(3,'student')]:
            a,b=[initial['cases'][f'{d}d-{k}-high-'+x] for x in ['constant500','loganneal500to9']]
            assert a['first_four_sampled_roles_sha256']==b['first_four_sampled_roles_sha256']
        raw=sum(v['forecast100K_seconds_without_margin'] for v in qualification['cases'].values())
        forecast=1.5*raw+600
        assert forecast==qualification['forecast_four100K_seconds_50percent_plus600']
        assert time.time()+forecast<plan['fit_deadline_timestamp'],'Measured fit forecast misses original cutoff'
        assert time.time()+forecast+1200<plan['whole_deadline_timestamp']
        review={'status':'passed','utc':now(),'complete_sha256':sha(Q/'complete.json'),
            'terminal_sha256':sha(Q/'terminal.json'),'all_qualification_processes_actually_exited':True,
            'state_rebind_first_gradient_full_restart_and_paired_draws_passed':True,
            'forecast_four100K_fit_seconds':forecast,'raw_fit_seconds':raw,
            'fifty_percent_margin_and600seconds_overhead':True,'scoring_reserve_seconds':1200}
        new(Q/'post-preflight-review.json',review)
        window={'utc':now(),'deadline_timestamp':plan['whole_deadline_timestamp'],
            'fit_deadline_timestamp':plan['fit_deadline_timestamp'],'campaign_deadline_timestamp':1792283127,
            'measured_fit_forecast_seconds':forecast,'minimum_final_scoring_reserve_seconds':1200}
        status='admit_fixed_four_case_weight_continuation'
        script='watch.py'
    new(target/'window.json',window)
    decision={'status':status,'utc':now(),**ex,'window_sha256':sha(target/'window.json'),
        'source_sha256':sha(Path(__file__)),'other_owner_coordination':coordination,
        'unrelated_CPU_scoring_not_a_gate':True,'qualification_review':review,'final_test_queries_used':False}
    new(target/'decision.json',decision)
    if phase=='production':
        prefix="""import ast,json
import worker
from pathlib import Path
tree=ast.parse(Path(worker.__file__).read_text())
body=next(n.body for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
stop=next(i for i,n in enumerate(body) if isinstance(n,ast.With))
assert stop==8
exec(compile(ast.fix_missing_locations(ast.Module(body=body[:stop],type_ignores=[])),worker.__file__,'exec'),worker.__dict__)
assert len(worker.train_ids)==2000000 and len(worker.eval_ids)==2005000
print(json.dumps({'status':'passed','actual_worker_admission_and_role_checks':True,'GPU_context_entered':False}))
"""
        p=subprocess.run([PY,'-c',prefix],cwd=CODE,capture_output=True,text=True,timeout=180,
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1'))
        assert p.returncode==0,p.stderr
        new(S/'pre-GPU-entry-check.json',{**json.loads(p.stdout),'utc':now(),'decision_sha256':sha(S/'decision.json')})
        assert time.time()+window['measured_fit_forecast_seconds']<window['fit_deadline_timestamp']
    with (target/'controller.log').open('x') as log:
        child=subprocess.Popen([PY,'-u',str(CODE/script)],stdout=log,stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,start_new_session=True,
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',
                     NUMEXPR_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1'))
    launch={'utc':now(),'pid':child.pid,'start_ticks':Path(f'/proc/{child.pid}/stat').read_text().rsplit(')',1)[1].split()[19],
        **ex,'decision_sha256':sha(target/'decision.json'),'window_sha256':sha(target/'window.json')}
    new(target/'launch.json',launch)
    print(json.dumps({'phase':phase,'launch':launch,'window':window}))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['qualification','production'])
    run(parser.parse_args().phase)
