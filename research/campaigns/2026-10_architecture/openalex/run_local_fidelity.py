"""Durable bounded queue after the active12M GPU sequence; original runs stay frozen."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from common import ROOT, sha256, write_json, disk_guard
from gpu_watch import start_ticks


def run(root=ROOT):
    out=root/'research/local-fidelity-v1'
    out.mkdir(parents=True,exist_ok=True)
    here=Path(__file__).resolve().parent
    scripts=['local_placement_probe.py','continue_local_dose.py','score_local_dose.py','run_local_fidelity.py',
             'common.py','native.py','train.py','score_validation.py','qualify_selection.py','gpu.py','gpu_watch.py']
    code={s:sha256(here/s) for s in scripts}
    contract={'schema':'openalex-local-fidelity-v1','code_sha256':code,'gpu_sequence_wall_cap_seconds':3600,
        'dependency_wait_excluded':True,'parent':'completed frozen2M and4M maps',
        'questions':['Can reference placement recover detail using the same map geometry?',
                     'Does2M trained30K separate support size from additional optimization?'],
        'placement':{'anchors':291556,'selection':'qualified uniform training prefix',
            'charts':['provider','4M2D','4M3D'],'rules':['direct','mean10_tau001','mode30_tau005_nojitter'],
            'primary':'B15; paired mean-minus-direct and mode-minus-direct for each of our2D/3D charts',
            'provider_chart':'exploratory teacher-assisted control; fit membership unknown',
            'not_reproduction':'different anchors; no new t-SNE fit; no provider jitter or clipping'},
        'dose':{'support':2000000,'parent_updates':15000,'extra_updates':15000,'dimensions':[2,3],
            'all_settings_unchanged':True,'exact_checkpoint_resume_required':True,
            'primary':'B15; fixed-support dose contrast and fixed30K support-size contrast for each dimension'},
        'evaluation':{'queries':5000,'references':250000,'source_k':15,'budgets':[15,30,50,100,250,500,1000,2000],
            'source_truth_sha256':sha256(root/'validation/source-truth/complete.json'),
            'final_test_queries_used':False,'no_training_on_evaluation':True,
            'practical_candidate':'at least+1 percentage point B15 with positive family95 lower bound; B250/B2000 point losses<=0.5pp and cohort macro losses<=1pp',
            'promotion':'screen only; replicate selected treatment before final-test or full-corpus replacement'},
        'resources':{'whole_device_cap_bytes':30000000000,'free_disk_floor_gib':150,'additional_storage_plan_gib':4},
        'historical_cautions':['Card011 collision negatives lost2.64pp B250','Card082/083 removal effects small',
            'Card086 membership/089 reciprocity not promoted','July fuzzy benefit was recipe/scale dependent',
            'October dose improved B250 while local overlap fell']}
    p=out/'contract.json'
    if p.exists() and json.loads(p.read_text())!=contract:
        raise ValueError('Study contract changed; preserve this attempt')
    write_json(p,contract)
    def status(state,**kw):
        value={'status':state,'pid':os.getpid(),'start_ticks':start_ticks(os.getpid()),
               'updated_utc':datetime.now(timezone.utc).isoformat(),**kw}
        write_json(out/'progress.json',value);print(json.dumps(value),flush=True)
    status('waiting_for_12m_gpu_sequence',dependency=str(root/'scaleup-v2-progress.json'))
    last_gpu=root/'training/uniform-12000000/native-3d-fp32-projection/complete.json'
    while True:
        prior=json.loads((root/'scaleup-v2-progress.json').read_text())
        if last_gpu.exists() or prior['status']=='complete' or prior['status'].startswith('stopped'):
            break
        try:
            alive=start_ticks(prior['pid'])==prior['start_ticks']
        except FileNotFoundError:
            alive=False
        if not alive:
            status('stopped_dependency_unaccounted',detail=prior)
            return 2
        time.sleep(5)
    started=time.monotonic()
    cpu=[]
    errors=[]
    def stage(name,python,script,args,expected,background=False):
        for filename,digest in code.items():
            if sha256(here/filename)!=digest:
                raise ValueError(f'Code changed: {filename}')
        disk_guard(root)
        if expected.exists():
            return
        remaining=3600-(time.monotonic()-started)
        if remaining<60:
            raise RuntimeError('Study execution cap reached')
        log=out/f'{name}.log'
        with log.open('a') as f:
            child=subprocess.Popen([python,'-u',str(here/script),*args],stdout=f,stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,start_new_session=True)
        status('running',stage=name,child_pid=child.pid,log=str(log),execution_seconds=time.monotonic()-started)
        if background:
            cpu.append((child,name,expected))
            return
        while child.poll() is None:
            if time.monotonic()-started>3600:
                child.terminate()
                status('stopped_time_cap',stage=name,child_pid=child.pid)
                raise RuntimeError('Execution cap; child asked to stop/checkpoint')
            time.sleep(2)
        if child.returncode or not expected.exists():
            raise RuntimeError(f'{name} failed, exit={child.returncode}; inspect {log}')
    try:
        try:
            stage('placement-search','/data/latent-basemap/cuml-env/bin/python','local_placement_probe.py',
                  ['--stage','search'],out/'placement/search-complete.json')
            stage('placement-project',sys.executable,'local_placement_probe.py',['--stage','project'],out/'placement/anchors-complete.json')
            stage('placement-score',sys.executable,'local_placement_probe.py',['--stage','score'],out/'placement/complete.json',True)
        except RuntimeError as exc:
            # This comparison is independent of dose, so a search/placement
            # failure does not cancel qualified fixed-support continuations.
            errors.append({'experiment':'placement','error':str(exc)})
            status('placement_stopped_dose_pending',errors=errors)
        for dim in [2,3]:
            base=['--dimension',str(dim),'--extra','128']
            resume=f'canary-{dim}d-resume';full=f'canary-{dim}d-full'
            stage(f'{resume}-first',sys.executable,'continue_local_dose.py',[*base,'--name',resume,'--stop-after','64'],out/f'dose/{resume}/checkpoint.pt')
            stage(f'{resume}-second',sys.executable,'continue_local_dose.py',[*base,'--name',resume],out/f'dose/{resume}/complete.json')
            stage(full,sys.executable,'continue_local_dose.py',[*base,'--name',full],out/f'dose/{full}/complete.json')
            import torch
            from native import equal_state
            a=torch.load(out/f'dose/{resume}/checkpoint.pt',map_location='cpu',weights_only=False)
            b=torch.load(out/f'dose/{full}/checkpoint.pt',map_location='cpu',weights_only=False)
            if not equal_state(a,b):
                raise ValueError('Fresh-process checkpoint continuation differs from uninterrupted control')
            write_json(out/f'dose/restart-{dim}d.json',{'status':'passed','exact_full_state_match':True,
                'resumed_sha256':sha256(out/f'dose/{resume}/checkpoint.pt'),'full_sha256':sha256(out/f'dose/{full}/checkpoint.pt')})
            name=f'dose30k-{dim}d'
            stage(name,sys.executable,'continue_local_dose.py',['--dimension',str(dim),'--name',name],out/f'dose/{name}/complete.json')
        stage('dose-score',sys.executable,'score_local_dose.py',[],out/'dose/comparison.json',True)
        for child,name,expected in cpu:
            child.wait()
            if child.returncode or not expected.exists():
                raise RuntimeError(f'CPU stage {name} failed')
        status('complete' if not errors else 'complete_with_placement_failure',errors=errors,execution_seconds=time.monotonic()-started,
               placement=str(out/'placement/complete.json'),dose=str(out/'dose/comparison.json'),final_test_queries_used=False)
        return 0
    except BaseException as exc:
        status('stopped_failure',error=str(exc),execution_seconds=time.monotonic()-started)
        return 2


if __name__=='__main__':
    raise SystemExit(run())
