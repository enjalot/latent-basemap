"""Review and launch the bounded continuation of selected partial placements."""
import argparse
from datetime import datetime,timezone,timedelta
import hashlib,json,os
from pathlib import Path
import shutil,subprocess,time

C=Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
S=C/'partial-midpoint-v1';CODE=C/'partial-midpoint-code-v1'
P=C/'affine-partial-tsne-v1'


def read(p):return json.loads(p.read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def new(p,j):
    with p.open('x') as f:json.dump(j,f,indent=2);f.write('\n')
def exited(j):
    p=Path(f'/proc/{j["pid"]}/stat')
    if not p.exists():return True
    a=p.read_text().rsplit(')',1)[1].split()
    return a[0]=='Z' or a[19]!=str(j['start_ticks'])


def run(mode):
    assert mode in ['qualification','production']
    assert not (S/f'{mode}-controller-launch.json').exists()
    plan,ex=read(S/'contract.json'),read(S/'execution.json')
    assert ex['contract_sha256']==sha(S/'contract.json')
    assert ex['manifest_sha256']==sha(CODE/'manifest.json')
    for folder,digest in {str(CODE):ex['manifest_sha256'],**plan['dependencies']}.items():
        folder=Path(folder);assert sha(folder/'manifest.json')==digest
        for fn,h in read(folder/'manifest.json').items():assert sha(folder/fn)==h
    assert read(P/'production-terminal.json')['status']=='complete'
    assert exited(read(P/'production-controller-launch.json'))
    for worker in read(P/'production-terminal.json')['workers']:assert exited(worker)
    source=C/'partial-dose-extension-v1'
    assert read(source/'production-terminal.json')['status']=='complete'
    assert exited(read(source/'production-controller-launch.json'))
    for worker in read(source/'production-terminal.json')['workers']:assert exited(worker)
    def busy():
        v=[int(x) for x in Path('/proc/stat').read_text().splitlines()[0].split()[1:9]]
        return sum(v)-v[3]-v[4]
    tick=time.monotonic();a=busy();time.sleep(1);cpu=(busy()-a)/os.sysconf('SC_CLK_TCK')/(time.monotonic()-tick)
    assert cpu+4<=26,'Measured CPU use plus4 exceeds26-core planning ceiling'
    new(S/f'{mode}-resource-admission.json',{'utc':datetime.now(timezone.utc).isoformat(),
        'measured_busy_core_equivalents':cpu,'requested_threads':4,'planning_ceiling':26})
    assert shutil.disk_usage(C).free>=151*2**30
    available=int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))*1024
    assert available>=16*2**30
    receipt_extra={}
    if mode=='production':
        q=read(S/'qualification-complete.json');first=read(S/'qualification-first.json')
        terminal=read(S/'qualification-terminal.json')
        assert q['status']==first['status']=='passed' and terminal['status']=='complete'
        assert terminal['all_started_workers_reaped'] and len(terminal['workers'])==2
        assert exited(read(S/'qualification-controller-launch.json'))
        for worker in terminal['workers']:assert exited(worker) and worker['returncode']==0
        assert q['pid']!=first['pid'] and q['first_receipt_sha256']==sha(S/'qualification-first.json')
        assert q['contract_sha256']==first['contract_sha256']==ex['contract_sha256']
        assert q['manifest_sha256']==first['manifest_sha256']==ex['manifest_sha256']
        for d in ['2','3']:
            a=first['dimensions'][d];b=q['resume_checks'][d]
            assert a['rows']==b['full_rows']==2005000
            assert a['parent_full_map_replay_exact'] and a['all_qualification_updates_discarded']
            assert b['continuous4_vs2_fresh_process2_exact'] and b['coordinates_gains_and_momentum_all_exact']
            assert b['parent_and_fixed_reference_unchanged']
        for p,h in plan['input_sha256'].items():assert sha(p)==h
        raw=sum(first['dimensions'][str(d)]['seconds_four_updates']/4*(target-start)
                for d,start,target in [(2,100,125),(3,10,15)])
        fit=1.5*raw+600;whole=fit+1500
        assert raw==q['raw_additional_update_forecast_seconds']
        assert fit==q['fit_forecast_with50percent_margin_plus600'] and whole==q['whole_forecast_with1200evaluation_and300wrap']
        current=datetime.now(timezone.utc)
        assert current.timestamp()+fit<1792281867 and current.timestamp()+whole<1792283067
        review={'status':'passed','utc':current.isoformat(),'qualification_sha256':sha(S/'qualification-complete.json'),
            'qualification_terminal_sha256':sha(S/'qualification-terminal.json'),
            'full_actual_parent_map_checks_passed':True,
            '2D_restart_freshly_replayed_3D_identical_parent_restart_inherited':True,
            'all_input_and_dependency_hashes_rechecked':True,'all_qualification_processes_actually_exited':True,
            'raw_fit_forecast_seconds':raw,'fit_forecast_with_margin_seconds':fit,
            'whole_forecast_seconds':whole,'forecast_completion_utc':(current+timedelta(seconds=whole)).isoformat(),
            'source_sha256':sha(Path(__file__)),'final_test_queries_used':False}
        new(S/'qualification-review.json',review)
        new(S/'decision.json',{'status':'admit_fixed_two_partial_midpoint_candidates','utc':current.isoformat(),**ex,
            'qualification_sha256':sha(S/'qualification-complete.json'),'review_sha256':sha(S/'qualification-review.json'),
            'CPU_threads':4,'GPU_used':False,'final_test_queries_used':False})
        receipt_extra={'decision_sha256':sha(S/'decision.json'),'forecast_completion_utc':review['forecast_completion_utc']}
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',
             MKL_NUM_THREADS='4',NUMEXPR_NUM_THREADS='4',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1')
    with (S/f'{mode}-controller.log').open('x') as log:
        child=subprocess.Popen(['nice','-n','10',str(C/'tsne-env/bin/python'),str(CODE/'watch.py'),mode],
            stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True,cwd=CODE)
    launch={'utc':datetime.now(timezone.utc).isoformat(),'pid':child.pid,
        'start_ticks':Path(f'/proc/{child.pid}/stat').read_text().rsplit(')',1)[1].split()[19],
        **ex,**receipt_extra,'source_sha256':sha(Path(__file__))}
    new(S/f'{mode}-controller-launch.json',launch)
    print(json.dumps({'mode':mode,'launch':launch}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['qualification','production']);run(p.parse_args().mode)
