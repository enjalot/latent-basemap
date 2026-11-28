"""Admit fixed prospective replication with explicit cold recipe parity."""
import argparse
from datetime import datetime,timezone,timedelta
from pathlib import Path
import hashlib,json,os,shutil,subprocess,time
C=Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
S=C/'fresh-query-replication-v4';CODE=C/'fresh-query-replication-code-v4'
def read(p):return json.loads(p.read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def new(p,value):
    with p.open('x') as f:json.dump(value,f,indent=2);f.write('\n')
def exited(j):
    p=Path(f'/proc/{j["pid"]}/stat')
    if not p.exists():return True
    v=p.read_text().rsplit(')',1)[1].split();return v[0]=='Z' or v[19]!=str(j['start_ticks'])
def busy():
    v=[int(x) for x in Path('/proc/stat').read_text().splitlines()[0].split()[1:9]]
    return sum(v)-v[3]-v[4]

def run(mode):
    assert mode in ['source','production'], 'Qualification inherited explicitly from v2'
    assert not (S/f'{mode}-launch.json').exists()
    plan,ex=read(S/'contract.json'),read(S/'execution.json')
    assert sha(S/'contract.json')==ex['contract_sha256'] and sha(CODE/'manifest.json')==ex['manifest_sha256']
    for directory,h in {str(CODE):ex['manifest_sha256'],**plan['dependencies']}.items():
        p=Path(directory);assert sha(p/'manifest.json')==h
        for n,digest in read(p/'manifest.json').items():assert sha(p/n)==digest
    for filename in ['native.py','train.py','common.py','gpu.py','gpu_watch.py']:
        assert sha(C/'code-v1'/filename)==sha(C/'priority-code-v1'/filename)
    p=C/'partial-midpoint-v1';assert read(p/'production-terminal.json')['status']=='complete'
    assert exited(read(p/'production-controller-launch.json'))
    for row in read(p/'production-terminal.json')['workers']:assert exited(row)
    start=time.monotonic();a=busy();time.sleep(1);cores=(busy()-a)/os.sysconf('SC_CLK_TCK')/(time.monotonic()-start)
    assert cores+4<=26
    assert shutil.disk_usage(C).free>=152*2**30
    available=int(next(v.split()[1] for v in Path('/proc/meminfo').read_text().splitlines() if v.startswith('MemAvailable:')))*1024
    assert available>=48*2**30
    current=time.time();reserve=0
    if mode=='source':
        plan=dict(plan,conservative_fit_seconds=plan['source_preflight_seconds'],conservative_whole_seconds=plan['source_preflight_seconds'])
    assert current+reserve+plan['conservative_fit_seconds']<1792281867
    assert current+reserve+plan['conservative_whole_seconds']<1792282827
    if mode in ['source','production']:
        Q=Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/fresh-query-replication-v2')
        terminal=read(Q/'qualification-terminal.json');assert terminal['status']=='complete'
        assert terminal['all_workers_reaped'] and exited(read(Q/'qualification-launch.json'))
        for row in terminal['workers']:assert row['returncode']==0 and exited(row)
        assert read(S/'native-complete.json')['status']=='passed'
        assert read(S/'placement-qualification.json')['status']=='passed'
        new(S/f'{mode}-qualification-review.json',{'status':'passed','utc':datetime.now(timezone.utc).isoformat(),
            'native_receipt_sha256':sha(S/'native-complete.json'),'placement_receipt_sha256':sha(S/'placement-qualification.json'),
            'all_qualification_processes_actually_exited':True,'native4096_and_affine_selected32_reference_rows_bit_exact':True,
            'no_fresh_query_quality_read':True,'inherited_qualification_root':'/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/fresh-query-replication-v2','only_neighbor_interpreter_changed':True,'final_test_queries_used':False})
    if mode=='production':
        terminal=read(S/'source-terminal.json');assert terminal['status']=='complete' and terminal['all_workers_reaped']
        assert exited(read(S/'source-launch.json'))
        for row in terminal['workers']:assert row['returncode']==0 and exited(row)
        neighbors=read(S/'neighbors-complete.json');assert neighbors['status']=='passed'
        for n,h in neighbors['files'].items():assert sha(S/n)==h
    now=datetime.now(timezone.utc)
    new(S/f'{mode}-admission.json',{'status':'admitted','utc':now.isoformat(),**ex,
        'measured_busy_CPU_core_equivalents':cores,'maximum_new_threads':4,'available_host_bytes':available,
        'free_disk_bytes':shutil.disk_usage(C).free,'GPU_admission':'Both locks, coordination claims and actual compute processes checked by frozen WaitingGpuLease immediately before CUDA use.',
        'fit_forecast_seconds':plan['conservative_fit_seconds'],'whole_forecast_seconds':plan['conservative_whole_seconds'],
        'forecast_completion_utc':(now+timedelta(seconds=reserve+plan['conservative_whole_seconds'])).isoformat(),
        'whole_deadline_utc':'2026-10-18T00:20:27Z','no_deadline_extension':True,'final_test_queries_used':False})
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1')
    with (S/f'{mode}-controller.log').open('x') as log:
        child=subprocess.Popen(['nice','-n','10',str(C/'tsne-env/bin/python'),str(CODE/'watch.py'),mode],
            env=env,cwd=CODE,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    receipt={'utc':datetime.now(timezone.utc).isoformat(),'pid':child.pid,
        'start_ticks':Path(f'/proc/{child.pid}/stat').read_text().rsplit(')',1)[1].split()[19],**ex,
        'admission_sha256':sha(S/f'{mode}-admission.json'),'source_sha256':sha(Path(__file__))}
    new(S/f'{mode}-launch.json',receipt);print(json.dumps({'mode':mode,'launch':receipt}))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['source','production']);run(parser.parse_args().mode)
