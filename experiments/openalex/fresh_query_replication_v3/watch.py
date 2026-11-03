"""Own and reap all replication stages under the unchanged campaign window."""
import signal, subprocess, sys, traceback
from replication_common import *
CHILD=None

def stopped():
    if CHILD is not None and CHILD.poll() is None:
        CHILD.terminate()
        try:CHILD.wait(timeout=10)
        except subprocess.TimeoutExpired:CHILD.kill();CHILD.wait(timeout=10)

def run(mode):
    global CHILD
    started=time.monotonic();qualify();workers=[];peak=0
    py='/home/enjalot/code/latent-basemap/.venv/bin/python';tsne=str(C/'tsne-env/bin/python')
    stages=([(py,'project_native.py',[],True),(tsne,'placement.py',['qualify'],False)] if mode=='qualification' else
            [('/data/latent-basemap/cuml-env/bin/python','gpu_neighbors.py',[],True),(py,'gpu_truth.py',[],True),
             (tsne,'placement.py',['fresh'],False),(tsne,'score_family.py',[],False)])
    for interpreter,filename,args,gpu in stages:
        guard();name=filename.removesuffix('.py')+'-'+(args[0] if args else 'run')
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='0' if gpu else '',NVIDIA_TF32_OVERRIDE='0',
            CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',
            MKL_NUM_THREADS='4',NUMEXPR_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1')
        with (S/f'{mode}-{name}.log').open('x') as log:
            CHILD=subprocess.Popen(['nice','-n','10',interpreter,str(CODE/filename),*args],
                env=env,cwd=CODE,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
            row={'pid':CHILD.pid,'start_ticks':Path(f'/proc/{CHILD.pid}/stat').read_text().rsplit(')',1)[1].split()[19],
                'utc':now(),'stage':name,'GPU_used':gpu}
            write(S/f'{mode}-{name}-launch.json',row)
            while CHILD.poll() is None:
                guard(fit=filename!='score_family.py')
                p=Path(f'/proc/{CHILD.pid}/status')
                if p.exists():
                    rss=max([int(v.split()[1])*1024 for v in p.read_text().splitlines() if v.startswith(('VmRSS:','VmHWM:'))] or [0])
                    assert rss<=48*2**30;peak=max(peak,rss)
                write(S/f'{mode}-resource-observation.json',{'utc':now(),'stage':name,'pid':CHILD.pid,'peak_worker_RSS_bytes':peak,'seconds':time.monotonic()-started})
                time.sleep(2)
            row['returncode']=CHILD.wait();row['exited_utc']=now();workers.append(row)
            assert row['returncode']==0
    result={'status':'complete','utc':now(),'workers':workers,'all_workers_reaped':True,
        'seconds':time.monotonic()-started,'peak_worker_RSS_bytes':peak,'final_test_queries_used':False}
    if mode=='production':
        assert read(S/'summary.json')['status']=='complete' and read(S/'result-audit.json')['status']=='passed'
        result['summary_sha256']=sha(S/'summary.json')
    write(S/f'{mode}-terminal.json',result)

if __name__=='__main__':
    def stop(*unused):raise InterruptedError('Replication controller stopped')
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    mode=sys.argv[1];assert mode in ['qualification','production']
    try:run(mode)
    except BaseException:
        stopped();write(S/f'{mode}-terminal.json',{'status':'incomplete','utc':now(),
            'traceback':traceback.format_exc(),'all_started_workers_reaped':True,'partial_artifacts_preserved':True,'final_test_queries_used':False});raise
