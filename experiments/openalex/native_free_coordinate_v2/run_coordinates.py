"""Wait without a GPU claim, then run the qualified native-coordinate study."""
import signal
import subprocess
from coordinate_common import *

CHILD=None
OWN_WINDOW=False

def stop_child():
    if CHILD is not None and CHILD.poll() is None:
        CHILD.terminate()
        try:CHILD.wait(timeout=45)
        except subprocess.TimeoutExpired:CHILD.kill();CHILD.wait()

def run():
    global OWN_WINDOW
    if any((STUDY/n).exists() for n in ['window.json','terminal.json']):raise FileExistsError('Preserve free-coordinate execution')
    plan=qualify(False);decision=require_decision()
    if os.environ.get('CUDA_VISIBLE_DEVICES')=='':raise ValueError('GPU controller needs visible CUDA')
    while not predecessor_ready():
        guard(1792283127-plan['program_window_seconds'])
        if (PREDECESSOR/'terminal.json').exists() and read(PREDECESSOR/'terminal.json')['status']=='incomplete':
            raise RuntimeError('Predecessor failed before GPU completion')
        write_json(STUDY/'progress.json',{'status':'waiting_for_12M_GPU_completion','pid':os.getpid(),
            'updated_utc':now(),'GPU_claimed':False,'final_test_queries_used':False})
        time.sleep(5)
    guard()
    if time.time()+plan['program_window_seconds']>1792283127:raise TimeoutError('Insufficient campaign time')
    started=time.time();w={'created_utc':now(),'start_timestamp':started,
        'fit_deadline_timestamp':started+plan['fit_window_seconds'],'deadline_timestamp':started+plan['program_window_seconds'],
        'controller':identity(os.getpid()),'contract_sha256':sha256(STUDY/'contract.json'),
        'decision_sha256':sha256(STUDY/'decision.json'),'predecessor_gpu_terminal_sha256':sha256(PREDECESSOR/'gpu-terminal.json')}
    write_json(STUDY/'window.json',w);OWN_WINDOW=True;jobs=[]
    environment=dict(os.environ,PYTHONPATH='/home/enjalot/code/latent-basemap',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',
        MKL_NUM_THREADS='4',NUMEXPR_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1')
    def launch(name,script,deadline,cpu=False):
        global CHILD
        guard(deadline);clock=time.monotonic();env=dict(environment,CUDA_VISIBLE_DEVICES='') if cpu else environment
        with (STUDY/f'{name}.log').open('x') as log:
            CHILD=subprocess.Popen(['/home/enjalot/code/latent-basemap/.venv/bin/python','-u',str(CODE/script)],
                env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                while CHILD.poll() is None:
                    guard(deadline)
                    write_json(STUDY/'progress.json',{'status':'running','stage':name,'pid':os.getpid(),
                        'worker_pid':CHILD.pid,'updated_utc':now(),'completed_jobs':jobs})
                    time.sleep(2)
            finally:stop_child()
        jobs.append({'stage':name,'pid':CHILD.pid,'returncode':CHILD.returncode,'observed_seconds':time.monotonic()-clock})
        if CHILD.returncode:raise RuntimeError('Free-coordinate stage failed: '+name)
    launch('fit','train_coordinates.py',w['fit_deadline_timestamp'])
    assert read(STUDY/'fits/terminal.json')['status']=='complete'
    launch('score-and-audit','score_coordinates.py',w['deadline_timestamp'],cpu=True)
    assert read(STUDY/'result-audit.json')['status']=='passed'
    launch('render','render_coordinates.py',w['deadline_timestamp'],cpu=True)
    write_json(STUDY/'terminal.json',{'status':'complete_and_audited','completed_utc':now(),
        'summary_sha256':sha256(STUDY/'summary.json'),'audit_sha256':sha256(STUDY/'result-audit.json'),
        'jobs':jobs,'all_children_exited':True,'seconds':time.time()-started,
        'no_automatic_further_extension':True,'final_test_queries_used':False})

if __name__=='__main__':
    def stop(*unused):raise InterruptedError('Free-coordinate controller interrupted')
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:run()
    except BaseException as error:
        stop_child()
        if OWN_WINDOW and not (STUDY/'terminal.json').exists():
            write_json(STUDY/'terminal.json',{'status':'incomplete','error':repr(error),'completed_utc':now(),
                'all_started_children_exited':CHILD is None or CHILD.poll() is not None})
        raise
