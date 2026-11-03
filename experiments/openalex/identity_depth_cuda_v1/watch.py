"""Wait for the live prior GPU worker, then qualify in two separate processes."""
import signal
import subprocess
import traceback
from common import *

CHILD=None

def stop_child():
    if CHILD is not None and CHILD.poll() is None:
        CHILD.terminate()
        try:CHILD.wait(timeout=10)
        except subprocess.TimeoutExpired:CHILD.kill();CHILD.wait(timeout=10)

def alive(launch):
    p=Path(f'/proc/{launch["pid"]}/stat')
    try:return p.read_text().rsplit(')',1)[1].split()[19]==str(launch['start_ticks'])
    except FileNotFoundError:return False

def wait_for_GPU_worker(plan):
    dependency=C/'nce-kernel-noise-training-v1'
    launch=read(dependency/'fit-launch.json')
    start=time.monotonic()
    while True:
        guard()
        remaining=DEADLINE-time.time()
        assert remaining>=plan['minimum_remaining_campaign_seconds_to_start'],'Insufficient campaign time for qualification and proposed follow-up'
        live=alive(launch)
        if not live:
            assert not (dependency/'fit-error.json').exists(),'Prior GPU fit failed; no matched full control family'
            receipt=read(dependency/'fit-complete.json')
            assert receipt['status']=='complete' and receipt['GPU_released'] and len(receipt['cases'])==8
            return {'seconds':time.monotonic()-start,'prior_fit_launch':launch,'prior_worker_exited':True,
                    'prior_fit_complete_sha256':sha256(dependency/'fit-complete.json'),'CPU_scoring_not_a_gate':True}
        write_json(STUDY/'progress.json',{'status':'waiting_for_actual_GPU_worker_exit','utc':now(),
            'dependency_pid':launch['pid'],'dependency_start_ticks':launch['start_ticks'],
            'dependency_confirmed_live':True,'GPU_claimed':False,'remaining_campaign_seconds':remaining})
        time.sleep(5)

def run():
    global CHILD
    plan=qualify(False)
    decision=read(STUDY/'decision.json')
    assert decision['status']=='admit_training_only_CUDA_qualification_when_GPU_free'
    assert decision['contract_sha256']==sha256(STUDY/'contract.json')
    assert decision['manifest_sha256']==sha256(CODE/'manifest.json')
    assert decision['CPU_optimizer_complete_sha256']==sha256(STUDY/'CPU-optimizer-complete.json')
    assert read(STUDY/'CPU-optimizer-complete.json')['status']=='passed'
    total_start=time.monotonic()
    waited=wait_for_GPU_worker(plan)
    deadline=min(time.time()+plan['active_qualification_elapsed_cap_seconds'],DEADLINE)
    write_json(STUDY/'window.json',{'utc':now(),'deadline_timestamp':deadline,'waiting':waited,
        'max_active_seconds':plan['active_qualification_elapsed_cap_seconds'],'original_campaign_deadline_timestamp':DEADLINE})
    active_start=time.monotonic();records={}
    for phase in ['initial','resume']:
        guard();started=time.monotonic()
        peak,minimum_available,minimum_disk=0,memory_available(),shutil.disk_usage(C).free
        with (STUDY/f'{phase}.log').open('x') as log:
            CHILD=subprocess.Popen(['/home/enjalot/code/latent-basemap/.venv/bin/python','-u',str(CODE/'worker.py'),'--phase',phase],
                stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',NVIDIA_TF32_OVERRIDE='0',
                    CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',
                    NUMEXPR_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1'))
            write_json(STUDY/f'{phase}-launch.json',{'pid':CHILD.pid,'parent_pid':os.getpid(),'utc':now(),
                'start_ticks':Path(f'/proc/{CHILD.pid}/stat').read_text().rsplit(')',1)[1].split()[19]})
            while CHILD.poll() is None:
                try:lines=Path(f'/proc/{CHILD.pid}/status').read_text().splitlines()
                except FileNotFoundError:break
                rss=max([int(l.split()[1])*1024 for l in lines if l.startswith(('VmRSS:','VmHWM:'))] or [0])
                available,free=memory_available(),shutil.disk_usage(C).free
                peak,minimum_available,minimum_disk=max(peak,rss),min(minimum_available,available),min(minimum_disk,free)
                write_json(STUDY/'resource-observation.json',{'utc':now(),'phase':phase,'worker_pid':CHILD.pid,
                    'peak_worker_RSS_bytes':peak,'minimum_available_host_bytes':minimum_available,'minimum_free_disk_bytes':minimum_disk,
                    'deadline_timestamp':deadline})
                assert rss<=16*2**30 and available>=16*2**30 and free>=150*2**30 and time.time()<deadline
                time.sleep(2)
            CHILD.wait(timeout=10)
        assert CHILD.returncode==0 and read(STUDY/f'{phase}-complete.json')['status']=='complete'
        records[phase]={'status':'complete','worker_exited':True,'seconds':time.monotonic()-started,
            'peak_worker_RSS_bytes':peak,'minimum_available_host_bytes':minimum_available,'minimum_free_disk_bytes':minimum_disk,
            'complete_sha256':sha256(STUDY/f'{phase}-complete.json')}
        write_json(STUDY/f'{phase}-resource-complete.json',records[phase])
    write_json(STUDY/'terminal.json',{'status':'complete','utc':now(),'all_workers_exited':True,
        'complete_sha256':sha256(STUDY/'complete.json'),'resource_stages':records,
        'seconds_including_wait':time.monotonic()-total_start,'active_qualification_seconds':time.monotonic()-active_start,
        'waiting':waited,'production_fit_admitted':False,'final_test_queries_used':False})

if __name__=='__main__':
    def interrupt(*unused):raise InterruptedError('Own depth qualification monitor interrupted')
    signal.signal(signal.SIGTERM,interrupt);signal.signal(signal.SIGINT,interrupt)
    try:run()
    except BaseException:
        stop_child()
        if not (STUDY/'terminal.json').exists():
            write_json(STUDY/'terminal.json',{'status':'incomplete','utc':now(),'traceback':traceback.format_exc(),
                'all_started_children_exited':True,'partial_outputs_retained':True,'production_fit_admitted':False})
        raise
