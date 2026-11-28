"""Independent GPU and CPU queues under original, immutable production deadlines."""
import signal
import subprocess
import traceback
from common import *

CHILDREN = {}


def stop_one(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)


def run():
    qualify(False)
    decision = read(STUDY/'decision.json')
    assert decision['status'] == 'admit_fixed_four_case_depth_production'
    assert decision['contract_sha256'] == sha256(STUDY/'contract.json')
    assert decision['window_sha256'] == sha256(STUDY/'window.json')
    window = read(STUDY/'window.json')
    started = time.monotonic()
    handles = []
    for kind,script,threads,cuda in [('fit','worker.py',2,'0'),('score','scoring.py',4,'')]:
        log = (STUDY/f'{kind}.log').open('x')
        handles.append(log)
        child = subprocess.Popen(['nice','-n','10','/home/enjalot/code/latent-basemap/.venv/bin/python','-u',str(CODE/script)],
            stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=cuda,NVIDIA_TF32_OVERRIDE='0',CUBLAS_WORKSPACE_CONFIG=':4096:8',
                OMP_NUM_THREADS=str(threads),OPENBLAS_NUM_THREADS=str(threads),MKL_NUM_THREADS=str(threads),
                NUMEXPR_NUM_THREADS=str(threads),PYTHONDONTWRITEBYTECODE='1'))
        CHILDREN[kind] = child
        write_json(STUDY/f'{kind}-launch.json',{'utc':now(),'pid':child.pid,'controller_pid':os.getpid(),
            'start_ticks':Path(f'/proc/{child.pid}/stat').read_text().rsplit(')',1)[1].split()[19]})
    peaks = {kind:0 for kind in CHILDREN}
    minimum_free,minimum_host = shutil.disk_usage(C).free,memory_available()
    while any(p.poll() is None for p in CHILDREN.values()):
        free,available = shutil.disk_usage(C).free,memory_available()
        minimum_free,minimum_host = min(minimum_free,free),min(minimum_host,available)
        if free < 150*GIB or available < 16*GIB or time.time() >= window['deadline_timestamp']:
            raise RuntimeError('Production disk, host, or whole-study limit')
        for kind,child in CHILDREN.items():
            if child.poll() is not None:
                continue
            try:
                lines = Path(f'/proc/{child.pid}/status').read_text().splitlines()
            except FileNotFoundError:
                continue
            rss = max([int(l.split()[1])*1024 for l in lines if l.startswith(('VmRSS:','VmHWM:'))] or [0])
            peaks[kind] = max(peaks[kind],rss)
            if rss > 16*GIB or (kind=='fit' and time.time() >= window['fit_deadline_timestamp']):
                stop_one(child)
                write_json(STUDY/f'{kind}-resource-stop.json',{'utc':now(),'RSS_bytes':rss,'original_deadline_enforced':True})
        write_json(STUDY/'resource-observation.json',{'utc':now(),'peak_worker_RSS_bytes':peaks,
            'minimum_free_disk_bytes':minimum_free,'minimum_available_host_bytes':minimum_host,
            'returncodes':{k:p.poll() for k,p in CHILDREN.items()},'seconds':time.monotonic()-started})
        # A scoring failure never terminates a scientifically independent GPU fit.
        if CHILDREN['fit'].poll() is not None and not (STUDY/'fit-complete.json').exists() and not (STUDY/'fit-error.json').exists():
            write_json(STUDY/'fit-error.json',{'status':'incomplete','utc':now(),'returncode':CHILDREN['fit'].returncode})
        time.sleep(2)
    for p in CHILDREN.values():
        p.wait(timeout=10)
    for h in handles:
        h.close()
    complete = all(p.returncode==0 for p in CHILDREN.values()) and (STUDY/'summary.json').exists() and (STUDY/'result-audit.json').exists()
    write_json(STUDY/'terminal.json',{'status':'complete' if complete else 'incomplete','utc':now(),
        'all_workers_exited':True,'returncodes':{k:p.returncode for k,p in CHILDREN.items()},
        'peak_worker_RSS_bytes':peaks,'minimum_free_disk_bytes':minimum_free,'minimum_available_host_bytes':minimum_host,
        'seconds':time.monotonic()-started,'contract_sha256':sha256(STUDY/'contract.json'),
        'summary_sha256':sha256(STUDY/'summary.json') if (STUDY/'summary.json').exists() else None,
        'final_test_queries_used':False})


if __name__ == '__main__':
    def interrupt(*unused):
        raise InterruptedError('Own NCE controller interrupted')
    signal.signal(signal.SIGTERM,interrupt)
    signal.signal(signal.SIGINT,interrupt)
    try:
        run()
    except BaseException:
        for p in CHILDREN.values():
            stop_one(p)
        write_json(STUDY/'terminal.json',{'status':'incomplete','utc':now(),'traceback':traceback.format_exc(),
            'all_started_children_exited':True,'partial_outputs_retained':True,'final_test_queries_used':False})
        raise
