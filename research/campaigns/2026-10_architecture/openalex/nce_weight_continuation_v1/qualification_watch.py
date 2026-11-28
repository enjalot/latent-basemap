"""Two separate own workers under one unchanged qualification deadline."""
import signal
import subprocess
import traceback
from common import *
STUDY = Q

CHILD = None


def stop_child():
    if CHILD is not None and CHILD.poll() is None:
        CHILD.terminate()
        try:
            CHILD.wait(timeout=10)
        except subprocess.TimeoutExpired:
            CHILD.kill()
            CHILD.wait(timeout=10)


def run():
    global CHILD
    qualify(False)
    decision = read(STUDY / 'decision.json')
    assert decision['status'] == 'admit_training_only_CUDA_qualification'
    assert sha256(Q.parent / 'contract.json') == decision['contract_sha256']
    assert sha256(STUDY / 'window.json') == decision['window_sha256']
    deadline = read(STUDY / 'window.json')['deadline_timestamp']
    records = {}
    total_start = time.monotonic()
    for phase in ['initial', 'resume']:
        guard()
        started = time.monotonic()
        peak, minimum_available, minimum_disk = 0, memory_available(), shutil.disk_usage(C).free
        with (STUDY / f'{phase}.log').open('x') as log:
            CHILD = subprocess.Popen(['nice','-n','10','/home/enjalot/code/latent-basemap/.venv/bin/python', '-u',
                str(CODE / 'qualification.py'), '--phase', phase], stdout=log, stderr=subprocess.STDOUT,
                env=dict(os.environ, CUDA_VISIBLE_DEVICES='0', NVIDIA_TF32_OVERRIDE='0', CUBLAS_WORKSPACE_CONFIG=':4096:8',
                    OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', NUMEXPR_NUM_THREADS='2', PYTHONDONTWRITEBYTECODE='1'))
            write_json(STUDY / f'{phase}-launch.json', {'pid': CHILD.pid, 'parent_pid': os.getpid(), 'utc': now(),
                'start_ticks': Path(f'/proc/{CHILD.pid}/stat').read_text().rsplit(')', 1)[1].split()[19]})
            while CHILD.poll() is None:
                try:
                    lines = Path(f'/proc/{CHILD.pid}/status').read_text().splitlines()
                except FileNotFoundError:
                    break
                rss = max([int(l.split()[1]) * 1024 for l in lines if l.startswith(('VmRSS:', 'VmHWM:'))] or [0])
                available, free = memory_available(), shutil.disk_usage(C).free
                peak, minimum_available, minimum_disk = max(peak, rss), min(minimum_available, available), min(minimum_disk, free)
                write_json(STUDY / 'resource-observation.json', {'utc': now(), 'phase': phase, 'worker_pid': CHILD.pid,
                    'peak_worker_RSS_bytes': peak, 'minimum_available_host_bytes': minimum_available,
                    'minimum_free_disk_bytes': minimum_disk, 'deadline_timestamp': deadline})
                assert rss <= 16 * 2**30 and available >= 16 * 2**30
                assert free >= 150 * 2**30 and time.time() < deadline
                time.sleep(2)
            CHILD.wait(timeout=10)
        assert CHILD.returncode == 0 and read(STUDY / f'{phase}-complete.json')['status'] == 'complete'
        records[phase] = {'status': 'complete', 'worker_exited': True, 'seconds': time.monotonic() - started,
            'peak_worker_RSS_bytes': peak, 'minimum_available_host_bytes': minimum_available,
            'minimum_free_disk_bytes': minimum_disk, 'complete_sha256': sha256(STUDY / f'{phase}-complete.json')}
        write_json(STUDY / f'{phase}-resource-complete.json', records[phase])
    write_json(STUDY / 'terminal.json', {'status': 'complete', 'completed_utc': now(), 'all_workers_exited': True,
        'complete_sha256': sha256(STUDY / 'complete.json'), 'resource_stages': records,
        'seconds': time.monotonic() - total_start, 'production_fit_admitted': False, 'final_test_queries_used': False})


if __name__ == '__main__':
    def interrupt(*unused):
        raise InterruptedError('Own CUDA qualification monitor interrupted')
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    try:
        run()
    except BaseException:
        stop_child()
        if not (STUDY / 'terminal.json').exists():
            write_json(STUDY / 'terminal.json', {'status': 'incomplete', 'utc': now(),
                'traceback': traceback.format_exc(), 'all_started_children_exited': True,
                'partial_outputs_retained': True, 'production_fit_admitted': False})
        raise
