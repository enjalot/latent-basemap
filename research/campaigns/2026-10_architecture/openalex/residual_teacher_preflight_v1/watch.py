"""External host-memory, disk and deadline monitor for this worker only."""
import os
from pathlib import Path
import signal
import subprocess
import time
import traceback
from common import C, CODE, STUDY, now, read, write_json as write, sha256 as sha, memory_available
import shutil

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
    execution = read(STUDY / 'execution.json')
    decision=read(STUDY/'decision.json')
    assert decision['status']=='admit_fixed_training_only_regression_preflight'
    assert sha(STUDY/'contract.json')==decision['contract_sha256']==execution['contract_sha256']
    assert sha(STUDY/'window.json')==decision['window_sha256']
    assert sha(CODE / 'manifest.json') == execution['manifest_sha256']
    for name, digest in read(CODE / 'manifest.json').items():
        assert sha(CODE / name) == digest
    started = time.monotonic()
    deadline = read(STUDY / 'window.json')['deadline_timestamp']
    peak, minimum_available, minimum_disk = 0, memory_available(), shutil.disk_usage(C).free
    with (STUDY / 'worker.log').open('x') as log:
        CHILD = subprocess.Popen(['/home/enjalot/code/latent-basemap/.venv/bin/python', '-u', str(CODE / 'worker.py')],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES='0', NVIDIA_TF32_OVERRIDE='0', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
                     MKL_NUM_THREADS='2', NUMEXPR_NUM_THREADS='2', CUBLAS_WORKSPACE_CONFIG=':4096:8', PYTHONDONTWRITEBYTECODE='1'), stdout=log, stderr=subprocess.STDOUT)
        write(STUDY / 'worker-launch.json', {'pid': CHILD.pid, 'parent_pid': os.getpid(), 'utc': now(),
            'start_ticks': Path(f'/proc/{CHILD.pid}/stat').read_text().rsplit(')', 1)[1].split()[19]})
        while CHILD.poll() is None:
            try:
                status = Path(f'/proc/{CHILD.pid}/status').read_text().splitlines()
                rss = max([int(line.split()[1]) * 1024 for line in status if line.startswith(('VmRSS:', 'VmHWM:'))] or [0])
            except FileNotFoundError:
                break
            available, free = memory_available(), shutil.disk_usage(C).free
            peak, minimum_available, minimum_disk = max(peak, rss), min(minimum_available, available), min(minimum_disk, free)
            observation = {'utc': now(), 'worker_pid': CHILD.pid, 'peak_worker_RSS_bytes': peak,
                'minimum_available_host_bytes': minimum_available, 'minimum_free_disk_bytes': minimum_disk,
                'sampling_seconds': 2, 'deadline_timestamp': deadline}
            write(STUDY / 'resource-observation.json', observation)
            assert rss <= 16 * 2**30, 'worker RSS limit'
            assert available >= 16 * 2**30, 'host available floor'
            assert free >= 150 * 2**30, 'disk floor'
            assert time.time() < deadline, 'deadline'
            time.sleep(2)
        CHILD.wait(timeout=10)
    assert CHILD.returncode == 0 and read(STUDY / 'complete.json')['status'] == 'complete'
    write(STUDY / 'terminal.json', {'status': 'complete', 'completed_utc': now(),
        'complete_sha256': sha(STUDY / 'complete.json'), 'worker_exited': True,
        'seconds': time.monotonic() - started, 'peak_worker_RSS_bytes': peak,
        'minimum_available_host_bytes': minimum_available, 'minimum_free_disk_bytes': minimum_disk,
        'development_map_fit_admitted': False, 'final_test_queries_used': False})


if __name__ == '__main__':
    def interrupt(*unused):
        raise InterruptedError('Own residual teacher preflight monitor interrupted')
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    try:
        run()
    except BaseException:
        stop_child()
        if not (STUDY / 'terminal.json').exists():
            write(STUDY / 'terminal.json', {'status': 'incomplete', 'utc': now(),
                'traceback': traceback.format_exc(), 'partial_outputs_retained': True, 'worker_exited': True})
        raise
