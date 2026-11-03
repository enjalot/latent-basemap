"""Wait for actual CPU prerequisite exit, then run one bounded initialization test."""
import os
from pathlib import Path
import signal
import subprocess
import time
from native_init_tsne_common import (STUDY, BASELINE, ROOT, read, now, qualified,
    sha256, write_json, live, resource_reason, disk_guard)

MAIN = '/home/enjalot/code/latent-basemap/.venv/bin/python'
TSNE = '/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/tsne-env/bin/python'
CAMPAIGN_DEADLINE = 1792283127


def run():
    plan = qualified(verify_inputs=False)
    if (STUDY/'window.json').exists() or (STUDY/'terminal.json').exists():
        raise FileExistsError('Previous controller attempt exists')
    directory = Path(__file__).parent
    while True:
        if time.time() >= CAMPAIGN_DEADLINE:
            raise TimeoutError('Campaign ended while queued')
        prior = read(BASELINE/'progress.json')
        pids = [int(prior['pid'])]+[int(v['pid']) for v in prior['children'].values()]
        running = [pid for pid in pids if live(pid)]
        if (BASELINE/'fit-queue-terminal.json').exists() and not running:
            break
        write_json(STUDY/'controller-progress.json', {'status': 'waiting_for_existing_cpu_queue',
            'pid': os.getpid(), 'live_prerequisite_pids': running, 'updated_utc': now()})
        time.sleep(5)
    disk_guard(ROOT, plan['additional_storage_plan_gib']*2**30)
    entered = time.time()
    total_deadline = min(entered+7200, CAMPAIGN_DEADLINE)
    fit_deadline = min(entered+5400, total_deadline-900)
    # Allow enough room for the completed PCA control's observed cost plus headroom.
    expected = read(BASELINE/'fits/p100-2d-s0/complete.json')['seconds_this_process']*1.35+600
    if fit_deadline-entered < expected:
        raise RuntimeError('Insufficient admitted fit time')
    write_json(STUDY/'window.json', {'created_utc': now(), 'started_timestamp': entered,
        'fit_deadline_timestamp': fit_deadline, 'deadline_timestamp': total_deadline,
        'contract_sha256': sha256(STUDY/'contract.json'), 'forecast_fit_with_allowance_seconds': expected,
        'prior_queue_terminal_sha256': sha256(BASELINE/'fit-queue-terminal.json'),
        'all_prerequisite_processes_exited': True})
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='16',
               OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4', NUMEXPR_NUM_THREADS='4')
    stages = []
    for name, interpreter, script, cap in [('fit', TSNE, 'fit_native_init_tsne.py', fit_deadline),
                                          ('score', MAIN, 'score_native_init_tsne.py', min(time.time()+7200, total_deadline))]:
        if name == 'score':
            cap = min(time.time()+900, total_deadline)
        stage_start = time.monotonic()
        with (STUDY/f'{name}.log').open('x') as log:
            child = subprocess.Popen([interpreter, '-u', str(directory/script)], env=env,
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            stopped_at, stop_reason = None, None
            while child.poll() is None:
                stop_reason = stop_reason or resource_reason(cap, rss_gib=48)
                try:
                    status = Path(f'/proc/{child.pid}/status').read_text().splitlines()
                    rss = int(next(line.split()[1] for line in status if line.startswith('VmRSS:')))*1024
                    if rss > (48 if name == 'fit' else 8)*2**30:
                        stop_reason = 'child_rss_cap'
                except (FileNotFoundError, StopIteration):
                    rss = 0
                if stop_reason and stopped_at is None:
                    child.send_signal(signal.SIGTERM)
                    stopped_at = time.monotonic()
                if stopped_at is not None and time.monotonic()-stopped_at > 60:
                    child.kill()
                write_json(STUDY/'controller-progress.json', {'status': 'running_'+name,
                    'pid': os.getpid(), 'child_pid': child.pid, 'child_rss_bytes': rss,
                    'stop_reason': stop_reason, 'updated_utc': now()})
                time.sleep(2)
            code = child.wait()
        stages.append({'stage': name, 'returncode': code, 'stop_reason': stop_reason,
                       'seconds': time.monotonic()-stage_start})
        if name == 'fit' and not list((STUDY/'fit').glob('i*/complete.json')):
            break
    result = read(STUDY/'summary.json') if (STUDY/'summary.json').exists() else {}
    status = 'complete' if result.get('status') == 'complete' and all(s['returncode'] == 0 for s in stages) else 'incomplete'
    write_json(STUDY/'terminal.json', {'status': status, 'stages': stages, 'completed_utc': now(),
        'contract_sha256': sha256(STUDY/'contract.json'), 'all_children_exited': True,
        'final_test_queries_used': False, 'gpu_used': False})


if __name__ == '__main__':
    try:
        run()
    except BaseException as exc:
        if not (STUDY/'controller-error-v2.json').exists():
            write_json(STUDY/'controller-error-v2.json', {'status': 'failed', 'error': repr(exc), 'utc': now()})
        raise
