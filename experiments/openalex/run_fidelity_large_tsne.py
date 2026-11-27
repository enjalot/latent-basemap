"""Queue the2M-anchor support control after the registered GPU and CPU work."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from common import ROOT, disk_guard, sha256, write_json
from prepare_large_tsne import CAMPAIGN, STUDY


def run():
    plan = json.loads((STUDY / 'execution-contract.json').read_text())
    if plan['large_contract_sha256'] != sha256(STUDY / 'contract.json'):
        raise ValueError('Changed large-anchor contract')
    resource = json.loads((STUDY / 'resource-admission-v2.json').read_text())
    if plan['resource_admission_sha256'] != sha256(STUDY / 'resource-admission-v2.json'):
        raise ValueError('Changed resource admission')
    deadline = datetime.fromisoformat(plan['deadline_utc'].replace('Z', '+00:00')).timestamp()
    here = Path(__file__).resolve().parent
    if sha256(here / 'manifest.json') != plan['manifest_sha256']:
        raise ValueError('Changed frozen manifest')
    manifest = json.loads((here / 'manifest.json').read_text())
    children, failures, times = {}, [], []
    stopped = False
    def stop(*args):
        nonlocal stopped
        stopped = True
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    def status(state, **kw):
        write_json(STUDY / 'progress.json', {'status': state, 'pid': os.getpid(),
            'updated_utc': datetime.now(timezone.utc).isoformat(), 'failures': failures,
            'completed_jobs': times, 'children': {name: {'pid': child.pid, 'returncode': child.poll()}
                                                 for name, child in children.items()}, **kw})
    def in_time():
        return time.time() < deadline and not stopped
    def terminate(child, urgent=False):
        if child.poll() is None:
            child.kill() if urgent else child.terminate()
            try:
                child.wait(timeout=45)
            except subprocess.TimeoutExpired:
                child.kill(); child.wait()
    def resource_ok():
        available = next(int(line.split()[1]) * 1024 for line in Path('/proc/meminfo').read_text().splitlines()
                         if line.startswith('MemAvailable:'))
        if available < 16 * 2**30:
            return 'host_memory_floor'
        try:
            disk_guard(ROOT)
        except RuntimeError:
            return 'disk_floor'
        return None
    def launch(name, executable, script, arguments=()):
        for filename, digest in manifest.items():
            if sha256(here / filename) != digest:
                raise ValueError('Changed frozen large-anchor code')
        disk_guard(ROOT)
        if resource_ok():
            raise RuntimeError('Resource floor prevents launch')
        env = {**os.environ, 'PYTHONPATH': '/home/enjalot/code/latent-basemap',
            'OMP_NUM_THREADS': '16' if name.startswith('fit-') else '4',
            'OPENBLAS_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4'}
        with (STUDY / f'{name}.log').open('a') as log:
            child = subprocess.Popen([executable, '-u', str(here / script), *arguments], stdout=log,
                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True, env=env)
        children[name] = child
        return child
    def wait_child(name, child, stage_deadline):
        started = time.monotonic()
        reason = None
        while child.poll() is None and in_time() and time.time() < stage_deadline:
            reason = resource_ok()
            if reason:
                # Preserve the previous atomic checkpoint; do not allocate another on a resource-floor breach.
                for active in children.values():
                    terminate(active, urgent=True)
                break
            status('running', stage=name, gpu_queue_complete=name.startswith('fit-'))
            time.sleep(2)
        terminate(child)
        times.append({'stage': name, 'returncode': child.returncode, 'resource_stop_reason': reason,
            'controller_observed_seconds': time.monotonic() - started,
            'timing_note': 'Includes child startup and up to2s completion observation delay'})
        return reason
    try:
        while in_time():
            parent = json.loads((CAMPAIGN / 'density-2m-v1/progress.json').read_text())
            if parent['status'] in ['complete', 'gpu_queue_complete_cpu_scoring', 'incomplete', 'source_truth_failed']:
                gpu_live = any(name != 'score-watch' and child['returncode'] is None
                    and Path(f'/proc/{child["pid"]}').exists() for name, child in parent.get('children', {}).items())
                if not gpu_live:
                    if not (CAMPAIGN / 'density-2m-v1/source-truth/complete.json').exists():
                        status('dependency_failed', dependency=parent, reason='Density truth is required'); return
                    break
            if parent['status'] in ['primary_dependency_failed', 'stopped_by_signal', 'deadline_reached']:
                status('dependency_failed', dependency=parent); return
            status('waiting_for_density_gpu_queue'); time.sleep(15)
        if not in_time():
            status('stopped_by_signal' if stopped else 'deadline_reached'); return
        disk_guard(ROOT, resource['additional_storage_plan_gib'] * 2**30)
        graph = launch('graph-and-placement', '/data/latent-basemap/cuml-env/bin/python', 'campaign_large_graph.py')
        reason = wait_child('graph-and-placement', graph, deadline)
        if reason or graph.returncode or not (STUDY / 'preparation-complete.json').exists():
            failures.append({'stage': 'graph-and-placement', 'returncode': graph.returncode, 'reason': reason})
            status('preparation_failed'); return
        write_json(STUDY / 'gpu-queue-complete.json', {'status': 'complete',
            'preparation_receipt_sha256': sha256(STUDY / 'preparation-complete.json'),
            'updated_utc': datetime.now(timezone.utc).isoformat()})
        while in_time():
            parent = json.loads((CAMPAIGN / 'tsne-replication-progress.json').read_text())
            if parent['status'] in ['complete', 'fit_queue_complete_cpu_scoring', 'stage_incomplete']:
                break  # These states are only emitted after the active fit child exits.
            if parent['status'] in ['prior_queue_incomplete', 'stopped_by_signal', 'deadline_reached']:
                status('dependency_failed', dependency=parent, gpu_queue_complete=True); return
            status('waiting_for_replication_cpu_queue', gpu_queue_complete=True); time.sleep(15)
        if not in_time():
            status('stopped_by_signal' if stopped else 'deadline_reached', gpu_queue_complete=True); return
        scorer = launch('score-watch', sys.executable, 'campaign_large_tsne_score.py')
        window_path = STUDY / 'fit-window.json'
        if window_path.exists():
            window = json.loads(window_path.read_text())
        else:
            start = time.time()
            window = {'start_timestamp': start, 'deadline_timestamp': min(start + 21600, deadline),
                'large_contract_sha256': sha256(STUDY / 'contract.json'),
                'created_utc': datetime.now(timezone.utc).isoformat(),
                'policy': 'Single shared6h elapsed window for both dimensions; never renewed on retry'}
            write_json(window_path, window)
        if window['large_contract_sha256'] != sha256(STUDY / 'contract.json'):
            raise ValueError('Changed fit window binding')
        for dimension in [2, 3]:
            if not in_time() or time.time() >= window['deadline_timestamp']:
                break
            name = f'fit-{dimension}d'
            child = launch(name, str(CAMPAIGN / 'tsne-env/bin/python'), 'campaign_large_tsne.py',
                ['--dimension', str(dimension)])
            reason = wait_child(name, child, window['deadline_timestamp'])
            done = STUDY / f'fits/p100-{dimension}d-s0/complete.json'
            if reason or child.returncode or not done.exists():
                failures.append({'stage': name, 'returncode': child.returncode, 'reason': reason,
                    'fit_complete': done.exists()})
            if reason:
                break
        write_json(STUDY / 'fit-queue-terminal.json', {'status': 'terminal', 'failures': failures,
            'updated_utc': datetime.now(timezone.utc).isoformat(), 'completed_jobs': times,
            'missing_full_fits': [d for d in [2, 3] if not (STUDY / f'fits/p100-{d}d-s0/complete.json').exists()]})
        while scorer.poll() is None and in_time():
            reason = resource_ok()
            if reason:
                terminate(scorer, urgent=True); failures.append({'stage': 'score-watch', 'reason': reason}); break
            status('fit_queue_terminal_cpu_scoring', gpu_queue_complete=True); time.sleep(5)
        terminate(scorer)
        summary = STUDY / 'summary.json'
        complete = summary.exists() and json.loads(summary.read_text())['status'] == 'complete'
        status('complete' if complete and not failures and scorer.returncode == 0 else 'incomplete', gpu_queue_complete=True)
    finally:
        for child in children.values():
            terminate(child)


if __name__ == '__main__':
    run()
