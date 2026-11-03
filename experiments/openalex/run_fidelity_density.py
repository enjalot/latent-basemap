"""Run the registered density stress after1M trajectories and annealing GPU work."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from common import ROOT, disk_guard, sha256, write_json

CAMPAIGN = ROOT / 'research/fidelity-20261017'
PANEL = CAMPAIGN / 'density-2m-v1'


def run():
    plan = json.loads((PANEL / 'execution-contract.json').read_text())
    if plan['panel_contract_sha256'] != sha256(PANEL / 'contract.json'):
        raise ValueError('Changed registered density panel')
    deadline = datetime.fromisoformat(plan['deadline_utc'].replace('Z', '+00:00')).timestamp()
    here = Path(__file__).resolve().parent
    manifest = json.loads((here / 'manifest.json').read_text())
    children = {}
    failures = []
    stopped = False
    def signal_stop(*args):
        nonlocal stopped
        stopped = True
    signal.signal(signal.SIGTERM, signal_stop); signal.signal(signal.SIGINT, signal_stop)
    def status(state, **kw):
        write_json(PANEL / 'progress.json', {'status': state, 'pid': os.getpid(),
            'updated_utc': datetime.now(timezone.utc).isoformat(), 'failures': failures,
            'children': {name: {'pid': child.pid, 'returncode': child.poll()} for name, child in children.items()}, **kw})
    def in_time():
        return time.time() < deadline and not stopped
    def terminate(child):
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=45)
            except subprocess.TimeoutExpired:
                child.kill(); child.wait()
    def launch(name, executable, script, arguments=()):
        for filename, digest in manifest.items():
            if sha256(here / filename) != digest:
                raise ValueError('Changed frozen density worker')
        disk_guard(ROOT)
        env = {**os.environ, 'PYTHONPATH': '/home/enjalot/code/latent-basemap',
            'OMP_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4'}
        with (PANEL / f'{name}.log').open('a') as log:
            child = subprocess.Popen([executable, '-u', str(here / script), *arguments],
                stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                start_new_session=True, env=env)
        children[name] = child
        return child
    while in_time():
        primary = json.loads((CAMPAIGN / 'progress.json').read_text())
        ready = True
        for dimension in [2, 3]:
            job = primary.get('children', {}).get(f'dose-{dimension}d-1000000')
            receipt = CAMPAIGN / f'dose/constant-{dimension}d/u1000000/complete.json'
            if not job or job['returncode'] is None or not receipt.exists():
                ready = False
            elif job['returncode']:
                status('primary_dependency_failed', dependency=job); return
        if not ready:
            status('waiting_for_both_1m_trajectories'); time.sleep(30); continue
        anneal = json.loads((CAMPAIGN / 'anneal-progress.json').read_text())
        if anneal['status'] in ['complete', 'gpu_queue_complete_cpu_scoring', 'scoring_incomplete']:
            break
        if anneal['status'] in ['dependency_failed', 'dependency_stopped', 'stage_incomplete', 'restart_failed']:
            # A failed, exited annealing stage does not invalidate these independent maps.
            pid = anneal.get('child_pid')
            if pid and Path(f'/proc/{pid}').exists():
                status('waiting_for_anneal_child_exit', dependency=anneal)
                time.sleep(15); continue
            write_json(PANEL / 'anneal-admission-note.json', {'status': 'independent_density_work_admitted',
                'anneal_progress': anneal, 'reason': 'Prior GPU work has exited; density inputs do not use annealed weights'})
            break
        status('waiting_for_anneal_gpu_queue'); time.sleep(30)
    if not in_time():
        status('stopped_by_signal' if stopped else 'deadline_reached'); return
    try:
        scorer = launch('score-watch', sys.executable, 'campaign_density_score.py')
        stages = [('truth', sys.executable, PANEL / 'source-truth/complete.json'),
                  ('anchors', '/data/latent-basemap/cuml-env/bin/python', PANEL / 'anchor-search/complete.json'),
                  ('project', sys.executable, PANEL / 'projection-complete.json')]
        for stage, executable, expected in stages:
            if not in_time():
                break
            child = launch(stage, executable, 'campaign_density.py', ['--stage', stage])
            while child.poll() is None and in_time():
                status('running_gpu_stage', stage=stage); time.sleep(5)
            terminate(child)
            if child.returncode or not expected.exists():
                failures.append({'stage': stage, 'returncode': child.returncode, 'expected': str(expected)})
                if stage == 'truth':
                    terminate(scorer)
                    status('source_truth_failed'); return
        while scorer.poll() is None and in_time():
            status('gpu_queue_complete_cpu_scoring'); time.sleep(10)
        terminate(scorer)
        summary = PANEL / 'summary.json'
        complete = summary.exists() and json.loads(summary.read_text())['status'] == 'complete'
        if stopped or time.time() >= deadline:
            status('stopped_by_signal' if stopped else 'deadline_reached')
        else:
            status('complete' if complete and not failures and scorer.returncode == 0 else 'incomplete')
    finally:
        for child in children.values():
            terminate(child)


if __name__ == '__main__':
    run()
