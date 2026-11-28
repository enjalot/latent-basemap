"""Durable 24h campaign with independent CPU fitting/scoring and GPU dose queues."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from common import ROOT, disk_guard, sha256, write_json
from gpu_watch import start_ticks

CAMPAIGN = ROOT / 'research/fidelity-20261017'


def run():
    here = Path(__file__).resolve().parent
    campaign = json.loads((CAMPAIGN / 'contract.json').read_text())
    deadline = datetime.fromisoformat(campaign['deadline_utc'].replace('Z', '+00:00')).timestamp()
    code = json.loads((here / 'manifest.json').read_text())
    children = {}
    failures = []
    stopped = False
    def stop(*args):
        nonlocal stopped
        stopped = True
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    def status(state, **extra):
        write_json(CAMPAIGN / 'progress.json', {'status': state, 'pid': os.getpid(),
            'start_ticks': start_ticks(os.getpid()), 'updated_utc': datetime.now(timezone.utc).isoformat(),
            'deadline_utc': campaign['deadline_utc'], 'failures': failures,
            'children': {k: {'pid': v.pid, 'returncode': v.poll()} for k, v in children.items()}, **extra})
    def launch(name, python, script, arguments=()):
        disk_guard(ROOT)
        for filename, digest in code.items():
            if sha256(here / filename) != digest:
                raise ValueError('Frozen worker code changed')
        env = {**os.environ, 'PYTHONPATH': '/home/enjalot/code/latent-basemap',
               'OPENBLAS_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OMP_NUM_THREADS': '16'}
        with (CAMPAIGN / f'{name}.log').open('a') as log:
            child = subprocess.Popen([python, '-u', str(here / script), *arguments],
                stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                start_new_session=True, env=env)
        children[name] = child
        status('running', last_launch=name)
        return child
    def wait(child, name, expected):
        while child.poll() is None:
            if stopped or time.time() >= deadline:
                child.terminate()
                try:
                    child.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    child.kill(); child.wait()
                return False
            status('running', active_gpu_stage=name)
            time.sleep(10)
        if child.returncode or not expected.exists():
            failures.append({'stage': name, 'returncode': child.returncode, 'missing': str(expected)})
            status('stage_failed', active_gpu_stage=name)
            return False
        return True
    for dimension in [2, 3]:
        gate = json.loads((CAMPAIGN / f'dose/restart-{dimension}d.json').read_text())
        if gate['status'] != 'passed' or gate['worker_sha256'] != code['campaign_dose.py']:
            raise ValueError('Unqualified dose restart worker')
    launch('score-watch', sys.executable, 'campaign_score.py')
    graph = CAMPAIGN / 'tsne-graph/complete.json'
    graph_launch = json.loads((CAMPAIGN / 'graph-launch.json').read_text())
    while not graph.exists() and time.time() < deadline and not stopped:
        pid_path = Path('/proc') / str(graph_launch['pid'])
        alive = pid_path.exists() and (pid_path / 'stat').read_text().split(')')[-1].split()[0] != 'Z'
        if not alive:
            failures.append({'stage': 'tsne-graph', 'error': 'Worker exited without qualified receipt'})
            break
        status('waiting_for_anchor_graph')
        time.sleep(5)
    tsne_python = str(CAMPAIGN / 'tsne-env/bin/python')
    tsne_queue = [(2, 30, 0), (3, 30, 0)]
    tsne_active = None
    def advance_cpu():
        nonlocal tsne_active
        if not graph.exists() or stopped or time.time() >= deadline:
            return
        if tsne_active:
            child, name, expected = tsne_active
            if child.poll() is None:
                return
            if child.returncode or not expected.exists():
                failures.append({'stage': name, 'returncode': child.returncode, 'missing': str(expected)})
            tsne_active = None
        if tsne_queue:
            dimension, perplexity, seed = tsne_queue.pop(0)
            name = f'tsne-p{perplexity}-{dimension}d-s{seed}'
            expected = CAMPAIGN / 'tsne' / f'p{perplexity}-{dimension}d-s{seed}/complete.json'
            if not expected.exists():
                child = launch(name, tsne_python, 'campaign_tsne.py',
                    ['--dimension', str(dimension), '--perplexity', str(perplexity), '--seed', str(seed)])
                tsne_active = (child, name, expected)
    failed_dimensions = set()
    for target in campaign['dose']['milestones']:
        for dimension in [2, 3]:
            if stopped or time.time() >= deadline:
                break
            advance_cpu()
            if dimension in failed_dimensions:
                continue
            expected = CAMPAIGN / f'dose/constant-{dimension}d/u{target:07d}/complete.json'
            if expected.exists():
                continue
            name = f'dose-{dimension}d-{target}'
            child = launch(name, sys.executable, 'campaign_dose.py',
                ['--dimension', str(dimension), '--target', str(target)])
            # Independent CPU t-SNE can advance while this GPU segment runs.
            while child.poll() is None and not stopped and time.time() < deadline:
                advance_cpu()
                status('running', active_gpu_stage=name, target_total_updates=target)
                time.sleep(10)
            if not wait(child, name, expected):
                failed_dimensions.add(dimension)
        if stopped or time.time() >= deadline:
            break
    # The goal remains active for evidence-driven follow-ups; this worker only
    # owns the registered initial queues and must never invent filler work.
    while time.time() < deadline and not stopped:
        advance_cpu()
        status('initial_dose_queue_finished', next='Review scores and register adaptive follow-ups')
        time.sleep(30)
    for child in children.values():
        if child.poll() is None:
            child.terminate()
    for child in children.values():
        if child.poll() is None:
            try:
                child.wait(timeout=45)
            except subprocess.TimeoutExpired:
                child.kill(); child.wait()
    status('stopped_by_signal' if stopped else 'deadline_reached')


if __name__ == '__main__':
    run()
