"""Add two fixed-dose initialization seeds after the placement CPU queue."""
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


def run():
    plan = json.loads((CAMPAIGN / 'tsne-replication-contract.json').read_text())
    deadline = datetime.fromisoformat(plan['deadline_utc'].replace('Z', '+00:00')).timestamp()
    here = Path(__file__).resolve().parent
    requested = False
    times = []
    def stop(*args):
        nonlocal requested
        requested = True
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    def status(state, **kw):
        write_json(CAMPAIGN / 'tsne-replication-progress.json', {'status': state, 'pid': os.getpid(),
            'updated_utc': datetime.now(timezone.utc).isoformat(), 'completed_jobs': times, **kw})
    while time.time() < deadline and not requested:
        parent = json.loads((CAMPAIGN / 'partial-tsne-progress.json').read_text())
        if parent['status'] == 'complete':
            break
        if parent['status'] == 'stage_incomplete':
            # This state is emitted only after its CPU child has exited.
            write_json(CAMPAIGN / 'tsne-replication-admission-note.json', {'prior_queue': parent,
                'reason': 'Independent seed work can proceed after an exited placement-stage failure'})
            break
        if parent['status'] in ['prior_queue_incomplete', 'stopped_by_signal', 'deadline_reached']:
            status('prior_queue_incomplete', dependency=parent); return
        status('waiting_for_partial_placement_cpu_queue'); time.sleep(15)
    def stage(name, executable, script, args, expected):
        if time.time() >= deadline or requested:
            return False
        for filename, digest in plan['code_sha256'].items():
            if sha256(here / filename) != digest:
                raise ValueError('Changed replication worker')
        disk_guard(ROOT, plan['additional_storage_plan_gib'] * 2**30)
        started = time.monotonic()
        with (CAMPAIGN / f'{name}.log').open('a') as log:
            child = subprocess.Popen([executable, '-u', str(here / script), *args],
                stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True,
                env={**os.environ, 'OPENBLAS_NUM_THREADS': '4', 'OMP_NUM_THREADS': '16'})
        while child.poll() is None and time.time() < deadline and not requested:
            status('running', stage=name, child_pid=child.pid); time.sleep(5)
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=45)
            except subprocess.TimeoutExpired:
                child.kill(); child.wait()
        times.append({'stage': name, 'returncode': child.returncode,
            'controller_observed_seconds': time.monotonic() - started,
            'timing_note': 'Includes child startup and up to5s completion observation delay'})
        if child.returncode or not expected.exists():
            status('stage_incomplete', stage=name, returncode=child.returncode); return False
        return True
    for seed in [1, 2]:
        for dimension in [2, 3]:
            for perplexity in [30, 100]:
                name = f'p{perplexity}-{dimension}d-s{seed}'
                if not stage(f'replicate-{name}', str(CAMPAIGN / 'tsne-env/bin/python'),
                    'campaign_tsne_replicate.py', ['--seed', str(seed), '--dimension', str(dimension), '--perplexity', str(perplexity)],
                    CAMPAIGN / f'tsne/{name}/complete.json'):
                    return
    while time.time() < deadline and not requested:
        ready = all((CAMPAIGN / f'tsne/p{p}-{d}d-s{s}/i00750/scoring-complete.json').exists()
                    for p in [30, 100] for d in [2, 3] for s in [0, 1, 2])
        if ready:
            break
        status('fit_queue_complete_cpu_scoring'); time.sleep(5)
    if not stage('replication-comparison', sys.executable, 'campaign_tsne_replication_compare.py', [],
        CAMPAIGN / 'tsne-replication/comparison.json'):
        return
    status('complete')


if __name__ == '__main__':
    run()
