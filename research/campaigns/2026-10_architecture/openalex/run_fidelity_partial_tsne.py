"""Run qualified fixed-reference placement after the multiscale CPU queue."""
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
    plan = json.loads((CAMPAIGN / 'partial-tsne-contract.json').read_text())
    deadline = datetime.fromisoformat(plan['deadline_utc'].replace('Z', '+00:00')).timestamp()
    here = Path(__file__).resolve().parent
    requested = False
    def stop(*args):
        nonlocal requested
        requested = True
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    def status(state, **kw):
        write_json(CAMPAIGN / 'partial-tsne-progress.json', {'status': state, 'pid': os.getpid(),
            'updated_utc': datetime.now(timezone.utc).isoformat(), **kw})
    while time.time() < deadline and not requested:
        parent = json.loads((CAMPAIGN / 'multiscale-tsne-progress.json').read_text())
        if parent['status'] == 'complete':
            break
        if parent['status'] in ['stage_incomplete', 'prior_queue_incomplete', 'stopped_by_signal', 'deadline_reached']:
            status('prior_queue_incomplete', dependency=parent); return
        status('waiting_for_multiscale_cpu_queue'); time.sleep(15)
    stages = [(f'partial-{d}d', str(CAMPAIGN / 'tsne-env/bin/python'), 'campaign_partial_tsne_v2.py',
               ['--dimension', str(d)], CAMPAIGN / f'partial-tsne/p100-{d}d-s0-i00750/complete.json') for d in [2, 3]]
    stages.append(('partial-comparison', sys.executable, 'campaign_partial_compare.py', [], CAMPAIGN / 'partial-tsne/comparison.json'))
    for name, executable, script, arguments, expected in stages:
        if time.time() >= deadline or requested:
            break
        for filename, digest in plan['code_sha256'].items():
            if sha256(here / filename) != digest:
                raise ValueError('Changed partial-placement worker')
        disk_guard(ROOT, plan['additional_storage_plan_gib'] * 2**30)
        env = {**os.environ, 'OPENBLAS_NUM_THREADS': '4', 'OMP_NUM_THREADS': '16'}
        with (CAMPAIGN / f'{name}.log').open('a') as log:
            child = subprocess.Popen([executable, '-u', str(here / script), *arguments],
                stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True, env=env)
        while child.poll() is None and time.time() < deadline and not requested:
            status('running', stage=name, child_pid=child.pid); time.sleep(15)
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=45)
            except subprocess.TimeoutExpired:
                child.kill(); child.wait()
        if child.returncode or not expected.exists():
            status('stage_incomplete', stage=name, returncode=child.returncode); return
    status('stopped_by_signal' if requested else 'complete' if time.time() < deadline else 'deadline_reached')


if __name__ == '__main__':
    run()
