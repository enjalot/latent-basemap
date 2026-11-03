"""Continue selected 4M/12M fits after the sampling study; stop on failed gates."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from common import ROOT, sha256, write_json
from gpu_watch import start_ticks


def run(root=ROOT, attempt='v1', probe_name='graph-spill-probe'):
    if not attempt.isalnum():
        raise ValueError('Attempt must be alphanumeric')
    prefix = 'scaleup' if attempt == 'v1' else f'scaleup-{attempt}'
    here = Path(__file__).parent.resolve()
    started = time.monotonic()
    cpu_jobs = []
    def status(state, **kw):
        value = {'status': state, 'pid': os.getpid(), 'start_ticks': start_ticks(os.getpid()),
                 'updated_utc': datetime.now(timezone.utc).isoformat(), 'elapsed_seconds': time.monotonic() - started, **kw}
        write_json(root / f'{prefix}-progress.json', value)
        print(json.dumps(value), flush=True)
    status('waiting_for_sampling_selection')
    while True:
        prior = json.loads((root / 'sampling-study-progress.json').read_text())
        if prior['status'] == 'complete':
            break
        if prior['status'].startswith('stopped'):
            status('stopped_dependency_failed', dependency='sampling-study', detail=prior)
            return 2
        try:
            alive = start_ticks(prior['pid']) == prior['start_ticks']
        except FileNotFoundError:
            alive = False
        if not alive:
            status('stopped_dependency_failed', dependency='sampling-study', reason='worker exited without completion')
            return 2
        time.sleep(5)
    selected_path = root / 'selected-training-strategy.json'
    selected = json.loads(selected_path.read_text())
    if selected['status'] != 'selected' or selected['test_queries_used'] or selected['arm'] not in ['uniform', 'cluster']:
        raise ValueError('Invalid sampling decision')
    arm = selected['arm']
    scripts = ['build_graph.py', 'build_spill_graph.py', 'train.py', 'native.py', 'train_arm.py', 'project_validation.py', 'score_validation.py',
               'run_scaleup.py', 'common.py', 'gpu.py', 'gpu_watch.py', 'qualify_selection.py']
    code = {s: sha256(here / s) for s in scripts}
    contract = {'schema': 'openalex-scaleup-v2', 'attempt': attempt, 'probe_name': probe_name,
                'strategy_sha256': sha256(selected_path), 'arm': arm,
                'rungs': [4000000, 12000000], 'dimensions': [2, 3], 'updates': [30000, 90000],
                'code_sha256': code, 'full_corpus_projection_rows': 125130657,
                'graph_limits': '4M resident CAGRA with27.5GB RMM cap and30GB whole-device cap;12M requires separate2M spill qualification plus its own exhaustive audit',
                'cpu_scoring': 'Launch after each paired inference; independent of subsequent GPU jobs',
                'full_corpus_projection': 'Input manifest produced after all six heads; streaming projection is a subsequent stage'}
    contract_path = root / f'{prefix}-contract.json'
    if contract_path.exists() and json.loads(contract_path.read_text()) != contract:
        raise ValueError('Existing contract differs; use a new attempt and preserve old results')
    write_json(contract_path, contract)
    stages = []
    for n in [4000000, 12000000]:
        if n == 12000000:
            stages.append(('spill-qualification-2m', '/data/latent-basemap/cuml-env/bin/python', 'build_spill_graph.py',
                           ['--rows', '2000000', '--arm', arm, '--probe', '--probe-name', probe_name], root / f'training/{arm}-2000000/{probe_name}/complete.json', False))
        script = 'build_graph.py' if n == 4000000 else 'build_spill_graph.py'
        stages.append((f'graph-{n}', '/data/latent-basemap/cuml-env/bin/python', script,
                       ['--rows', str(n), '--arm', arm], root / f'training/{arm}-{n}/graph/complete.json', False))
        for d in [2, 3]:
            args = ['--rows', str(n), '--arm', arm, '--dimension', str(d)]
            stages.append((f'fit-{n}-{d}d', sys.executable, 'train_arm.py', args, root / f'training/{arm}-{n}/native-{d}d/complete.json', False))
            stages.append((f'project-{n}-{d}d', sys.executable, 'project_validation.py', args, root / f'training/{arm}-{n}/native-{d}d-fp32-projection/complete.json', False))
        endpoints = [f'{arm}-{n}-{d}d' for d in [2, 3]]
        stages.append((f'score-{n}', sys.executable, 'score_validation.py', ['--endpoints', *endpoints],
                       root / f'validation/scores/{arm}-{n}-3d/complete.json', True))
    for name, python, script, args, expected, cpu in stages:
        if expected.exists():
            if json.loads(expected.read_text())['status'] not in ['passed', 'complete']:
                raise ValueError('Existing stage failed its gate')
            continue
        for filename, expected_hash in code.items():
            if sha256(here / filename) != expected_hash:
                raise ValueError(f'Code changed during scale-up: {filename}')
        log_path = root / f'{prefix}-logs' / f'{name}.log'
        log_path.parent.mkdir(exist_ok=True)
        log = log_path.open('a')
        child = subprocess.Popen([python, '-u', str(here / script), '--root', str(root), *args],
                                 stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        log.close()
        if cpu:
            cpu_jobs.append((child, name, expected, log_path))
            continue
        status('running', arm=arm, stage=name, child_pid=child.pid, log=str(log_path))
        while child.poll() is None:
            time.sleep(5)
        if child.returncode or not expected.exists():
            status('stopped_dependency_failed', arm=arm, stage=name, exit_code=child.returncode, log=str(log_path))
            return 2
    for child, name, expected, log_path in cpu_jobs:
        while child.poll() is None:
            time.sleep(2)
        if child.returncode or not expected.exists():
            status('stopped_dependency_failed', stage=name, exit_code=child.returncode, log=str(log_path))
            return 2
    heads = []
    for n in [2000000, 4000000, 12000000]:
        for d in [2, 3]:
            folder = root / f'training/{arm}-{n}/native-{d}d'
            receipt = json.loads((folder / 'complete.json').read_text())
            if receipt['status'] != 'complete' or sha256(folder / 'model.pt') != receipt['files']['model.pt']['sha256']:
                raise ValueError('Completed model changed')
            heads.append({'train_rows': n, 'dimension': d, 'arm': arm, 'model': str(folder / 'model.pt'),
                          'model_sha256': receipt['files']['model.pt']['sha256'], 'fit_receipt_sha256': sha256(folder / 'complete.json')})
    write_json(root / 'full-projection-inputs.json', {'status': 'ready', 'projection_rows': 125130657,
        'cohort_complete_sha256': sha256(root / 'projection-cohort/complete.json'), 'selected_strategy_sha256': sha256(selected_path),
        'inference': 'same normalized fp16 inputs promoted to fp32; full fp32 network, TF32 disabled',
        'heads': heads, 'preview': 'titles, no stored abstracts', 'projected_full_corpus': False})
    endpoints = ['provider', *[f'{arm}-{n}-{d}d' for n in [2000000,4000000,12000000] for d in [2,3]]]
    log_path = root / f'{prefix}-logs/final-comparison.log'
    with log_path.open('a') as log:
        child = subprocess.run([sys.executable, '-u', str(here / 'score_validation.py'), '--root', str(root),
                                '--endpoints', *endpoints, '--compare-name', 'selected-six-heads'], stdout=log, stderr=subprocess.STDOUT)
    if child.returncode:
        status('stopped_dependency_failed', stage='final-comparison', exit_code=child.returncode)
        return child.returncode
    status('complete', arm=arm, trained_heads=6, full_projection_inputs=str(root / 'full-projection-inputs.json'),
           next='Stream selected125.13M works once through all six fp32 heads and shared title previews')
    return 0


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--attempt', default='v1')
    p.add_argument('--probe-name', default='graph-spill-probe')
    a = p.parse_args()
    raise SystemExit(run(a.root, a.attempt, a.probe_name))
