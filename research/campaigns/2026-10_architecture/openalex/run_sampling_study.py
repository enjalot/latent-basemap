"""Matched 500K pilots and 2M confirmation, then freeze one nested sampler."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from common import ROOT, sha256, write_json
from gpu_watch import start_ticks


def choose(root):
    """Conservative shared 2D/3D policy, registered before candidate scores."""
    scores = {}
    for arm in ['uniform', 'cluster']:
        scores[arm] = [np.load(root / f'validation/scores/{arm}-2000000-{d}d/recall.f64.npy') for d in [2, 3]]
    delta = np.concatenate([scores['cluster'][i] - scores['uniform'][i] for i in range(2)], axis=1)
    rng = np.random.default_rng(2026101502)
    boot = np.empty((10000, 4))
    for start in range(0, len(boot), 100):
        draws = rng.integers(0, len(delta), (100, len(delta)))
        boot[start:start + 100] = delta[draws].mean(axis=1)
    ci = np.quantile(boot, [.025 / 4, 1 - .025 / 4], axis=0).T
    mean = delta.mean(axis=0)
    graph_recall = {}
    for arm in ['uniform', 'cluster']:
        graph = json.loads((root / f'training/{arm}-2000000/graph/complete.json').read_text())
        graph_recall[arm] = graph['audit_attempts'][-1]['mean_strict_recall_at_15']
    fidelity_matched = min(graph_recall.values()) >= .99 and abs(graph_recall['uniform'] - graph_recall['cluster']) <= .005
    macro_deltas = []
    for d in [2, 3]:
        a, b = [json.loads((root / f'validation/scores/{arm}-2000000-{d}d/complete.json').read_text()) for arm in ['uniform', 'cluster']]
        for cohort in ['field', 'decade', 'type']:
            macro_deltas.extend((np.array(b['cohort_macro'][cohort]['mean_recall']) - np.array(a['cohort_macro'][cohort]['mean_recall'])).tolist())
    # Require a practical positive effect in both dimensions at the broader
    # browsing budget, no negative local point estimate, and no material macro
    # regression. Failure means retain uniform, not proof enrichment cannot help.
    promoted = (fidelity_matched and np.all(ci[[1, 3], 0] > 0)
                and np.all(mean[[1, 3]] >= .001) and np.all(mean[[0, 2]] >= 0)
                and min(macro_deltas) >= -.0025)
    result = {'status': 'selected', 'arm': 'cluster' if promoted else 'uniform',
              'order': ['2d_B250', '2d_B2000', '3d_B250', '3d_B2000'],
              'cluster_minus_uniform': mean.tolist(), 'family95_ci': ci.tolist(),
              'graph_recall': graph_recall, 'graph_fidelity_matched': bool(fidelity_matched),
              'minimum_cohort_macro_delta': min(macro_deltas), 'rule_passed': bool(promoted),
              'test_queries_used': False, 'rule_sha256': sha256(root / 'sampling-study-contract.json'),
              'limitations': 'One fitted seed and validation sample; retaining uniform is not proof that representative sampling cannot improve another recipe'}
    write_json(root / 'selected-training-strategy.json', result)
    return result


def run(root=ROOT):
    here = Path(__file__).parent.resolve()
    env = '/data/latent-basemap/cuml-env/bin/python'
    started = time.monotonic()
    contract = {'schema': 'openalex-sampling-study-v1', 'code_sha256': sha256(Path(__file__)),
                'stages': 'Matched500K uniform/cluster 2D/3D, then 2M cluster confirmation against existing uniform2M; float32 inference; validation only',
                'dose': '3750 successful updates at500K;15000 at2M; same model, optimizer and seeds',
                'promotion_rule': '2M matched graph recall>=.99, between-arm gap<=.005; Bonferroni4-contrast family95 lower bounds positive at B2000 in BOTH2D/3D; those point gains>=.001; B250 point deltas nonnegative; every field/decade/type macro point delta>=-.0025. Otherwise uniform remains default.',
                'selection_population': 'fixed qualified nested 2M/4M/12M supports; one common sampler across dimensions',
                'sealed_final_test_queries_used': False, 'written_utc': datetime.now(timezone.utc).isoformat()}
    path = root / 'sampling-study-contract.json'
    if path.exists():
        raise ValueError('Study already registered; preserve the original run')
    write_json(path, contract)
    stages = []
    for n, arms in [(500000, ['uniform', 'cluster']), (2000000, ['cluster'])]:
        for arm in arms:
            if not (root / f'training/{arm}-{n}/graph/complete.json').exists():
                stages.append((f'graph-{arm}-{n}', env, 'build_graph.py', ['--rows', str(n), '--arm', arm], root / f'training/{arm}-{n}/graph/complete.json'))
            for d in [2, 3]:
                stages.append((f'fit-{arm}-{n}-{d}d', sys.executable, 'train_arm.py', ['--rows', str(n), '--arm', arm, '--dimension', str(d)], root / f'training/{arm}-{n}/native-{d}d/complete.json'))
                stages.append((f'project-{arm}-{n}-{d}d', sys.executable, 'project_validation.py', ['--rows', str(n), '--arm', arm, '--dimension', str(d)], root / f'training/{arm}-{n}/native-{d}d-fp32-projection/complete.json'))
        endpoints = [f'{a}-{n}-{d}d' for a in ['uniform', 'cluster'] for d in [2, 3]]
        stages.append((f'score-{n}', sys.executable, 'score_validation.py', ['--endpoints', *endpoints, '--compare-name', f'sampling-{n}'], root / f'validation/comparisons/sampling-{n}.json'))
    def status(state, **kw):
        value = {'status': state, 'pid': os.getpid(), 'start_ticks': start_ticks(os.getpid()),
                 'updated_utc': datetime.now(timezone.utc).isoformat(), 'elapsed_seconds': time.monotonic() - started, **kw}
        write_json(root / 'sampling-study-progress.json', value)
        print(json.dumps(value), flush=True)
    for name, python, script, args, expected in stages:
        if expected.exists():
            continue
        log_path = root / 'study-logs' / f'{name}.log'
        log_path.parent.mkdir(exist_ok=True)
        with log_path.open('a') as log:
            child = subprocess.Popen([python, '-u', str(here / script), '--root', str(root), *args],
                                     stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            status('running', stage=name, child_pid=child.pid, log=str(log_path))
            while child.poll() is None:
                time.sleep(5)
            if child.returncode or not expected.exists():
                status('stopped_dependency_failed', stage=name, exit_code=child.returncode, expected=str(expected), log=str(log_path))
                return 2
    selected = choose(root)
    status('complete', selected_strategy=selected['arm'], next='4M and12M scale-up using the selected nested sampler')
    return 0


if __name__ == '__main__':
    raise SystemExit(run())
