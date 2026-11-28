"""Verify fresh-process recovery, finish 2M controls, then discover sampling strata."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from common import ROOT, sha256, write_json
from gpu_watch import start_ticks


def run(root=ROOT):
    here = Path(__file__).parent.resolve()
    out = root / 'training/uniform-2000000'
    status_path = root / 'initial-training-supervisor.json'
    started = time.monotonic()
    def status(state, **kw):
        value = {'status': state, 'pid': os.getpid(), 'start_ticks': start_ticks(os.getpid()),
                 'updated_utc': datetime.now(timezone.utc).isoformat(),
                 'elapsed_seconds': time.monotonic() - started, **kw}
        write_json(status_path, value)
        print(json.dumps(value), flush=True)
    import torch
    import native
    resumed = torch.load(out / 'native-2d/checkpoint.pt', map_location='cpu', weights_only=False)
    control = torch.load(out / 'restart-control-2d/checkpoint.pt', map_location='cpu', weights_only=False)
    fields = ['binding', 'model', 'optimizer', 'scaler', 'generator', 'cpu_rng', 'cuda_rng',
              'successful_updates', 'overflow_retries']
    checks = {key: native.equal_state(resumed[key], control[key]) for key in fields}
    if resumed['successful_updates'] != 128 or not all(checks.values()):
        status('stopped_restart_mismatch', checks=checks)
        raise ValueError('Fresh-process 64+64 versus uninterrupted 128 diverged')
    write_json(out / 'restart-audit.json', {'status': 'passed', 'protocol': 'Real 2M vectors/graph: 64 updates, exit; fresh process resumes 64; independently initialized fresh process runs 128 uninterrupted',
               'successful_updates': 128, 'exact_equal_fields': checks,
               'resumed_checkpoint_sha256': sha256(out / 'native-2d/checkpoint.pt'),
               'control_checkpoint_sha256': sha256(out / 'restart-control-2d/checkpoint.pt'),
               'fit_seconds_excluded_from_comparison': True})
    del resumed, control
    stages = [('fit_2d', 'train.py', ['--dimension', '2']),
              ('fit_3d', 'train.py', ['--dimension', '3']),
              ('cluster_discovery', 'cluster_sample.py', [])]
    for name, filename, args in stages:
        log_path = root / f'initial-{name}.log'
        with log_path.open('a') as log:
            child = subprocess.Popen([sys.executable, '-u', str(here / filename), '--root', str(root), *args],
                                     stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            status('running', stage=name, child_pid=child.pid, child_start_ticks=start_ticks(child.pid), log=str(log_path))
            while child.poll() is None:
                time.sleep(5)
            if child.returncode:
                status('stopped_dependency_failed', stage=name, exit_code=child.returncode, log=str(log_path))
                return child.returncode
        # A checkpointed early exit is not a completed fit.
        expected = (out / f'native-{2 if name == "fit_2d" else 3}d/complete.json') if name.startswith('fit_') else (root / 'cluster-sampling-100000-1024/complete.json')
        if not expected.exists():
            status('stopped_stage_incomplete', stage=name, expected=str(expected))
            return 2
    status('complete', stages=[x[0] for x in stages], next='Validation comparison against provider atlas and cluster-aware sampling arm; 4M/12M and full-corpus projection remain pending')
    return 0


if __name__ == '__main__':
    raise SystemExit(run())
