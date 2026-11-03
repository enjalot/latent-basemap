import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys

import pytest

from experiments.benchmark_20261019 import scheduler as s


def campaign(tmp_path):
    contract = s.read(s.ROOT / 'campaign.json')
    end = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
    contract.update(deadline_utc=end, new_fit_cutoff_utc=end)
    contract['resources'].update(root_free_floor_gib=0, data2_free_floor_gib=0,
                                 host_available_floor_gib=0)
    (tmp_path / 'jobs').mkdir()
    s.write(tmp_path / 'campaign.json', contract)
    return contract


def spec(name='smoke'):
    return {'id': name, 'argv': [sys.executable, '-c', 'print("ok")'], 'threads': 1,
            'memory_gib': 1, 'disk_gib': 0, 'seconds': 10, 'gpu': False}


def test_reservations_and_deadline(tmp_path):
    contract = campaign(tmp_path)
    job = spec()
    assert s.limits(job, contract, tmp_path, []) is None
    active = [{'spec': {**job, 'threads': 24}}]
    assert s.limits(job, contract, tmp_path, active) == 'CPU reservations full'
    contract['deadline_utc'] = datetime.now(timezone.utc).isoformat()
    assert 'deadline' in s.limits(job, contract, tmp_path, [])


def test_bounded_job_and_duplicate(tmp_path):
    campaign(tmp_path)
    job = spec()
    assert s.run(job, tmp_path) == 0
    receipt = s.read(tmp_path / 'jobs' / 'smoke' / 'receipt.json')
    assert receipt['status'] == 'complete'
    assert receipt['gpu_stage_seconds'] == 0
    assert s.run(job, tmp_path) == 0
    with pytest.raises(RuntimeError, match='already used'):
        s.run({**job, 'argv': [sys.executable, '-c', 'print("different")']}, tmp_path)


def test_timeout_kills_process_group(tmp_path):
    campaign(tmp_path)
    pid_file = tmp_path / 'descendant.pid'
    script = ('import subprocess,time,pathlib; '
              'p=subprocess.Popen(["sleep","90"]); '
              f'pathlib.Path({str(pid_file)!r}).write_text(str(p.pid)); time.sleep(90)')
    job = {**spec('timeout'), 'argv': [sys.executable, '-c', script], 'seconds': 0.4}
    assert s.run(job, tmp_path) == 1
    receipt = s.read(tmp_path / 'jobs' / 'timeout' / 'receipt.json')
    assert receipt['status'] == 'failed'
    assert receipt['wall_seconds'] < 10
    p = s.process(int(pid_file.read_text()))
    assert p is None or p['state'] == 'Z'


def test_environment_cannot_bypass_gpu_ownership(tmp_path):
    contract = campaign(tmp_path)
    with pytest.raises(AssertionError, match='reserved'):
        s.validate({**spec(), 'env': {'BASEMAP_UNSAFE_NO_LEASE': '1'}}, contract)


@pytest.mark.parametrize('entrypoint', [
    ['-m', 'experiments.benchmark_20261019.native_fit'],
    ['-m', 'experiments.benchmark_20261019.parametric_fit'],
    ['experiments/benchmark_20261019/run.py'],
    [str(s.REPO / 'experiments/benchmark_20261019/run.py')],
])
def test_training_entrypoints_require_fit_admission_label(tmp_path, entrypoint):
    contract = campaign(tmp_path)
    job = {**spec(), 'argv': [sys.executable, *entrypoint, 'spec.json']}
    for extra in ({}, {'is_fit': False}):
        with pytest.raises(AssertionError, match='training entrypoint'):
            s.validate({**job, **extra}, contract)
    s.validate({**job, 'is_fit': True}, contract)
    s.validate({**spec(), 'argv': [sys.executable, '-m',
               'experiments.benchmark_20261019.projection_only', 'spec.json'],
               'is_fit': False}, contract)


def test_source_snapshot_retains_original_bytes(tmp_path):
    repo = tmp_path / 'repo'
    source = repo / 'basemap' / 'example.py'
    source.parent.mkdir(parents=True)
    source.write_text('version = 1\n')
    root = tmp_path / 'run'
    before = s.source_snapshot(root, repo)
    again = s.source_snapshot(root, repo)
    assert before == again
    source.write_text('version = 2\n')
    after = s.source_snapshot(root, repo)
    assert after['identity_sha256'] != before['identity_sha256']
    original = root / 'code' / 'objects' / before['files']['basemap/example.py']
    assert original.read_text() == 'version = 1\n'
    assert s.read(before['path'])['files'] == before['files']
