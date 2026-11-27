"""Immutable bindings and limits for attraction-sampler GPU qualification."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
FROZEN = C / 'priority-code-v1'
STUDY = C / 'affinity-sampler-gpu-v2'
sys.path.insert(0, '/home/enjalot/code/latent-basemap')
sys.path.insert(0, str(FROZEN))
from common import ROOT, sha256, write_json, disk_guard
from campaign_density import check_time


def read(path):
    return json.loads(path.read_text())


def now():
    return datetime.now(timezone.utc).isoformat()


def checked(path, expected):
    if sha256(path) != expected:
        raise ValueError('Changed qualification input: '+str(path))


def guard(started=None):
    check_time()
    disk_guard(ROOT, 4*2**30)
    if started is not None and time.monotonic()-started >= 900:
        raise TimeoutError('Single900-second GPU qualification cap')
    window = STUDY / 'gpu-window.json'
    if started is not None and window.exists() and time.time() >= read(window)['deadline_timestamp']:
        raise TimeoutError('Original qualification GPU window expired')


def qualify_code():
    plan, execution = read(STUDY / 'contract.json'), read(STUDY / 'execution.json')
    checked(STUDY / 'contract.json', execution['contract_sha256'])
    manifest = Path(__file__).with_name('manifest.json')
    checked(manifest, execution['manifest_sha256'])
    for name, digest in read(manifest).items():
        checked(Path(__file__).with_name(name), digest)
    checked(FROZEN / 'manifest.json', plan['frozen_training_manifest_sha256'])
    for name, digest in read(FROZEN / 'manifest.json').items():
        checked(FROZEN / name, digest)
    return plan


def qualify_inputs(plan, check=lambda: None):
    for name, digest in plan['input_sha256'].items():
        check()
        checked(Path(name), digest)
    if read(C / 'affinity-sampler-cpu-v1/complete.json')['status'] != 'passed':
        raise ValueError('CPU sampler qualification absent')
    if read(C / 'affinity-sampler-prep-v2/complete.json')['status'] != 'complete':
        raise ValueError('CDF preparation incomplete')


def case_name(dimension, recipe, width, weighted):
    return f'{recipe}-{dimension}d-k{width}-' + ('weighted' if weighted else 'uniform')
