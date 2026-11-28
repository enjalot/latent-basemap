"""Admission checks for the recorded queue amendment; no training changes."""
import json
from pathlib import Path

from common import ROOT, sha256

CAMPAIGN = ROOT / 'research/fidelity-20261017'
PRIORITY = CAMPAIGN / 'priority-v1'


def read(path):
    return json.loads(Path(path).read_text())


def identity(pid):
    path = Path('/proc') / str(pid)
    try:
        stat = (path / 'stat').read_text().split(')')[-1].split()
        return {'pid': int(pid), 'start_ticks': stat[19], 'state': stat[0],
                'argv': (path / 'cmdline').read_bytes().decode().split('\0')[:-1]}
    except (FileNotFoundError, ProcessLookupError):
        return None


def alive(saved):
    current = identity(saved['pid'])
    return bool(current and current['state'] != 'Z' and
                current['start_ticks'] == saved['start_ticks'])


def verify_plan():
    plan = read(PRIORITY / 'contract.json')
    for path, digest in plan['original_contracts'].items():
        if sha256(Path(path)) != digest:
            raise ValueError('An original scientific contract changed')
    return plan


def require_relinquished():
    verify_plan()
    receipt = read(PRIORITY / 'primary-relinquished.json')
    if receipt['status'] != 'parked_after_matched_300k':
        raise ValueError('Missing matched primary checkpoints')
    if receipt['priority_contract_sha256'] != sha256(PRIORITY / 'contract.json'):
        raise ValueError('Changed queue amendment')
    if any(alive(item) for item in receipt['exited_processes']):
        raise ValueError('A former primary process is still alive')
    for dimension in [2, 3]:
        path = CAMPAIGN / f'dose/constant-{dimension}d/u0300000/complete.json'
        result = read(path)
        if (sha256(path) != receipt['milestone_receipts'][str(dimension)] or
                result['status'] != 'complete' or result['completed_total'] != 300000):
            raise ValueError('Changed matched 300K checkpoint')
    return receipt


def require_density_preparation():
    require_relinquished()
    receipt = read(PRIORITY / 'density-preparation-complete.json')
    if receipt['status'] != 'complete':
        raise ValueError('Density preparation did not complete')
    if any(alive(item) for item in receipt['exited_processes']):
        raise ValueError('Density GPU process is still alive')
    for path, digest in receipt['receipts'].items():
        if sha256(Path(path)) != digest:
            raise ValueError('Density preparation changed')
    return receipt
