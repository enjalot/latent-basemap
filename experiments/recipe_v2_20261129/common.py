"""Shared campaign utilities: GPU coordination, resource/stop-gate checks, ledger, provenance."""
from __future__ import annotations

import datetime
import glob
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

WORKTREE = Path('/home/enjalot/code/latent-basemap-worktrees/recipe-v2-20261129')
LABS_ROOT = Path('/home/enjalot/code/latent-labs')
COORD_DIR = LABS_ROOT / 'coordination'
COORD_FILE = COORD_DIR / 'gpu-recipe-v2-20261129.json'
OUT_ROOT = Path('/data2/latent-basemap-research/recipe-v2-20261129')
CAMPAIGN_DIR = LABS_ROOT / 'research/campaigns/recipe-v2-20261129'
LEDGER_FILE = OUT_ROOT / 'ledger.jsonl'

RULER_ROOT = Path('/data2/latent-basemap-research/ruler-20261109')
SURGERY_ROOT = Path('/data2/latent-basemap-research/local-surgery-20261123')
HEXMAP_ROOT = Path('/data2/hunt-lab/hexmap')
MONET_ROOT = Path('/data2/monet')
OPENALEX_ROOT = Path('/data2/latent-basemap-research/openalex-search-20261122')
EMBEDDINGS_ROOT = Path('/data/embeddings')

VRAM_CAP_GB = 26.0
MIN_DATA2_FREE_GIB = 250.0
MIN_DATA_FREE_GIB = 150.0


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def git_commit(repo: Path = WORKTREE) -> str:
    return subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_stop_gates() -> dict[str, Any]:
    """Verify disk headroom and kernel health before starting any stage/job."""
    st2 = shutil.disk_usage('/data2')
    st1 = shutil.disk_usage('/data')
    free2 = st2.free / (1024 ** 3)
    free1 = st1.free / (1024 ** 3)
    if free2 < MIN_DATA2_FREE_GIB:
        raise RuntimeError(f'HARD STOP: /data2 free space {free2:.1f} GiB < {MIN_DATA2_FREE_GIB} GiB')
    if free1 < MIN_DATA_FREE_GIB:
        raise RuntimeError(f'HARD STOP: /data free space {free1:.1f} GiB < {MIN_DATA_FREE_GIB} GiB')
    # Check kernel log if readable (ignore permission errors)
    alerts = []
    try:
        out = subprocess.run(['dmesg', '-T'], capture_output=True, text=True, timeout=5)
        if out.returncode == 0:
            for line in out.stdout.splitlines()[-200:]:
                if any(k in line for k in ('nvidia_uvm', 'soft lockup', 'general protection')):
                    alerts.append(line)
    except Exception:
        pass
    if alerts:
        raise RuntimeError(f'HARD STOP: kernel alert detected: {alerts[-1]}')
    return {'data2_free_gib': round(free2, 1), 'data_free_gib': round(free1, 1), 'kernel_alerts': 0}


def check_other_gpu_leases() -> list[dict[str, Any]]:
    """Read all coordination/gpu-*.json except ours; return any live active jobs."""
    active = []
    for p in sorted(glob.glob(str(COORD_DIR / 'gpu-*.json'))):
        if Path(p).resolve() == COORD_FILE.resolve():
            continue
        try:
            d = json.loads(Path(p).read_text())
        except Exception:
            continue
        cur = d.get('current') or []
        for job in cur:
            pid = job.get('pid')
            if pid and Path(f'/proc/{pid}').exists():
                active.append({'file': Path(p).name, 'job': job})
    return active


def update_coord(current: list[dict[str, Any]], pending: list[dict[str, Any]] | None = None, notes: str | None = None) -> None:
    doc = json.loads(COORD_FILE.read_text()) if COORD_FILE.exists() else {
        'agent': 'recipe-v2-20261129', 'current': [], 'pending': [], 'requests': [], 'responses': [], 'notes': '',
    }
    doc['updated'] = utc_now()
    doc['current'] = current
    if pending is not None:
        doc['pending'] = pending
    if notes is not None:
        doc['notes'] = notes
    COORD_FILE.write_text(json.dumps(doc, indent=2) + '\n')


class GpuLease:
    """Context manager: checks stop gates + other gpu-*.json, claims VRAM cap, heartbeats, releases."""

    def __init__(self, job_id: str, desc: str, vram_gb: float = 20.0, est_hours: float = 0.5, profile: str = 'moderate'):
        self.job_id = job_id
        self.desc = desc
        self.vram_gb = min(float(vram_gb), VRAM_CAP_GB)
        self.est_hours = est_hours
        self.profile = profile
        self.t0 = 0.0

    def __enter__(self):
        check_stop_gates()
        other = check_other_gpu_leases()
        if other:
            raise RuntimeError(f'GPU occupied by another active agent: {other}')
        self.t0 = time.monotonic()
        now = datetime.datetime.now(datetime.timezone.utc)
        eta = now + datetime.timedelta(hours=self.est_hours)
        update_coord([{
            'job_id': self.job_id,
            'desc': self.desc,
            'gpu_profile': self.profile,
            'vram_gb': self.vram_gb,
            'pid': os.getpid(),
            'started': now.strftime('%Y-%m-%dT%H:%M:%SZ'),
            'eta': eta.strftime('%Y-%m-%dT%H:%M:%SZ'),
            'preemptible': True,
        }])
        try:
            import torch
            if torch.cuda.is_available():
                total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
                frac = min(0.95, VRAM_CAP_GB / max(total_gb, 1.0))
                torch.cuda.set_per_process_memory_fraction(frac, 0)
        except Exception:
            pass
        return self

    def heartbeat(self) -> None:
        doc = json.loads(COORD_FILE.read_text())
        doc['updated'] = utc_now()
        COORD_FILE.write_text(json.dumps(doc, indent=2) + '\n')

    def release(self) -> None:
        update_coord([])

    def __exit__(self, exc_type, exc, tb):
        dt = time.monotonic() - self.t0
        self.release()
        record_ledger({
            'ts': utc_now(),
            'job_id': self.job_id,
            'desc': self.desc,
            'gpu_s': round(dt, 2),
            'status': 'ok' if exc_type is None else f'err:{exc_type.__name__}',
            'git_commit': git_commit(),
        })


def record_ledger(entry: dict[str, Any]) -> None:
    LEDGER_FILE.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER_FILE.open('a', encoding='utf-8') as f:
        f.write(json.dumps(entry) + '\n')


def write_json_provenance(path: Path, data: dict[str, Any], recipe_sha256: str | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(data)
    payload['_provenance'] = {
        'generated_utc': utc_now(),
        'git_commit': git_commit(),
        'recipe_sha256': recipe_sha256 or 'pre-freeze-s1-s3',
    }
    raw = (json.dumps(payload, indent=2) + '\n').encode('utf-8')
    path.write_bytes(raw)
    (path.parent / f'{path.name}.sha256').write_text(f'{sha256_bytes(raw)}  {path.name}\n')
    return path
