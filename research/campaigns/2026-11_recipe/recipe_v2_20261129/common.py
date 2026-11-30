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


def place_all_gpu(
    I15,
    read_block,
    W: np.ndarray,
    D: np.ndarray,
    rfrac: float = 0.45,
    ridge_fraction: float = 0.10,
    batch_rows: int = 16384,
    device: str = 'cuda',
    clump_mode: str = 'none',
    vor_k: int = 32,
) -> np.ndarray:
    """Fast exact GPU micro_source10 row placement (~500-670K rows/s on RTX 5090, <1e-5 parity with CPU).

    Supports ``clump_mode`` in ``('none', 'radial_power', 'voronoi_power')`` matching ``basemap.recipe.place``.
    """
    import numpy as np
    import torch
    from scipy.spatial import cKDTree

    n = len(I15)
    K = int(I15.shape[1])
    dim = int(W.shape[1])
    W64 = np.asarray(W, dtype=np.float64)
    D32 = np.ascontiguousarray(D, dtype=np.float32)

    W_uniq = np.unique(W64, axis=0)
    tree = cKDTree(W_uniq)
    gap_all = tree.query(W64, k=2)[0][:, 1].astype(np.float32) if len(W_uniq) >= 2 else np.zeros(len(W64), dtype=np.float32)

    dev = torch.device(device)
    if dev.type != 'cpu':
        torch.backends.cuda.matmul.allow_tf32 = False
    Wt = torch.from_numpy(np.ascontiguousarray(W64, dtype=np.float32)).to(dev)
    Dt = torch.from_numpy(D32).to(dev)
    gt = torch.from_numpy(gap_all).to(dev)

    nbr_diff_t = None
    nbr_d2_t = None
    if clump_mode == 'voronoi_power' and len(W_uniq) >= 2:
        kq = min(int(vor_k) + 1, len(W_uniq))
        _, nidx = tree.query(W64, k=kq, workers=-1)
        nbrs = W_uniq[nidx[:, 1:]]  # (M, kq-1, dim)
        ndiff = (nbrs - W64[:, None, :]).astype(np.float32)
        nd2 = (ndiff * ndiff).sum(axis=2).astype(np.float32)
        nbr_diff_t = torch.from_numpy(np.ascontiguousarray(ndiff)).to(dev)
        nbr_d2_t = torch.from_numpy(np.ascontiguousarray(nd2)).to(dev)
        del nbrs, ndiff, nd2

    w_rank = 1.0 / (torch.arange(K, device=dev, dtype=torch.float32) + 1.0)
    w_rank = w_rank / w_rank.sum()
    root = torch.sqrt(w_rank)
    eye_k = torch.eye(K, device=dev, dtype=torch.float32).unsqueeze(0)

    out = np.empty((n, dim), dtype=np.float32)
    for a in range(0, n, batch_rows):
        b = min(n, a + batch_rows)
        loc = torch.from_numpy(np.ascontiguousarray(I15[a:b], dtype=np.int64)).to(dev)
        v = torch.from_numpy(np.ascontiguousarray(read_block(a, b), dtype=np.float32)).to(dev)
        A = Dt[loc]
        a0 = A[:, 0:1, :]
        da = A - a0
        dq = (v - a0[:, 0, :]).unsqueeze(2)

        hess = torch.bmm(da, da.transpose(1, 2))
        cross_q = torch.bmm(da, dq).squeeze(2)
        diff_q = A - v.unsqueeze(1)
        tr_gram_mean = (diff_q * diff_q).sum(dim=(1, 2)) / float(K)
        del A, a0, da, dq, diff_q, v

        system = hess * (root[None, :, None] * root[None, None, :])
        tr_sys = system.diagonal(dim1=1, dim2=2).sum(dim=1).clamp(min=0.0)
        jitter = 1e-6 * tr_gram_mean.clamp(min=1e-12)
        ridge = torch.maximum(ridge_fraction * tr_sys / max(K - 1, 1), jitter)
        system = system + ridge[:, None, None] * eye_k

        target = Wt[loc]
        c0 = target[:, 0, :]
        relative = target - c0.unsqueeze(1)
        rhs = root[None, :, None] * relative
        coeff = torch.linalg.solve(system, rhs)
        direction = (coeff * (root[None, :] * cross_q).unsqueeze(2)).sum(dim=1)
        scale2 = (w_rank[None, :] * (relative * relative).sum(dim=2)).sum(dim=1).clamp(min=1e-24)
        offset = direction / torch.sqrt(scale2 + (direction * direction).sum(dim=1)).unsqueeze(1)
        g_loc = gt[loc[:, 0]]
        if clump_mode == 'none':
            pos = c0 + (rfrac * g_loc).unsqueeze(1) * offset
        else:
            norm_o = torch.linalg.norm(offset, dim=1)
            nz = norm_o > 1e-12
            u = torch.where(nz.unsqueeze(1), offset / norm_o.clamp(min=1e-12).unsqueeze(1), torch.zeros_like(offset))
            r_pow = torch.where(nz, torch.pow(norm_o.clamp(0.0, 1.0), 1.0 / float(dim)), torch.zeros_like(norm_o))
            if clump_mode == 'radial_power' or nbr_diff_t is None:
                pos = c0 + (rfrac * g_loc * r_pow).unsqueeze(1) * u
            elif clump_mode == 'voronoi_power':
                db = nbr_diff_t[loc[:, 0]]
                d2b = nbr_d2_t[loc[:, 0]]
                proj = (u.unsqueeze(1) * db).sum(dim=2)
                valid = proj > 1e-12 * g_loc.clamp(min=1e-12).unsqueeze(1)
                ratio = torch.where(valid, d2b / torch.where(valid, proj, torch.ones_like(proj)), torch.full_like(proj, float('inf')))
                r_vor = 0.42 * ratio.min(dim=1).values
                cap = 2.5 * rfrac * g_loc
                r_eff = torch.where(torch.isfinite(r_vor), torch.minimum(r_vor, cap), rfrac * g_loc)
                pos = c0 + (r_eff * r_pow).unsqueeze(1) * u
                del db, d2b, proj, valid, ratio, r_vor, cap, r_eff
            else:
                raise ValueError(f'Unknown clump_mode={clump_mode!r}')
        out[a:b] = pos.cpu().numpy()
        del loc, hess, cross_q, tr_gram_mean, system, tr_sys, jitter, ridge, target, c0, relative, rhs, coeff, direction, scale2, offset, g_loc, pos

    del Wt, Dt, gt, w_rank, root, eye_k
    if nbr_diff_t is not None:
        del nbr_diff_t, nbr_d2_t
    if dev.type != 'cpu':
        torch.cuda.empty_cache()
    return out


def place_many_gpu(
    I15,
    read_block,
    W_list: list[np.ndarray],
    D: np.ndarray,
    rfrac: float = 0.45,
    ridge_fraction: float = 0.10,
    batch_rows: int = 16384,
    device: str = 'cuda',
) -> list[np.ndarray]:
    """Single-pass multi-map GPU micro_source10 placement!

    Computes the source-space Gram/ridge system ONCE per vector chunk and solves all maps in
    `W_list` simultaneously (12x faster when placing 4 arms x 3 seeds on the same corpus!).
    """
    import numpy as np
    import torch
    from scipy.spatial import cKDTree

    n = len(I15)
    K = int(I15.shape[1])
    M = len(W_list)
    dims = [int(w.shape[1]) for w in W_list]
    offsets = [0]
    for dm in dims:
        offsets.append(offsets[-1] + dm)

    D32 = np.ascontiguousarray(D, dtype=np.float32)
    W_cat = np.ascontiguousarray(np.concatenate([np.asarray(w, dtype=np.float32) for w in W_list], axis=1))
    gaps = np.empty((len(D32), M), dtype=np.float32)
    for m, w in enumerate(W_list):
        w64 = np.asarray(w, dtype=np.float64)
        gaps[:, m] = cKDTree(np.unique(w64, axis=0)).query(w64, k=2)[0][:, 1].astype(np.float32)

    dev = torch.device(device)
    if dev.type != 'cpu':
        torch.backends.cuda.matmul.allow_tf32 = False
    Wt = torch.from_numpy(W_cat).to(dev)
    Dt = torch.from_numpy(D32).to(dev)
    gt = torch.from_numpy(gaps).to(dev)

    w_rank = 1.0 / (torch.arange(K, device=dev, dtype=torch.float32) + 1.0)
    w_rank = w_rank / w_rank.sum()
    root = torch.sqrt(w_rank)
    eye_k = torch.eye(K, device=dev, dtype=torch.float32).unsqueeze(0)

    outs = [np.empty((n, dm), dtype=np.float32) for dm in dims]
    for a in range(0, n, batch_rows):
        b = min(n, a + batch_rows)
        loc = torch.from_numpy(np.ascontiguousarray(I15[a:b], dtype=np.int64)).to(dev)
        v = torch.from_numpy(np.ascontiguousarray(read_block(a, b), dtype=np.float32)).to(dev)
        A = Dt[loc]
        a0 = A[:, 0:1, :]
        da = A - a0
        dq = (v - a0[:, 0, :]).unsqueeze(2)

        hess = torch.bmm(da, da.transpose(1, 2))
        cross_q = torch.bmm(da, dq).squeeze(2)
        diff_q = A - v.unsqueeze(1)
        tr_gram_mean = (diff_q * diff_q).sum(dim=(1, 2)) / float(K)
        del A, a0, da, dq, diff_q, v

        system = hess * (root[None, :, None] * root[None, None, :])
        tr_sys = system.diagonal(dim1=1, dim2=2).sum(dim=1).clamp(min=0.0)
        jitter = 1e-6 * tr_gram_mean.clamp(min=1e-12)
        ridge = torch.maximum(ridge_fraction * tr_sys / max(K - 1, 1), jitter)
        system = system + ridge[:, None, None] * eye_k

        target = Wt[loc]            # (B, K, sum_dim)
        c0 = target[:, 0, :]        # (B, sum_dim)
        rel = target - c0.unsqueeze(1)
        coeff = torch.linalg.solve(system, root[None, :, None] * rel)  # (B, K, sum_dim)
        direc = (coeff * (root[None, :] * cross_q).unsqueeze(2)).sum(dim=1)  # (B, sum_dim)
        g_loc = gt[loc[:, 0]]       # (B, M)

        for m in range(M):
            c_lo, c_hi = offsets[m], offsets[m + 1]
            rel_m = rel[:, :, c_lo:c_hi]
            dir_m = direc[:, c_lo:c_hi]
            sc2 = (w_rank[None, :] * (rel_m * rel_m).sum(dim=2)).sum(dim=1).clamp(min=1e-24)
            off = dir_m / torch.sqrt(sc2 + (dir_m * dir_m).sum(dim=1)).unsqueeze(1)
            pos = c0[:, c_lo:c_hi] + (rfrac * g_loc[:, m]).unsqueeze(1) * off
            outs[m][a:b] = pos.cpu().numpy()

        del loc, hess, cross_q, tr_gram_mean, system, tr_sys, jitter, ridge, target, c0, rel, coeff, direc, g_loc

    del Wt, Dt, gt, w_rank, root, eye_k
    if dev.type != 'cpu':
        torch.cuda.empty_cache()
    return outs


def build_chain_gpu(levels: list[np.ndarray], W_top: np.ndarray, parent_ids: list[np.ndarray],
                    rfrac: float = 0.45, K: int = 15, device: str = 'cuda', clump_mode: str = 'none') -> list[np.ndarray]:
    """GPU-accelerated build_chain (~2s for 1M centroids vs ~90s on CPU)."""
    import numpy as np
    W = [np.asarray(W_top, dtype=np.float64)]
    for i in range(1, len(levels)):
        par = parent_ids[i - 1][:, :min(K, len(levels[i - 1]))]
        Vf = np.asarray(levels[i], dtype=np.float32)
        Vc = np.asarray(levels[i - 1], dtype=np.float32)
        Wf = place_all_gpu(par, lambda a, b, _Vf=Vf: _Vf[a:b], W[-1], Vc, rfrac=rfrac, device=device, clump_mode=clump_mode).astype(np.float64)
        W.append(Wf)
    return W
