"""Shared safety guards, GPU lease, ledger, and reusable chain/placement/room primitives
for the local-surgery map-update campaign (2026-11-23).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[2]))  # this checkout's root

from basemap.recipe import build as _recipe_build, topk as _recipe_topk  # noqa: E402

OUT = Path('/data2/latent-basemap-research/local-surgery-20261123')
S0 = OUT / 's0'
T1 = OUT / 't1'
T2B = OUT / 't2b'
T3 = OUT / 't3'
T2A = OUT / 't2a'

RULER = Path('/data2/latent-basemap-research/ruler-20261109')
M1 = RULER / 'm' / 'hunt-monet'
H2_MODEL = RULER / 'h' / 'h2' / 'monet' / 'fits' / 'monet-n6000000-w2048-d3-s42' / 'model-u650874.pt'
PCA_MODEL = Path('/data2/monet/random-dino-6m/pca768-model.npz')
BL_THUMBS = Path('/data/images/british-library-book-images/thumbs')
BL_SIGLIP = Path('/data/images/british-library-book-images/siglip2-embeddings')
MONET_SIGLIP = Path('/data2/monet/siglip-random-2m/substrate.f32.npy')

PY_OCT = '/data2/latent-basemap-research/ruler-20261109/env/oct/bin/python'
PY_EMEANS = '/data2/latent-basemap-research/ruler-20261109/env/emeans/bin/python'
PY_CUML = '/data/latent-basemap/cuml_py'
PY_HUNT = '/data2/hunt-lab/cluster/venv/bin/python'

MIN_DATA2_FREE_GIB = 150.0
MAX_NEW_GIB = 90.0
GPU_CAP_GIB = 26


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def sha256_file(p: Path | str) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def free_gib(path: str = '/data2') -> float:
    return shutil.disk_usage(path).free / (1024 ** 3)


def check_disk(forecast_gib: float = 0.0, tag: str = ''):
    fg = free_gib('/data2')
    if fg < MIN_DATA2_FREE_GIB:
        raise RuntimeError(f'HARD STOP: /data2 free {fg:.1f} GiB < {MIN_DATA2_FREE_GIB} GiB ({tag})')
    if fg - forecast_gib < MIN_DATA2_FREE_GIB:
        raise RuntimeError(f'HARD STOP: /data2 forecast {fg - forecast_gib:.1f} GiB < {MIN_DATA2_FREE_GIB} GiB ({tag})')
    log(f'disk ok ({tag}): /data2 free={fg:.1f} GiB, forecast_add={forecast_gib:.1f} GiB')
    return fg


def check_kernel():
    try:
        out = subprocess.run(['dmesg'], capture_output=True, text=True, timeout=5)
        if out.returncode == 0:
            for line in out.stdout.splitlines()[-500:]:
                low = line.lower()
                if 'nvidia_uvm' in low or 'soft lockup' in low or 'general protection' in low:
                    raise RuntimeError(f'HARD STOP: kernel alert line: {line}')
    except (FileNotFoundError, PermissionError, subprocess.TimeoutExpired):
        pass


def check_gpu_free_min(min_mib: int = 1024, tag: str = ''):
    out = subprocess.run(
        ['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
        capture_output=True, text=True, check=True,
    )
    free_mib = int(out.stdout.strip().splitlines()[0])
    if free_mib < min_mib:
        raise RuntimeError(f'HARD STOP: GPU free memory {free_mib} MiB < {min_mib} MiB ({tag})')
    return free_mib


def lease(tag: str):
    """Acquire exclusive GPU lease with fail-closed memory wait and 26 GiB torch cap."""
    check_kernel()
    from experiments.ruler_20261109.t2 import lease as t2_lease
    return t2_lease(f'surgery-{tag}')


def log_ledger(kind: str, step: str, wall_s: float, **extra):
    rec = {
        'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'kind': kind,
        'step': step,
        'wall_s': round(float(wall_s), 2),
        'data2_free_gib': round(free_gib('/data2'), 2),
        **extra,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / 'ledger.jsonl', 'a') as f:
        f.write(json.dumps(rec) + '\n')


def load_pca_model() -> tuple[np.ndarray, np.ndarray]:
    m = np.load(PCA_MODEL)
    return np.ascontiguousarray(m['mean'], np.float32), np.ascontiguousarray(m['components'], np.float32)


def apply_frozen_pca(X1536: np.ndarray, mean: np.ndarray | None = None, comps: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Apply MONET's frozen PCA-768 transform (basemap.recipe.build.apply_frozen_pca with this campaign's model)."""
    if mean is None or comps is None:
        mean, comps = load_pca_model()
    return _recipe_build.apply_frozen_pca(X1536, mean, comps)


from basemap.recipe.build import project_net  # noqa: E402,F401  (moved to the package, behaviour unchanged)


def exact_topk_gpu(X_or_fn, n: int, C: np.ndarray, k: int = 15, tag: str = 'topk', chunk: int = 262144, block_q: int = 1024):
    """Exact float32 cosine top-k of n rows against C on GPU (basemap.recipe.topk.exact_topk, device='cuda')."""
    return _recipe_topk.exact_topk(X_or_fn, n, C, k=k, tag=tag, chunk=chunk, block_q=block_q, device='cuda')


def space_rooms(
    centers: np.ndarray,
    radii: np.ndarray,
    scale: float = 1.5,
    gap: float = 1.3,
    fixed_mask: np.ndarray | None = None,
    spring_weight: float = 0.0,
    max_iter: int = 300,
) -> np.ndarray:
    """Warm-started 3D room overlap removal (matching hunt-lab spacing 1.5, gap 1.3).
    Optionally applies a spring pulling fixed_mask rooms back toward their T0 centers.
    """
    pos = np.asarray(centers, np.float64).copy()
    orig = pos.copy()
    rad = np.asarray(radii, np.float64) * scale
    n = len(pos)
    if fixed_mask is None:
        fixed_mask = np.zeros(n, dtype=bool)
    else:
        fixed_mask = np.asarray(fixed_mask, dtype=bool)

    for it in range(max_iter):
        diff = pos[:, None, :] - pos[None, :, :]  # (n, n, 3)
        dist = np.linalg.norm(diff, axis=2)
        min_d = (rad[:, None] + rad[None, :]) * gap
        np.fill_diagonal(dist, np.inf)
        overlap = min_d - dist
        mask = overlap > 0
        if not mask.any():
            break
        # Pairwise push directions
        safe_d = np.where(mask, np.maximum(dist, 1e-9), 1.0)
        safe_ov = np.where(mask, overlap, 0.0)
        unit = np.where(mask[:, :, None], diff / safe_d[:, :, None], 0.0)
        push = safe_ov[:, :, None] * unit
        # Weight push: if spring_weight > 0 and one room is fixed and the other is not,
        # the new/split room absorbs more of the push
        w = np.full((n, n), 0.5, dtype=np.float64)
        if spring_weight > 0:
            # fixed pushes against non-fixed: non-fixed moves more
            f_i = fixed_mask[:, None]
            f_j = fixed_mask[None, :]
            # ratio = 1 / (1 + spring_weight) for fixed vs non-fixed
            alpha = 1.0 / (1.0 + 4.0 * spring_weight)
            w = np.where(f_i & ~f_j, alpha, np.where(~f_i & f_j, 1.0 - alpha, 0.5))
        step = (push * w[:, :, None]).sum(axis=1)
        # Damping for stability
        max_step = np.linalg.norm(step, axis=1)
        cap = np.maximum(rad, 1e-6) * 0.5
        shrink = np.where(max_step > cap, cap / np.maximum(max_step, 1e-12), 1.0)
        pos += step * shrink[:, None]
        if spring_weight > 0 and fixed_mask.any():
            pos[fixed_mask] += spring_weight * 0.25 * (orig[fixed_mask] - pos[fixed_mask])
    return pos
