"""Core local-surgery algorithms, room cutting, spacing, and 5-part scorecard evaluation.

Reuses existing latent-basemap primitives (env/emeans, j1.step_place, t3.place_all,
basemap.coarse.models, ood_confidence logic) and hunt-lab frame rules.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.cluster import KMeans

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[2]))  # this checkout's root
from experiments.local_surgery_20261123.common import (
    OUT,
    PY_CUML,
    PY_EMEANS,
    check_disk,
    check_gpu_free_min,
    exact_topk_gpu,
    lease,
    log,
    log_ledger,
    project_net,
    space_rooms,
)

from basemap.recipe import KS, place as _recipe_place, score as _recipe_score, topk as _recipe_topk  # noqa: E402


# ------------------------------------------------------------------ e-means via env/emeans subprocess
def run_emeans_subproc(
    vec_spec: dict[str, Any],
    k: int,
    out_path: Path,
    seed: int = 0,
    epochs: int = 3,
    tag: str = 'emeans',
) -> np.ndarray:
    """Run spherical e-means in env/emeans under the exclusive GPU lease.
    vec_spec supports:
      {'mode': 'npy', 'path': str, 'indices_path': str | None}
      {'mode': 'concat', 'items': [{'path': str, 'indices_path': str | None}, ...]}
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        return np.load(out_path)

    spec_path = out_path.with_suffix('.spec.json')
    spec_path.write_text(json.dumps({
        'vec_spec': vec_spec,
        'k': int(k),
        'out_path': str(out_path),
        'seed': int(seed),
        'epochs': int(epochs),
        'tag': tag,
    }, indent=1))

    worker = Path(__file__).resolve().parent / '_emeans_worker.py'
    t0 = time.monotonic()
    cmd = [PY_EMEANS, '-u', str(worker), str(spec_path)]
    res = subprocess.run(cmd, check=True)
    wall = time.monotonic() - t0
    log_ledger('gpu', f'emeans-{tag}', wall, k=k, epochs=epochs, seed=seed)
    return np.load(out_path)


def run_cuml_umap_subproc(V_path: Path, out_path: Path, seed: int = 0, n_neighbors: int = 15, tag: str = 'umap') -> np.ndarray:
    """Run fresh cuML 3D UMAP in /data/latent-basemap/cuml_py under the exclusive GPU lease."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        return np.load(out_path)

    worker = Path(__file__).resolve().parent / '_cuml_worker.py'
    t0 = time.monotonic()
    subprocess.run([PY_CUML, '-u', str(worker), str(V_path), str(out_path), str(seed), str(n_neighbors), tag], check=True)
    wall = time.monotonic() - t0
    log_ledger('gpu', f'cuml-umap-{tag}-s{seed}', wall, seed=seed, n_neighbors=n_neighbors)
    return np.load(out_path)


# ------------------------------------------------------------------ chain & row placement
from basemap.recipe.place import chain_step  # noqa: E402,F401  (moved to basemap/recipe/place.py)


def place_rows_ms10(I15: np.ndarray, get_vec_fn, W: np.ndarray, V: np.ndarray, threads: int = 12) -> np.ndarray:
    """basemap.recipe.place.place_rows; also sets t3.THREADS as the original did."""
    from experiments.ruler_20261109 import t3
    t3.THREADS = threads
    return _recipe_place.place_rows(I15, get_vec_fn, W, V, threads=threads)


def compute_lab_frame(R: np.ndarray) -> tuple[np.ndarray, dict]:
    sys.path.insert(0, '/home/enjalot/code/latent-hunt-lab/pipeline/scale')
    from common import compute_frame, to_unit
    fr = compute_frame(R)
    U = to_unit(R, fr)
    return np.asarray(U, np.float32), fr


def apply_lab_frame(R: np.ndarray, fr: dict) -> np.ndarray:
    sys.path.insert(0, '/home/enjalot/code/latent-hunt-lab/pipeline/scale')
    from common import to_unit
    return np.asarray(to_unit(R, fr), np.float32)


# ------------------------------------------------------------------ OOD novelty & overload
def compute_centroid_radii_gpu(C: np.ndarray, k: int = 15, tag: str = 'cradii') -> np.ndarray:
    """basemap.recipe.topk.centroid_radii on the GPU, under the lease."""
    g = lease(tag)
    try:
        return _recipe_topk.centroid_radii(C, k=k, device='cuda')
    finally:
        g.release()


from basemap.recipe.update import compute_ood_ratio  # noqa: E402,F401
from basemap.recipe.rooms import cut_rooms_kmeans, push_outside_spheres, room_stats, stability_metrics  # noqa: E402,F401


# ------------------------------------------------------------------ Exact GPU Truth & Wider Score
def compute_truth_gpu(X_reader, n_total: int, q_pos: np.ndarray, q_vecs: np.ndarray, tag: str = 'truth') -> tuple[np.ndarray, np.ndarray]:
    """basemap.recipe.score.compute_truth on the GPU, under the lease, with a ledger line."""
    g = lease(f'truth-{tag}')
    t0 = time.monotonic()
    try:
        top_ids, top_thr = _recipe_score.compute_truth(X_reader, n_total, q_pos, q_vecs, device='cuda')
        wall = time.monotonic() - t0
    finally:
        g.release()
    log_ledger('gpu', f'truth-{tag}', wall, n_total=n_total, nq=len(q_pos), ntop=max(15, n_total // 1000))
    return top_ids, top_thr


def score_map_gpu(
    coords3d: np.ndarray,
    q_pos: np.ndarray,
    true_top: np.ndarray,
    tag: str = 'score',
) -> dict[str, np.ndarray]:
    """basemap.recipe.score.score_map on the GPU, under the lease, with a ledger line."""
    g = lease(f'score-{tag}')
    t0 = time.monotonic()
    try:
        res = _recipe_score.score_map(coords3d, q_pos, true_top, device='cuda')
        wall = time.monotonic() - t0
    finally:
        g.release()
    log_ledger('gpu', f'score-{tag}', wall, n=len(coords3d), nq=len(q_pos))
    return res


def voxel_purity_512(coords_unit: np.ndarray, room_labels: np.ndarray, sample_n: int = 2_000_000, seed: int = 0) -> float:
    """512^3 voxel purity on [0,1]^3 lab-framed coordinates (matching hunt-lab's 512^3 purity check)."""
    n = len(coords_unit)
    if n > sample_n:
        idx = np.random.default_rng(seed).choice(n, sample_n, replace=False)
        pts = coords_unit[idx]
        lab = room_labels[idx]
    else:
        pts = coords_unit
        lab = room_labels
    G = 512
    v = np.clip((pts * G).astype(np.int64), 0, G - 1)
    vid = v[:, 0] * (G * G) + v[:, 1] * G + v[:, 2]
    # Pack (vid, lab) -> count occurrences -> sum max per vid / len(vid)
    order = np.lexsort((lab, vid))
    vid_s = vid[order]
    lab_s = lab[order]
    # Find boundaries of (vid, lab) runs
    chg = np.empty(len(vid_s), dtype=bool)
    chg[0] = True
    chg[1:] = (vid_s[1:] != vid_s[:-1]) | (lab_s[1:] != lab_s[:-1])
    starts = np.flatnonzero(chg)
    run_len = np.diff(np.append(starts, len(vid_s)))
    run_vid = vid_s[starts]
    # For each unique vid, take max run_len
    vchg = np.empty(len(run_vid), dtype=bool)
    vchg[0] = True
    vchg[1:] = run_vid[1:] != run_vid[:-1]
    vstarts = np.flatnonzero(vchg)
    max_per_v = np.maximum.reduceat(run_len, vstarts)
    return float(max_per_v.sum() / len(vid_s))


def summarize_scores_by_group(
    sc: dict[str, np.ndarray],
    q_group: np.ndarray,
    group_names: dict[int, str],
    labels: np.ndarray | None = None,
    q_pos: np.ndarray | None = None,
) -> dict[str, dict[str, float]]:
    out = {}
    for gid, gname in group_names.items():
        m = q_group == gid
        if not m.any():
            continue
        r = {
            'n_queries': int(m.sum()),
            **{f'wide{k}': round(100.0 * float(sc['wide'][m, i].mean()), 2) for i, k in enumerate(KS)},
            'B15': round(100.0 * float(sc['b15'][m].mean()), 2),
            'R01': round(100.0 * float(sc['r01'][m].mean()), 2),
            'far_gt30_share': round(100.0 * float((sc['far_dist'][m] > 30.0).mean()), 4),
            'far_p95': round(float(np.percentile(sc['far_dist'][m], 95)), 3),
        }
        if labels is not None and q_pos is not None:
            ql = labels[q_pos[m]]
            nl = labels[sc['top15'][m]]
            valid = ql >= 0
            if valid.any():
                r['purity15'] = round(100.0 * float((nl[valid] == ql[valid, None]).mean()), 2)
        out[gname] = r
    return out
