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

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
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

KS = (15, 100, 400, 2000, 10000)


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
def chain_step(Vf: np.ndarray, Vc: np.ndarray, Wc: np.ndarray, par: np.ndarray, rfrac: float = 0.45, K: int = 15) -> np.ndarray:
    from experiments.ruler_20261109 import j1
    K_eff = min(K, len(Vc), par.shape[1])
    return j1.step_place(np.asarray(Vf, np.float32), np.asarray(Vc, np.float32), np.asarray(Wc, np.float64), par[:, :K_eff], rfrac, K_eff)


def place_rows_ms10(I15: np.ndarray, get_vec_fn, W: np.ndarray, V: np.ndarray, threads: int = 12) -> np.ndarray:
    from experiments.ruler_20261109 import t3
    t3.THREADS = threads
    res = t3.place_all(I15, get_vec_fn, np.asarray(W, np.float64), np.asarray(V, np.float32), {})
    return np.asarray(res, np.float32)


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
    """For each centroid in C (unit vectors), compute its mean Euclidean distance to its k nearest
    OTHER centroids in C (matching ood_confidence.py: d = sqrt(max(2 - 2*cos, 0)))."""
    g = lease(tag)
    try:
        ids, sims = exact_topk_gpu(C, len(C), C, k=k + 1, tag=tag)
    finally:
        g.release()
    # Drop self (col 0 when self is top-1)
    n = len(C)
    self_mask = ids[:, 0] == np.arange(n, dtype=np.int32)
    s_other = np.where(self_mask[:, None], sims[:, 1:k + 1], sims[:, :k])
    dists = np.sqrt(np.maximum(2.0 - 2.0 * s_other.astype(np.float64), 0.0))
    return dists.mean(axis=1).astype(np.float32)


def compute_ood_ratio(S15: np.ndarray, I15: np.ndarray, centroid_radii: np.ndarray) -> np.ndarray:
    """Signal A from ood_confidence.py: mean Euclidean dist to 15 nearest T0 centroids
    divided by mean local centroid radius of those 15 centroids."""
    dists = np.sqrt(np.maximum(2.0 - 2.0 * S15.astype(np.float64), 0.0))
    q_mean = dists.mean(axis=1)
    loc_scale = centroid_radii[I15].astype(np.float64).mean(axis=1)
    return (q_mean / np.maximum(loc_scale, 1e-9)).astype(np.float32)


# ------------------------------------------------------------------ Rooms (Voronoi / balanced 3D k-means)
def cut_rooms_kmeans(node_pos: np.ndarray, node_mass: np.ndarray, k_rooms: int, seed: int = 0, init_centers: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Mass-weighted 3D k-means over placement centroids -> (node_room_id, room_centers)."""
    pos = np.asarray(node_pos, np.float64)
    w = np.maximum(np.asarray(node_mass, np.float64), 1e-6)
    k = min(int(k_rooms), int((node_mass > 0).sum()))
    if k <= 1:
        lab = np.zeros(len(pos), dtype=np.int32)
        cen = (pos * w[:, None]).sum(axis=0, keepdims=True) / w.sum()
        return lab, cen
    if init_centers is not None:
        km = KMeans(n_clusters=len(init_centers), init=np.asarray(init_centers, np.float64), n_init=1, random_state=seed, max_iter=100)
    else:
        km = KMeans(n_clusters=k, init='k-means++', n_init=2, random_state=seed, max_iter=100)
    lab = km.fit_predict(pos, sample_weight=w).astype(np.int32)
    return lab, km.cluster_centers_.astype(np.float64)


def room_stats(node_pos: np.ndarray, node_mass: np.ndarray, node_room: np.ndarray, n_rooms: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-room (mass, center, radius) where radius = 90th-percentile distance of member centroids to center
    (or RMS*1.5 fallback for small rooms)."""
    pos = np.asarray(node_pos, np.float64)
    mass = np.asarray(node_mass, np.float64)
    rmass = np.bincount(node_room, weights=mass, minlength=n_rooms).astype(np.float64)
    centers = np.zeros((n_rooms, 3), dtype=np.float64)
    for j in range(3):
        centers[:, j] = np.bincount(node_room, weights=pos[:, j] * mass, minlength=n_rooms)
    nz = rmass > 0
    centers[nz] /= rmass[nz, None]

    # Per-room radius: weighted RMS distance * 1.5 (fast, vectorized, stable for bounding sphere push & spacing)
    d2 = np.sum((pos - centers[node_room]) ** 2, axis=1)
    var = np.bincount(node_room, weights=d2 * mass, minlength=n_rooms)
    radii = np.zeros(n_rooms, dtype=np.float64)
    radii[nz] = np.sqrt(np.maximum(var[nz] / rmass[nz], 1e-12)) * 1.5
    # Floor tiny/single-centroid rooms to median/4
    med_r = float(np.median(radii[nz])) if nz.any() else 0.5
    radii = np.maximum(radii, med_r * 0.25)
    return rmass, centers, radii


def push_outside_spheres(points: np.ndarray, centers: np.ndarray, radii: np.ndarray, margin: float = 1.2, max_iter: int = 25) -> tuple[np.ndarray, int]:
    """Push any point landing inside an existing room's bounding sphere radially outward to margin * radius."""
    pts = np.asarray(points, np.float64).copy()
    cen = np.asarray(centers, np.float64)
    rad = np.asarray(radii, np.float64)
    tree = cKDTree(cen)
    max_r = float(rad.max()) * margin
    pushed_any = np.zeros(len(pts), dtype=bool)
    for _ in range(max_iter):
        moved = False
        # Query nearest 8 rooms (fast and covers overlapping spheres)
        k_q = min(8, len(cen))
        dists, idxs = tree.query(pts, k=k_q)
        if k_q == 1:
            dists, idxs = dists[:, None], idxs[:, None]
        for i in range(len(pts)):
            for j in range(k_q):
                r_id = idxs[i, j]
                r_lim = rad[r_id] * margin
                d = dists[i, j]
                if d < rad[r_id]:
                    vec = pts[i] - cen[r_id]
                    norm = float(np.linalg.norm(vec))
                    if norm < 1e-9:
                        # Deterministic fallback direction from index
                        ang = (i * 2.3999632) % (2 * np.pi)
                        vec = np.array([np.cos(ang), np.sin(ang), 0.3], dtype=np.float64)
                        norm = float(np.linalg.norm(vec))
                    pts[i] = cen[r_id] + vec * (r_lim / norm)
                    pushed_any[i] = True
                    moved = True
                    break
        if not moved:
            break
    return pts, int(pushed_any.sum())


# ------------------------------------------------------------------ Exact GPU Truth & Wider Score
def compute_truth_gpu(X_reader, n_total: int, q_pos: np.ndarray, q_vecs: np.ndarray, tag: str = 'truth') -> tuple[np.ndarray, np.ndarray]:
    """Exact top 0.1% (and exact top-15 prefix) for each query over all n_total rows (own row excluded)."""
    import torch
    nq = len(q_pos)
    ntop = max(15, n_total // 1000)
    g = lease(f'truth-{tag}')
    t0 = time.monotonic()
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        Qt = torch.from_numpy(np.ascontiguousarray(q_vecs, np.float32)).cuda()
        qp = torch.from_numpy(np.asarray(q_pos, np.int64)).cuda()
        tv = torch.full((nq, ntop), -9.0, device='cuda', dtype=torch.float32)
        ti = torch.zeros((nq, ntop), device='cuda', dtype=torch.int32)
        CH = 1 << 19  # 524,288 rows per chunk
        for a in range(0, n_total, CH):
            b = min(n_total, a + CH)
            x = torch.from_numpy(np.ascontiguousarray(X_reader(a, b), np.float32)).cuda()
            ids = torch.arange(a, b, device='cuda', dtype=torch.int32)
            for q0 in range(0, nq, 256):
                q1 = min(nq, q0 + 256)
                s = Qt[q0:q1] @ x.T
                me = qp[q0:q1] - a
                ok = (me >= 0) & (me < (b - a))
                if ok.any():
                    s[torch.nonzero(ok)[:, 0], me[ok]] = -9.0
                v, i = torch.topk(torch.cat([tv[q0:q1], s], dim=1), ntop, dim=1)
                del s
                old = torch.gather(ti[q0:q1], 1, i.clamp(max=ntop - 1))
                new = ids[(i - ntop).clamp(min=0)]
                ti[q0:q1] = torch.where(i < ntop, old, new)
                tv[q0:q1] = v
                del v, i, old, new
            del x
        top_ids = ti.cpu().numpy()
        top_thr = tv[:, -1].cpu().numpy()
        del Qt, qp, tv, ti
        torch.cuda.empty_cache()
        wall = time.monotonic() - t0
    finally:
        g.release()
    log_ledger('gpu', f'truth-{tag}', wall, n_total=n_total, nq=nq, ntop=ntop)
    return top_ids, top_thr


def score_map_gpu(
    coords3d: np.ndarray,
    q_pos: np.ndarray,
    true_top: np.ndarray,
    tag: str = 'score',
) -> dict[str, np.ndarray]:
    """Exact GPU map neighbor scoring for every query (own row excluded):
    returns per-query arrays: wide (nq, 5) for KS=(15,100,400,2000,10000), b15 (nq,), r01 (nq,),
    top15 (nq, 15), far_dist (nq,) = distance from query's map position to median map position of its 15 true neighbors.
    """
    import torch
    n = len(coords3d)
    nq = len(q_pos)
    K = max(true_top.shape[1], max(KS))
    g = lease(f'score-{tag}')
    t0 = time.monotonic()
    try:
        R = torch.from_numpy(np.ascontiguousarray(coords3d, np.float32)).cuda()
        qp_t = torch.from_numpy(np.asarray(q_pos, np.int64)).cuda()
        Q = R[qp_t].clone()
        wide = np.zeros((nq, len(KS)), dtype=np.float32)
        b15 = np.zeros(nq, dtype=np.float32)
        r01 = np.zeros(nq, dtype=np.float32)
        top15 = np.zeros((nq, 15), dtype=np.int32)
        ntop = true_top.shape[1]
        CH = 1 << 20
        for q0 in range(0, nq, 256):
            q1 = min(nq, q0 + 256)
            qb = Q[q0:q1]
            bd = torch.full((len(qb), K), float('inf'), device='cuda', dtype=torch.float32)
            bi = torch.zeros((len(qb), K), device='cuda', dtype=torch.int32)
            me = qp_t[q0:q1]
            for a in range(0, n, CH):
                r = R[a:a + CH]
                d = (qb[:, 0, None] - r[None, :, 0]) ** 2
                d += (qb[:, 1, None] - r[None, :, 1]) ** 2
                d += (qb[:, 2, None] - r[None, :, 2]) ** 2
                j = me - a
                ok = (j >= 0) & (j < len(r))
                if ok.any():
                    d[torch.nonzero(ok)[:, 0], j[ok]] = float('inf')
                v, i = torch.topk(torch.cat([bd, d], dim=1), K, dim=1, largest=False)
                del d
                old = torch.gather(bi, 1, i.clamp(max=K - 1))
                new = (i - K).clamp(min=0).to(torch.int32) + a
                bi = torch.where(i < K, old, new)
                bd = v
                del v, i, old, new
            tb = torch.from_numpy(np.asarray(true_top[q0:q1], np.int32)).cuda()
            for j in range(len(qb)):
                hit = torch.isin(bi[j], tb[j])
                c = torch.cumsum(hit.float(), dim=0)
                wide[q0 + j] = [float(c[k - 1]) / k for k in KS]
                r01[q0 + j] = float(c[ntop - 1]) / ntop
                b15[q0 + j] = float(torch.isin(bi[j, :15], tb[j, :15]).float().mean())
            top15[q0:q1] = bi[:, :15].cpu().numpy()
        del R, Q, qp_t
        torch.cuda.empty_cache()
        wall = time.monotonic() - t0
    finally:
        g.release()
    log_ledger('gpu', f'score-{tag}', wall, n=n, nq=nq)

    # Compute distance of each query from the median map position of its 15 true high-D neighbors
    q_coords = coords3d[q_pos]
    t15_coords = coords3d[true_top[:, :15]]  # (nq, 15, 3)
    med_nb = np.median(t15_coords, axis=1)
    far_dist = np.linalg.norm(q_coords - med_nb, axis=1).astype(np.float32)

    return {'wide': wide, 'b15': b15, 'r01': r01, 'top15': top15, 'far_dist': far_dist}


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


def stability_metrics(
    pos_t0_before: np.ndarray,
    pos_t0_after: np.ndarray,
    rooms_t0_spaced: np.ndarray,
    rooms_t0_radii: np.ndarray,
    rooms_after_spaced: np.ndarray,
    untouched_ids: np.ndarray,
    align_procrustes: bool = False,
) -> dict[str, float]:
    """Compute Stability scorecard:
    - t0_unmoved_share: exact fraction of T0 rows with displacement == 0 (or < 1e-6)
    - untouched_room_disp_med_radii / p95_radii: displacement of untouched rooms in room radii
    - room_dist_spearman: Spearman rank correlation of pairwise distances among untouched old rooms
    - room_nn5_kept: share of each untouched room's 5 nearest untouched rooms kept
    """
    diff_rows = np.linalg.norm(pos_t0_before - pos_t0_after, axis=1)
    unmoved = float((diff_rows < 1e-6).mean())

    A = np.asarray(rooms_t0_spaced[untouched_ids], np.float64)
    B = np.asarray(rooms_after_spaced[untouched_ids], np.float64)
    R = np.maximum(np.asarray(rooms_t0_radii[untouched_ids], np.float64), 1e-6)

    if align_procrustes and len(A) >= 4:
        # Umeyama alignment B -> A for unanchored comparison (reported alongside raw)
        ma, mb = A.mean(0), B.mean(0)
        Ac, Bc = A - ma, B - mb
        U, S, Vt = np.linalg.svd(Ac.T @ Bc / len(A))
        Rot = U @ Vt
        scale = float(S.sum() / max((Bc ** 2).sum() / len(A), 1e-12))
        B_eval = scale * (Bc @ Rot.T) + ma
    else:
        B_eval = B

    disp_r = np.linalg.norm(B_eval - A, axis=1) / R
    # Pairwise distance rank correlation (sample up to 250 rooms if > 250 -> 31k pairs)
    rng = np.random.default_rng(0)
    m = len(A)
    sub = np.arange(m) if m <= 300 else np.sort(rng.choice(m, 300, replace=False))
    da = np.linalg.norm(A[sub, None, :] - A[None, sub, :], axis=2)
    db = np.linalg.norm(B[sub, None, :] - B[None, sub, :], axis=2)
    iu = np.triu_indices(len(sub), k=1)
    rho = float(spearmanr(da[iu], db[iu]).statistic) if len(iu[0]) > 2 else 1.0

    # 5-NN preservation among untouched rooms
    k_nn = min(6, m)
    if k_nn >= 2:
        _, ia = cKDTree(A).query(A, k=k_nn)
        _, ib = cKDTree(B).query(B, k=k_nn)
        nn5 = float(np.mean([len(set(a[1:]) & set(b[1:])) / (k_nn - 1) for a, b in zip(ia, ib)]))
    else:
        nn5 = 1.0

    return {
        't0_unmoved_share': round(unmoved, 5),
        't0_row_disp_p50': round(float(np.median(diff_rows)), 5),
        't0_row_disp_p95': round(float(np.percentile(diff_rows, 95)), 5),
        'untouched_rooms': int(len(untouched_ids)),
        'room_disp_med_radii': round(float(np.median(disp_r)), 4),
        'room_disp_p95_radii': round(float(np.percentile(disp_r, 95)), 4),
        'room_dist_spearman': round(rho, 5),
        'room_nn5_kept': round(nn5, 4),
    }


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
