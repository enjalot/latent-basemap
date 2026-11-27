"""Rooms: cutting centroids into rooms, room spheres, pushing, spacing, balancing, stability.

A room is a set of finest-level centroids (and the rows assigned to them). The functions here are the
ones the update step uses for the rooms of arriving data and for keeping existing rooms in place.
The cut of the base world's rooms (containers, then rooms inside each) is not in this repository; see
the README section "What is not in this repository".
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.cluster import KMeans

def cut_rooms_kmeans(node_pos: np.ndarray, node_mass: np.ndarray, k_rooms: int, seed: int = 0, init_centers: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Cut centroids into rooms by mass-weighted 3D k-means on their map positions.

    node_pos: ``(m, 3)`` centroid positions. node_mass: ``(m,)`` rows per centroid. k_rooms: number of
    rooms asked for (capped at the number of centroids with mass). init_centers: optional ``(k, 3)``
    start centers (one run from them) instead of k-means++ with two restarts.
    Returns ``(node_room int32 (m,), room_centers float64 (k, 3))``. scikit-learn ``KMeans``, 100
    iterations, ``random_state=seed``; deterministic for a fixed seed and thread count.
    The update step calls it on the new centroids of one arrival with
    ``k_rooms = max(4, round(new rows / target_room_size))``.

    Moved from experiments/local_surgery_20261123/surgery_core.py (latent-labs research/campaigns/local-surgery-20261123/report.md).
    """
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
    """Per-room mass, center and radius from centroid positions and masses.

    node_pos ``(m, 3)``, node_mass ``(m,)``, node_room ``(m,)`` int room of each centroid, n_rooms.
    Returns ``(mass (n_rooms,), centers (n_rooms, 3), radii (n_rooms,))``, float64. Center = mass-weighted
    mean position; radius = 1.5 x the mass-weighted RMS distance of the room's centroids to its center,
    floored at a quarter of the median radius of non-empty rooms. These spheres are the obstacles new
    anchors are pushed out of and the bodies the spacing step separates.

    Moved from experiments/local_surgery_20261123/surgery_core.py (latent-labs research/campaigns/local-surgery-20261123/report.md).
    """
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
    """Move points that fall inside an existing room's sphere out to ``margin`` radii from its center.

    points ``(p, 3)``; centers ``(r, 3)`` and radii ``(r,)`` of the existing rooms. Each pass checks a
    point against its 8 nearest room centers and pushes it radially out of the first sphere it is
    inside; passes repeat (at most ``max_iter``) until no point moves. A point exactly at a center
    takes a direction derived from its index.
    Returns ``(points float64 (p, 3), number of points that were pushed)``.
    In round 1 this cut the share of British Library rows inside existing rooms' spheres from 80.5% to
    14.2% and of RxRx3-core rows from 90.4% to 0.02%; it does not move far-novel material to the rim.

    Moved from experiments/local_surgery_20261123/surgery_core.py (latent-labs research/campaigns/local-surgery-20261123/report.md, question 5).
    """
    pts = np.asarray(points, np.float64).copy()
    cen = np.asarray(centers, np.float64)
    rad = np.asarray(radii, np.float64)
    if len(pts) == 0 or len(cen) == 0:
        return pts, 0
    tree = cKDTree(cen)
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


def space_rooms_numpy(
    init_centers: np.ndarray,
    radii: np.ndarray,
    scale: float = 1.5,
    gap: float = 1.3,
    fixed_mask: np.ndarray | None = None,
    spring_weight: float = 1.0,
    home_targets: np.ndarray | None = None,
    hard_pin: bool = False,
    max_iter: int = 300,
) -> np.ndarray:
    """Remove overlaps between room spheres with a spring that holds existing rooms at home (numpy).

    init_centers ``(r, 3)`` start centers; radii ``(r,)``. Two spheres overlap when their centers are
    closer than ``gap x scale x (r_i + r_j)`` (frozen: scale 1.5, gap 1.3). Each iteration every
    overlapping pair is pushed apart by its overlap; a room in ``fixed_mask`` takes
    ``1 / (1 + 4 x spring_weight)`` of a push against a room outside it, steps are capped at half
    the scaled radius, and rooms in ``fixed_mask`` are then pulled a quarter of ``spring_weight``
    of the way back to ``home_targets`` (their own start when ``home_targets`` is None). Stops when no
    pair overlaps or after ``max_iter`` iterations. ``hard_pin`` freezes ``fixed_mask`` rooms entirely.
    Returns float64 ``(r, 3)``. Memory and time are quadratic in the number of rooms.
    The frozen recipe uses ``home_targets`` = each original room's spaced center before any update
    (``room_spacing_spring = home``), which cut 24-round room creep from 5.80 to 0.03 radii.

    Moved from experiments/local_surgery_20261123/r2_b2_creep_24r.py (``space_rooms_r2``;
    latent-labs research/campaigns/local-surgery-20261123/r2-b2-learning.md).
    """
    pos = np.asarray(init_centers, np.float64).copy()
    orig = np.asarray(home_targets, np.float64).copy() if home_targets is not None else pos.copy()
    rad = np.asarray(radii, np.float64) * scale
    n = len(pos)
    fm = np.zeros(n, dtype=bool) if fixed_mask is None else np.asarray(fixed_mask, dtype=bool)
    f_i = fm[:, None]
    f_j = fm[None, :]

    for _ in range(max_iter):
        diff = pos[:, None, :] - pos[None, :, :]
        dist = np.linalg.norm(diff, axis=2)
        min_d = (rad[:, None] + rad[None, :]) * gap
        np.fill_diagonal(dist, np.inf)
        overlap = min_d - dist
        if hard_pin:
            # Ignore fixed-vs-fixed pairs so solver terminates once all movable rooms clear overlap
            movable_pair = (~f_i) | (~f_j)
            mask = (overlap > 0) & movable_pair
        else:
            mask = overlap > 0
        if not mask.any():
            break
        safe_d = np.where(mask, np.maximum(dist, 1e-9), 1.0)
        safe_ov = np.where(mask, overlap, 0.0)
        unit = np.where(mask[:, :, None], diff / safe_d[:, :, None], 0.0)
        push = safe_ov[:, :, None] * unit

        if hard_pin:
            # Fixed rooms absorb 0.0; non-fixed against fixed absorbs 1.0; non-fixed vs non-fixed splits 0.5/0.5
            w = np.where(f_i, 0.0, np.where(f_j, 1.0, 0.5))
        elif spring_weight > 0:
            alpha = 1.0 / (1.0 + 4.0 * spring_weight)
            w = np.where(f_i & ~f_j, alpha, np.where(~f_i & f_j, 1.0 - alpha, 0.5))
        else:
            w = np.full((n, n), 0.5, dtype=np.float64)

        step = (push * w[:, :, None]).sum(axis=1)
        if hard_pin:
            step[fm] = 0.0
        max_step = np.linalg.norm(step, axis=1)
        cap = np.maximum(rad, 1e-6) * 0.5
        shrink = np.where(max_step > cap, cap / np.maximum(max_step, 1e-12), 1.0)
        pos += step * shrink[:, None]
        if (not hard_pin) and spring_weight > 0 and fm.any():
            pos[fm] += spring_weight * 0.25 * (orig[fm] - pos[fm])
    return pos


def space_rooms(
    init_centers: np.ndarray,
    radii: np.ndarray,
    scale: float = 1.5,
    gap: float = 1.3,
    fixed_mask: np.ndarray | None = None,
    spring_weight: float = 1.0,
    home_targets: np.ndarray | None = None,
    max_iter: int = 300,
    device: str = 'cuda',
) -> np.ndarray:
    """``space_rooms_numpy`` without ``hard_pin``, in float64 torch on ``device``.

    Same arguments and result. This is the version the final sequence runs called (on CUDA); on CPU it
    gives the same algorithm with torch arithmetic.

    Moved from experiments/local_surgery_20261123/r3_c4_whole_recipe.py (``space_rooms_gpu``;
    latent-labs research/campaigns/local-surgery-20261123/r4-report.md).
    """
    import torch
    device = torch.device(device)
    pos = torch.from_numpy(np.asarray(init_centers, np.float64)).to(device)
    orig = torch.from_numpy(np.asarray(home_targets if home_targets is not None else init_centers, np.float64)).to(device)
    rad = torch.from_numpy(np.asarray(radii, np.float64) * scale).to(device)
    n = pos.shape[0]
    fm = torch.zeros(n, dtype=torch.bool, device=device) if fixed_mask is None else torch.from_numpy(np.asarray(fixed_mask, bool)).to(device)
    f_i = fm[:, None]
    f_j = fm[None, :]
    min_d = (rad[:, None] + rad[None, :]) * gap
    cap = torch.clamp(rad, min=1e-6) * 0.5
    if spring_weight > 0:
        alpha = 1.0 / (1.0 + 4.0 * spring_weight)
        w = torch.where(f_i & ~f_j, alpha, torch.where(~f_i & f_j, 1.0 - alpha, 0.5))
    else:
        w = torch.full((n, n), 0.5, dtype=torch.float64, device=device)
    diag_idx = torch.arange(n, device=device)

    for _ in range(max_iter):
        diff = pos[:, None, :] - pos[None, :, :]
        dist = torch.linalg.norm(diff, dim=2)
        dist[diag_idx, diag_idx] = float('inf')
        overlap = min_d - dist
        mask = overlap > 0
        if not bool(mask.any().item()):
            break
        safe_d = torch.where(mask, torch.clamp(dist, min=1e-9), 1.0)
        safe_ov = torch.where(mask, overlap, 0.0)
        scale_ij = (safe_ov / safe_d) * w
        step = (diff * scale_ij[:, :, None]).sum(dim=1)
        max_step = torch.linalg.norm(step, dim=1)
        shrink = torch.where(max_step > cap, cap / torch.clamp(max_step, min=1e-12), 1.0)
        pos = pos + step * shrink[:, None]
        if spring_weight > 0 and bool(fm.any().item()):
            pos[fm] = pos[fm] + spring_weight * 0.25 * (orig[fm] - pos[fm])
    out = pos.cpu().numpy()
    del pos, orig, rad, fm, min_d, w
    if device.type != 'cpu':
        torch.cuda.empty_cache()
    return out


def balance_new_rooms(
    lab: np.ndarray,
    node_pos: np.ndarray,
    node_mass: np.ndarray,
    dwarf_min: int,
    giant_max: int,
    giant_part: int,
    seed: int = 0,
    max_rounds: int = 4,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Balance the sizes of one arrival's new rooms; existing rooms are never merged or split.

    lab: ``(m,)`` room label of each new centroid of the arrival. node_pos ``(m, 3)``, node_mass ``(m,)``.
    dwarf_min / giant_max / giant_part: rows (2,839 / 23,060 / 13,836 in the frozen settings, taken
    from the base world's sizes: 0.3 x mean, 2.5 x median and 1.5 x median of its rooms).
      1. Total mass under ``dwarf_min`` or one live centroid: a single room.
      2. Rooms over ``giant_max`` are split by ``cut_rooms_kmeans`` into
         ``max(2, ceil(size / giant_part))`` parts; a split is kept only if at least two parts reach
         ``dwarf_min``.
      3. Rooms under ``dwarf_min`` are merged, smallest first, into the nearest room of the same
         arrival on the map (a room at or above ``dwarf_min`` when one exists).
      4. Steps 2 and 3 repeat up to ``max_rounds``; a last merge pass ends it.
    Returns ``(labels int32 (m,) renumbered from 0, info dict)`` with raw and final room counts, splits,
    merges and final min / median / max size.
    The result is for display rooms only: the frozen settings keep the spheres used for pushing and
    spacing on the unbalanced k-means rooms (``new_room_balance_decoupled_from_obs_spheres``), because
    feeding balanced rooms back moved later arrivals' scores by up to 0.40 points.

    Moved from experiments/local_surgery_20261123/r5_sequence_balanced.py (latent-labs research/campaigns/local-surgery-20261123/r5-interiors-learning.md).
    """
    pos = np.asarray(node_pos, dtype=np.float64)
    w = np.asarray(node_mass, dtype=np.float64)
    lab = np.unique(lab, return_inverse=True)[1].astype(np.int32)
    raw_k = int(lab.max()) + 1 if len(lab) else 0
    total_mass = float(w.sum())

    if len(lab) == 0:
        return lab, {'raw_k': 0, 'final_k': 0, 'giants_split': 0, 'dwarfs_merged': 0}
    if total_mass < dwarf_min or int((w > 0).sum()) <= 1:
        return np.zeros(len(lab), dtype=np.int32), {
            'raw_k': raw_k,
            'final_k': 1,
            'giants_split': 0,
            'dwarfs_merged': max(0, raw_k - 1),
            'below_single_room_threshold': bool(total_mass < dwarf_min),
        }

    total_splits = 0
    total_merges = 0

    def _room_centers(cur_lab: np.ndarray, k_c: int, sz: np.ndarray) -> np.ndarray:
        cen = np.zeros((k_c, 3), dtype=np.float64)
        for j in range(3):
            cen[:, j] = np.bincount(cur_lab, weights=pos[:, j] * w, minlength=k_c)
        return cen / np.maximum(sz, 1e-9)[:, None]

    def _merge_dwarfs(cur_lab: np.ndarray) -> tuple[np.ndarray, int]:
        cur = np.unique(cur_lab, return_inverse=True)[1].astype(np.int32)
        merges_here = 0
        while True:
            k_c = int(cur.max()) + 1
            if k_c <= 1:
                break
            sz = np.bincount(cur, weights=w, minlength=k_c)
            dwarfs = np.flatnonzero(sz < dwarf_min)
            if len(dwarfs) == 0:
                break
            d_id = int(dwarfs[np.argmin(sz[dwarfs])])
            cen = _room_centers(cur, k_c, sz)
            non_dwarfs = np.flatnonzero(sz >= dwarf_min)
            cands = non_dwarfs if len(non_dwarfs) > 0 else np.array([c for c in range(k_c) if c != d_id], dtype=np.int64)
            dists = np.linalg.norm(cen[cands] - cen[d_id], axis=1)
            tgt = int(cands[int(np.argmin(dists))])
            cur[cur == d_id] = tgt
            cur = np.unique(cur, return_inverse=True)[1].astype(np.int32)
            merges_here += 1
        return cur, merges_here

    for rnd in range(max_rounds):
        k_c = int(lab.max()) + 1
        sz = np.bincount(lab, weights=w, minlength=k_c)
        giants = np.flatnonzero(sz > giant_max)
        splits_here = 0
        if len(giants) > 0:
            nxt = k_c
            out = lab.copy()
            for c in giants:
                m = np.flatnonzero(lab == c)
                n_live = int((w[m] > 0).sum())
                parts = min(max(2, int(np.ceil(sz[c] / giant_part))), n_live)
                if parts < 2:
                    continue
                sub_lab, _ = cut_rooms_kmeans(pos[m], np.maximum(w[m], 1e-6), parts, seed=seed + rnd * 997 + int(c))
                sub_lab = np.unique(sub_lab, return_inverse=True)[1].astype(np.int32)
                if int(sub_lab.max()) < 1:
                    continue
                sub_sz = np.bincount(sub_lab, weights=w[m])
                if int((sub_sz >= dwarf_min).sum()) < 2:
                    continue
                out[m[sub_lab > 0]] = nxt + sub_lab[sub_lab > 0] - 1
                nxt += int(sub_lab.max())
                splits_here += 1
            lab = np.unique(out, return_inverse=True)[1].astype(np.int32)
        total_splits += splits_here

        lab, merges_here = _merge_dwarfs(lab)
        total_merges += merges_here
        if splits_here == 0 and merges_here == 0:
            break

    lab, extra_m = _merge_dwarfs(lab)
    total_merges += extra_m
    final_k = int(lab.max()) + 1
    final_sz = np.bincount(lab, weights=w, minlength=final_k)
    return lab, {
        'raw_k': int(raw_k),
        'final_k': int(final_k),
        'giants_split': int(total_splits),
        'dwarfs_merged': int(total_merges),
        'final_min': int(round(final_sz.min())),
        'final_median': int(round(float(np.median(final_sz)))),
        'final_max': int(round(final_sz.max())),
    }


def stability_metrics(
    pos_t0_before: np.ndarray,
    pos_t0_after: np.ndarray,
    rooms_t0_spaced: np.ndarray,
    rooms_t0_radii: np.ndarray,
    rooms_after_spaced: np.ndarray,
    untouched_ids: np.ndarray,
    align_procrustes: bool = False,
) -> dict[str, float]:
    """Stability scorecard of an update.

    pos_t0_before / pos_t0_after: ``(n0, 3)`` positions of the rows that existed before the update.
    rooms_t0_spaced ``(r, 3)`` and rooms_t0_radii ``(r,)``: spaced room centers and radii before;
    rooms_after_spaced: spaced centers after (same room ids first). untouched_ids: rooms to compare.
    Returns a dict: ``t0_unmoved_share`` (rows displaced by less than 1e-6), row displacement p50 / p95,
    ``room_disp_med_radii`` / ``room_disp_p95_radii`` (room displacement in units of the room's own
    radius), ``room_dist_spearman`` (rank correlation of pairwise room distances, on at most 300
    rooms) and ``room_nn5_kept`` (share of each room's 5 nearest rooms kept).

    Moved from experiments/local_surgery_20261123/surgery_core.py (latent-labs research/campaigns/local-surgery-20261123/report.md).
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
        if np.linalg.det(U @ Vt) < 0:
            U[:, -1] = -U[:, -1]
            S[-1] = -S[-1]
        Rot = U @ Vt
        scale = float(S.sum() / max((Bc ** 2).sum() / len(A), 1e-12))
        B_eval = scale * (Bc @ Rot.T) + ma
    else:
        B_eval = B

    disp_r = np.linalg.norm(B_eval - A, axis=1) / R
    # Pairwise distance rank correlation (sample up to 300 rooms if > 300 -> 44.8k pairs)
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
