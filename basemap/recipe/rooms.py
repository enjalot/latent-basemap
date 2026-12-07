"""Rooms: hierarchical container/room cuts, room spheres, pushing, spacing, balancing, stability.

A room is a set of finest-level centroids (and the rows assigned to them). This module unifies the
hierarchical two-level room cut from the E3 world builds (``cut_rooms_hierarchical``: map-aware
balanced k-means containers followed by within-container k-means rooms with kNN dwarf
merging, matching ``world-monet-v1-e3dbal``) with the obstacle-sphere and local-surgery room tools
(``cut_rooms_kmeans``, ``room_stats``, ``push_outside_spheres``, ``space_rooms``,
``balance_new_rooms``, ``stability_metrics``).

Obstacle spheres used for pushing new anchors and home-spring spacing are kept on the compact
pre-merge rooms (Round 5 decoupling invariant), while display rooms use the balanced cut.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.cluster import KMeans


def _map_knn_graph(pos: np.ndarray, k: int = 15, workers: int = -1) -> tuple[np.ndarray, np.ndarray, float]:
    """Directed k-nearest-neighbour edge list (any map dimension) ``(e, distances, median_length)``."""
    n = len(pos)
    k_eff = min(int(k), max(n - 1, 0))
    if k_eff == 0:
        return np.zeros((0, 2), dtype=np.int64), np.zeros(0, dtype=np.float64), 1.0
    d, idx = cKDTree(pos).query(pos, k=k_eff + 1, workers=workers)
    d, idx = np.asarray(d[:, 1:], np.float64), np.asarray(idx[:, 1:], np.int64)
    edges = np.c_[np.repeat(np.arange(n, dtype=np.int64), k_eff), idx.ravel()]
    dd = d.ravel()
    sigma = float(np.median(dd)) if len(dd) else 1.0
    return edges, dd, max(sigma, 1e-12)


def _dedup_undirected(edges: np.ndarray, weights: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Deduplicate directed edges into undirected pairs, keeping max edge weight."""
    if len(edges) == 0:
        return np.zeros((0, 2), dtype=np.int64), np.zeros(0, dtype=np.float64)
    a = np.minimum(edges[:, 0], edges[:, 1])
    b = np.maximum(edges[:, 0], edges[:, 1])
    keep = a != b
    a, b, w = a[keep], b[keep], weights[keep]
    if len(a) == 0:
        return np.zeros((0, 2), dtype=np.int64), np.zeros(0, dtype=np.float64)
    u, inv = np.unique(a * n + b, return_inverse=True)
    wu = np.zeros(len(u), dtype=np.float64)
    np.maximum.at(wu, inv, w)
    return np.c_[u // n, u % n], wu


def balance_map_containers(
    lab: np.ndarray,
    mass: np.ndarray,
    pos: np.ndarray,
    edges: np.ndarray,
    edge_weights: np.ndarray,
    min_ratio: float = 0.3,
    max_ratio: float = 2.5,
    part_ratio: float = 1.5,
    seed: int = 0,
) -> tuple[np.ndarray, dict[str, int]]:
    """Map-aware size balancing for Level-1 containers (the ``D-map-bal`` rule from E3).

    Dwarfs (``size < min_ratio * mean``) merge into the surviving container sharing the highest
    kNN Gaussian edge weight (nearest surviving center if disconnected). Giants
    (``size > max_ratio * median``) split by mass-weighted k-means into
    ``ceil(size / (part_ratio * median))`` parts.

    Promoted from ``latent-hunt-lab`` ``pipeline/cluster/regroup_c18.py`` (``balance_map``;
    validated in ``research/lab-notes/campaigns/hunt-tiles-20261122/e3-c18-cuts.md``).
    """
    pos = np.asarray(pos, np.float64)
    w = np.asarray(mass, np.float64)
    lab = np.unique(lab, return_inverse=True)[1].astype(np.int64)
    K = int(lab.max()) + 1
    sizes = np.bincount(lab, weights=w, minlength=K)
    mean = float(sizes.mean()) if K else 0.0
    dw = np.flatnonzero(sizes < min_ratio * mean)
    dwarfs = int(len(dw))
    if 0 < len(dw) < K:
        surv = np.setdiff1d(np.arange(K), dw)
        isd = np.zeros(K, dtype=bool)
        isd[dw] = True
        cen = np.stack([np.bincount(lab, weights=pos[:, j] * w, minlength=K) for j in range(pos.shape[1])], axis=1) / np.maximum(sizes, 1e-9)[:, None]
        tree = cKDTree(cen[surv])
        target: dict[int, tuple[float, int]] = {}
        if len(edges):
            la_, lb_ = lab[edges[:, 0]], lab[edges[:, 1]]
            for x, y, ww in ((la_, lb_, edge_weights), (lb_, la_, edge_weights)):
                m = isd[x] & ~isd[y]
                if m.any():
                    kk, inv = np.unique(x[m] * K + y[m], return_inverse=True)
                    s = np.bincount(inv, weights=ww[m])
                    for key, val in zip(kk, s):
                        d_, t_ = divmod(int(key), K)
                        if float(val) > target.get(d_, (0.0, -1))[0]:
                            target[d_] = (float(val), t_)
        remap = np.arange(K, dtype=np.int64)
        for d_ in dw:
            d_int = int(d_)
            remap[d_int] = target[d_int][1] if d_int in target else int(surv[tree.query(cen[d_int])[1]])
        lab = np.unique(remap[lab], return_inverse=True)[1]

    sizes = np.bincount(lab, weights=w)
    med = float(np.median(sizes)) if len(sizes) else 0.0
    nxt = len(sizes)
    giants = 0
    if med > 0:
        for c in np.flatnonzero(sizes > max_ratio * med):
            m = np.flatnonzero(lab == c)
            parts = min(int(np.ceil(sizes[c] / (part_ratio * med))), len(m))
            if parts < 2:
                continue
            km = KMeans(n_clusters=parts, n_init=2, random_state=seed).fit(pos[m], sample_weight=np.maximum(w[m], 1e-9))
            a = km.labels_.astype(np.int64)
            lab[m[a > 0]] = nxt + a[a > 0] - 1
            nxt += int(a.max())
            giants += 1
    return np.unique(lab, return_inverse=True)[1].astype(np.int32), {'dwarfs_merged': dwarfs, 'giants_split': giants}


def cut_rooms_hierarchical(
    node_pos: np.ndarray,
    node_mass: np.ndarray,
    target_rooms: int | None = None,
    target_room_size: int = 10000,
    target_containers: int | None = None,
    micro_cells: int = 16384,
    min_ratio: float = 0.3,
    max_ratio: float = 2.5,
    part_ratio: float = 1.5,
    knn_k: int = 15,
    seed: int = 0,
    workers: int = -1,
) -> dict[str, Any]:
    """Unified two-level hierarchical room cut over finest centroids (``e3dbal``).

    Matches the published ``world-monet-v1-e3dbal`` hierarchy:
      1. **Micro-cells (when live centroids > ``micro_cells``):** mass-weighted k-means
         (``n_init=1``) groups live centroids into ``micro_cells`` (16,384) cells so Level-1
         clustering and kNN balancing stay fast at 2^18–2^20 centroids.
      2. **Level-1 containers (``D-map-bal``):** mass-weighted k-means (``n_init=4``) into
         ``target_containers`` (default ``150`` at full scale, or ``max(1, round(target_rooms / 14))``
         on smaller maps), followed by ``balance_map_containers`` (merge ``< 0.3 x mean`` by 3D
         15-NN Gaussian contact; split ``> 2.5 x median`` into ``ceil(size / (1.5 x median))`` parts).
      3. **Level-2 rooms inside each container:** mass-weighted k-means (``n_init=2``) inside
         every container into ``round(target_rooms * mass_c / total)`` rooms (minimum 2 when the
         target supports it), giving compact pre-merge rooms ``node_room_raw`` (used for obstacle
         spheres to preserve Round 5's decoupling invariant).
      4. **Level-2 dwarf merge:** rooms below ``min_ratio * mean`` merge smallest-first into the
         non-dwarf room of the *same* container sharing the most 15-NN centroid edges (else
         nearest non-dwarf center in the same container), producing ``node_room_display``.

    Zero-mass centroids inherit the container and room of their nearest live centroid on the map.
    Returns a dict with ``node_container``, ``node_room_raw``, ``node_room_display`` (all int32
    ``(m,)``), ``n_containers``, ``n_rooms_raw``, ``n_rooms_display``, ``thresholds`` (the world's
    derived ``dwarf_min_rows``, ``giant_max_rows``, ``giant_part_rows``), and ``info``.

    Unified from ``latent-hunt-lab`` ``pipeline/cluster/regroup_c18.py`` and
    ``e3_world_labels.py`` (validated in ``research/lab-notes/campaigns/hunt-tiles-20261122/e3-c18-cuts.md``).
    """
    pos = np.asarray(node_pos, np.float64)
    mass = np.asarray(node_mass, np.float64)
    n_nodes = len(pos)
    live = np.flatnonzero(mass > 0)
    total_mass = float(mass[live].sum()) if len(live) else 0.0
    if n_nodes == 0 or len(live) == 0:
        z = np.zeros(n_nodes, dtype=np.int32)
        return {
            'node_container': z, 'node_room_raw': z.copy(), 'node_room_display': z.copy(),
            'n_containers': int(n_nodes > 0), 'n_rooms_raw': int(n_nodes > 0), 'n_rooms_display': int(n_nodes > 0),
            'thresholds': {'dwarf_min_rows': 0, 'giant_max_rows': 0, 'giant_part_rows': 0},
            'info': {'micro_cells': 0, 'l1_balance': {'dwarfs_merged': 0, 'giants_split': 0}, 'l2_dwarfs_merged': 0},
        }

    k_rooms = max(1, int(round(total_mass / max(target_room_size, 1)))) if target_rooms is None else max(1, int(target_rooms))
    k_rooms = min(k_rooms, len(live))
    if target_containers is None:
        if k_rooms <= 4:
            k_cont = 1
        elif k_rooms >= 1500:
            k_cont = 150
        else:
            k_cont = max(2, min(150, int(round(k_rooms / 14.0))))
    else:
        k_cont = max(1, min(int(target_containers), len(live)))

    live_pos = pos[live]
    live_mass = mass[live]

    # 1 & 2. Level-1 containers (via micro-cells when live centroids exceed micro_cells)
    if k_cont == 1:
        l1_live = np.zeros(len(live), dtype=np.int32)
        l1_info = {'dwarfs_merged': 0, 'giants_split': 0}
        used_micro = 0
    else:
        if micro_cells > 0 and len(live) > micro_cells and micro_cells > k_cont:
            if len(live) > 300_000:
                from sklearn.cluster import MiniBatchKMeans
                km_m = MiniBatchKMeans(
                    n_clusters=micro_cells, batch_size=32768, max_iter=50, n_init=1, random_state=seed,
                ).fit(live_pos, sample_weight=live_mass)
            else:
                km_m = KMeans(n_clusters=micro_cells, n_init=1, random_state=seed).fit(live_pos, sample_weight=live_mass)
            cell = np.unique(km_m.labels_, return_inverse=True)[1].astype(np.int64)
            kc = int(cell.max()) + 1
            c_mass = np.bincount(cell, weights=live_mass, minlength=kc)
            c_pos = np.stack([np.bincount(cell, weights=live_pos[:, j] * live_mass, minlength=kc) for j in range(live_pos.shape[1])], axis=1) / np.maximum(c_mass, 1e-9)[:, None]
            used_micro = kc
        else:
            cell = None
            c_pos, c_mass = live_pos, live_mass
            used_micro = 0

        km_l1 = KMeans(n_clusters=min(k_cont, len(c_pos)), n_init=4, random_state=seed).fit(c_pos, sample_weight=c_mass)
        e1, d1, s1 = _map_knn_graph(c_pos, k=knn_k, workers=workers)
        e1, ew1 = _dedup_undirected(e1, np.exp(-(d1 / s1) ** 2), len(c_pos))
        l1_cells, l1_info = balance_map_containers(
            km_l1.labels_, c_mass, c_pos, e1, ew1,
            min_ratio=min_ratio, max_ratio=max_ratio, part_ratio=part_ratio, seed=seed,
        )
        l1_live = l1_cells[cell] if cell is not None else l1_cells

    n_cont = int(l1_live.max()) + 1
    min_per_cont = 2 if k_rooms >= 2 * n_cont else 1

    # 3. Level-2 rooms inside each container (pre-merge compact rooms)
    l2_raw_live = np.full(len(live), -1, dtype=np.int32)
    parent: list[int] = []
    nxt = 0
    for c in range(n_cont):
        m = np.flatnonzero(l1_live == c)
        kc = min(len(m), max(min_per_cont, int(round(k_rooms * float(live_mass[m].sum()) / total_mass))))
        if kc <= 1:
            a = np.zeros(len(m), dtype=np.int32)
        else:
            a = KMeans(n_clusters=kc, n_init=2, random_state=seed, max_iter=100).fit_predict(live_pos[m], sample_weight=live_mass[m])
            a = np.unique(a, return_inverse=True)[1].astype(np.int32)
        k_here = int(a.max()) + 1
        l2_raw_live[m] = nxt + a
        parent.extend([c] * k_here)
        nxt += k_here
    parent_arr = np.asarray(parent, dtype=np.int32)
    k2_raw = nxt

    # 4. Level-2 dwarf merge within the same container by 15-NN boundary contact
    sizes = np.bincount(l2_raw_live, weights=live_mass, minlength=k2_raw)
    thr = min_ratio * float(sizes.mean()) if k2_raw else 0.0
    dw = [int(s) for s in np.argsort(sizes) if sizes[s] < thr]
    l2_disp_live = l2_raw_live.copy()
    merged = 0
    if 0 < len(dw) < k2_raw:
        isd = np.zeros(k2_raw, dtype=bool)
        isd[dw] = True
        e2, _, _ = _map_knn_graph(live_pos, k=knn_k, workers=workers)
        if len(e2):
            same = l1_live[e2[:, 0]] == l1_live[e2[:, 1]]
            e2 = e2[same]
        cen = np.stack([np.bincount(l2_raw_live, weights=live_pos[:, j] * live_mass, minlength=k2_raw) for j in range(live_pos.shape[1])], axis=1) / np.maximum(sizes, 1e-9)[:, None]
        contact: dict[int, tuple[int, int]] = {}
        if len(e2):
            a_, b_ = l2_raw_live[e2[:, 0]], l2_raw_live[e2[:, 1]]
            for x, y in ((a_, b_), (b_, a_)):
                mk = isd[x] & ~isd[y]
                if mk.any():
                    kk, cnt = np.unique(x[mk].astype(np.int64) * k2_raw + y[mk].astype(np.int64), return_counts=True)
                    for key, val in zip(kk, cnt):
                        d_, tg = divmod(int(key), k2_raw)
                        if int(val) > contact.get(d_, (0, -1))[0]:
                            contact[d_] = (int(val), tg)
        remap = np.arange(k2_raw, dtype=np.int32)
        for d_ in dw:
            cands = np.flatnonzero((parent_arr == parent_arr[d_]) & ~isd)
            if d_ in contact:
                remap[d_] = contact[d_][1]
            elif len(cands):
                remap[d_] = int(cands[int(np.argmin(np.linalg.norm(cen[cands] - cen[d_], axis=1)))])
            else:
                continue
            merged += 1
        l2_disp_live = np.unique(remap[l2_raw_live], return_inverse=True)[1].astype(np.int32)

    k2_disp = int(l2_disp_live.max()) + 1
    disp_sizes = np.bincount(l2_disp_live, weights=live_mass, minlength=k2_disp)
    med_disp = float(np.median(disp_sizes)) if len(disp_sizes) else 0.0

    # Assign empty (zero-mass) centroids to their nearest live centroid's labels
    node_cont = np.empty(n_nodes, dtype=np.int32)
    node_raw = np.empty(n_nodes, dtype=np.int32)
    node_disp = np.empty(n_nodes, dtype=np.int32)
    node_cont[live] = l1_live
    node_raw[live] = l2_raw_live
    node_disp[live] = l2_disp_live
    dead = np.flatnonzero(mass <= 0)
    if len(dead):
        nn = cKDTree(live_pos).query(pos[dead], k=1, workers=workers)[1]
        node_cont[dead] = l1_live[nn]
        node_raw[dead] = l2_raw_live[nn]
        node_disp[dead] = l2_disp_live[nn]

    return {
        'node_container': node_cont,
        'node_room_raw': node_raw,
        'node_room_display': node_disp,
        'n_containers': int(n_cont),
        'n_rooms_raw': int(k2_raw),
        'n_rooms_display': int(k2_disp),
        'thresholds': {
            'dwarf_min_rows': int(round(thr)),
            'giant_max_rows': int(round(max_ratio * med_disp)),
            'giant_part_rows': int(round(part_ratio * med_disp)),
        },
        'info': {
            'micro_cells': int(used_micro),
            'l1_balance': l1_info,
            'l2_dwarfs_merged': int(merged),
            'display_min': int(round(float(disp_sizes.min()))),
            'display_median': int(round(med_disp)),
            'display_max': int(round(float(disp_sizes.max()))),
        },
    }

def cut_rooms_kmeans(node_pos: np.ndarray, node_mass: np.ndarray, k_rooms: int, seed: int = 0, init_centers: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Cut centroids into rooms by mass-weighted k-means on their map positions.

    node_pos: ``(m, dim)`` centroid positions. node_mass: ``(m,)`` rows per centroid. k_rooms: number of
    rooms asked for (capped at the number of centroids with mass). init_centers: optional ``(k, dim)``
    start centers (one run from them) instead of k-means++ with two restarts.
    Returns ``(node_room int32 (m,), room_centers float64 (k, dim))``. scikit-learn ``KMeans``, 100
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

    node_pos ``(m, dim)``, node_mass ``(m,)``, node_room ``(m,)`` int room of each centroid, n_rooms.
    Returns ``(mass (n_rooms,), centers (n_rooms, 3), radii (n_rooms,))``, float64. Center = mass-weighted
    mean position; radius = 1.5 x the mass-weighted RMS distance of the room's centroids to its center,
    floored at a quarter of the median radius of non-empty rooms. These spheres are the obstacles new
    anchors are pushed out of and the bodies the spacing step separates.

    Moved from experiments/local_surgery_20261123/surgery_core.py (latent-labs research/campaigns/local-surgery-20261123/report.md).
    """
    pos = np.asarray(node_pos, np.float64)
    mass = np.asarray(node_mass, np.float64)
    rmass = np.bincount(node_room, weights=mass, minlength=n_rooms).astype(np.float64)
    centers = np.zeros((n_rooms, pos.shape[1]), dtype=np.float64)
    for j in range(pos.shape[1]):
        centers[:, j] = np.bincount(node_room, weights=pos[:, j] * mass, minlength=n_rooms)
    nz = rmass > 0
    centers[nz] /= rmass[nz, None]

    # Per-room radius: weighted RMS distance * 1.5 (fast, vectorized, stable for bounding sphere push & spacing)
    d2 = np.sum((pos - centers[node_room]) ** 2, axis=1)
    var = np.bincount(node_room, weights=d2 * mass, minlength=n_rooms)
    radii = np.zeros(n_rooms, dtype=np.float64)
    radii[nz] = np.sqrt(np.maximum(var[nz] / rmass[nz], 1e-30)) * 1.5
    # Floor tiny/single-centroid rooms to median/4
    med_r = float(np.median(radii[nz])) if nz.any() else 0.5
    radii = np.maximum(radii, med_r * 0.25)
    return rmass, centers, radii


def push_outside_spheres(points: np.ndarray, centers: np.ndarray, radii: np.ndarray, margin: float = 1.2, max_iter: int = 25) -> tuple[np.ndarray, int]:
    """Move points that fall inside an existing room's sphere out to ``margin`` radii from its center.

    points ``(p, dim)``; centers ``(r, dim)`` and radii ``(r,)`` of the existing rooms. Each pass checks a
    point against its 8 nearest room centers and pushes it radially out of the first sphere it is
    inside; passes repeat (at most ``max_iter``) until no point moves. A point exactly at a center
    takes a direction derived from its index.
    Returns ``(points float64 (p, dim), number of points that were pushed)``.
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
                        vec = np.array([np.cos(ang), np.sin(ang), 0.3][:pts.shape[1]], dtype=np.float64)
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

    init_centers ``(r, dim)`` start centers; radii ``(r,)``. Two spheres overlap when their centers are
    closer than ``gap x scale x (r_i + r_j)`` (frozen: scale 1.5, gap 1.3). Each iteration every
    overlapping pair is pushed apart by its overlap; a room in ``fixed_mask`` takes
    ``1 / (1 + 4 x spring_weight)`` of a push against a room outside it, steps are capped at half
    the scaled radius, and rooms in ``fixed_mask`` are then pulled a quarter of ``spring_weight``
    of the way back to ``home_targets`` (their own start when ``home_targets`` is None). Stops when no
    pair overlaps or after ``max_iter`` iterations. ``hard_pin`` freezes ``fixed_mask`` rooms entirely.
    Returns float64 ``(r, dim)``. Memory and time are quadratic in the number of rooms.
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
        safe_d = np.where(mask, np.maximum(dist, 1e-18), 1.0)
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
        cap = np.maximum(rad, 1e-18) * 0.5
        shrink = np.where(max_step > cap, cap / np.maximum(max_step, 1e-30), 1.0)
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
    cap = torch.clamp(rad, min=1e-18) * 0.5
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
        safe_d = torch.where(mask, torch.clamp(dist, min=1e-18), 1.0)
        safe_ov = torch.where(mask, overlap, 0.0)
        scale_ij = (safe_ov / safe_d) * w
        step = (diff * scale_ij[:, :, None]).sum(dim=1)
        max_step = torch.linalg.norm(step, dim=1)
        shrink = torch.where(max_step > cap, cap / torch.clamp(max_step, min=1e-30), 1.0)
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
    max_merge_dist: float | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Balance the sizes of one arrival's new rooms; existing rooms are never merged or split.

    lab: ``(m,)`` room label of each new centroid of the arrival. node_pos ``(m, dim)``, node_mass ``(m,)``.
    dwarf_min / giant_max / giant_part: rows (2,839 / 23,060 / 13,836 in the frozen settings, taken
    from the base world's sizes: 0.3 x mean, 2.5 x median and 1.5 x median of its rooms).
    max_merge_dist: optional maximum Euclidean map distance between room centers allowed for a dwarf
    merge. When ``None`` (the legacy R5/v2 default), dwarfs merge unconditionally into the nearest
    sibling room; when set to a positive float, dwarfs with no sibling center within ``max_merge_dist``
    are preserved as isolated rooms rather than bridged across distant regions of the map.
      1. One live centroid (or total mass under ``dwarf_min`` when ``max_merge_dist is None``): a single room.
      2. Rooms over ``giant_max`` are split by ``cut_rooms_kmeans`` into
         ``max(2, ceil(size / giant_part))`` parts; a split is kept only if at least two parts reach
         ``dwarf_min``.
      3. Rooms under ``dwarf_min`` are merged, smallest first, into the nearest room of the same
         arrival on the map within ``max_merge_dist`` (preferring a room at or above ``dwarf_min``).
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
    if int((w > 0).sum()) <= 1 or (max_merge_dist is None and total_mass < dwarf_min):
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
        cen = np.zeros((k_c, pos.shape[1]), dtype=np.float64)
        for j in range(pos.shape[1]):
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
            dwarfs = dwarfs[np.argsort(sz[dwarfs])]
            cen = _room_centers(cur, k_c, sz)
            non_dwarfs = np.flatnonzero(sz >= dwarf_min)
            merged_one = False
            for d_raw in dwarfs:
                d_id = int(d_raw)
                cands = non_dwarfs if len(non_dwarfs) > 0 else np.array([c for c in range(k_c) if c != d_id], dtype=np.int64)
                dists = np.linalg.norm(cen[cands] - cen[d_id], axis=1)
                if max_merge_dist is not None:
                    ok = dists <= max_merge_dist
                    if not ok.any() and len(non_dwarfs) > 0:
                        # No full-size room within reach: allow merging two nearby dwarfs within max_merge_dist
                        cands = np.array([c for c in range(k_c) if c != d_id], dtype=np.int64)
                        dists = np.linalg.norm(cen[cands] - cen[d_id], axis=1)
                        ok = dists <= max_merge_dist
                    if not ok.any():
                        continue
                    cands = cands[ok]
                    dists = dists[ok]
                tgt = int(cands[int(np.argmin(dists))])
                cur[cur == d_id] = tgt
                cur = np.unique(cur, return_inverse=True)[1].astype(np.int32)
                merges_here += 1
                merged_one = True
                break
            if not merged_one:
                break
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

    pos_t0_before / pos_t0_after: ``(n0, dim)`` positions of the rows that existed before the update.
    rooms_t0_spaced ``(r, dim)`` and rooms_t0_radii ``(r,)``: spaced room centers and radii before;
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
