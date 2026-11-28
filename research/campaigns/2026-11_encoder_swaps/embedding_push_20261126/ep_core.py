"""Embedding Push: shared machinery (pure functions where possible, so tests can exercise them).

Maps are built with round 1's quick recipe exactly as round 5's builder does (spherical e-means for the
coarse and fine levels, cuML 3D UMAP of the coarse centroids, the chain step for fine positions, rows
placed by the map's own rule `place_rows_ms10` on their 15 nearest fine centroids), with explicit
centroid counts from the freeze and this campaign's 8-thread limit. The primitives are imported from
the Plato and local-surgery code, unchanged.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from experiments.embedding_push_20261126 import ep_common as C
from experiments.plato_20261126.plato_metrics import (bootstrap_mean_ci, faiss_exact_topk, l2_normalize,
                                                     mknn_per_query, paired_bootstrap_diff_ci)

C.patch_earlier()
THREADS = C.CPU_THREADS
MAP_FILES = ("c_coarse", "w_coarse", "c_fine", "w_fine", "pos_ref", "pos_anc", "pos_q")


# ---------------------------------------------------------------------------------------------
# Vectors
# ---------------------------------------------------------------------------------------------
def unit(X: np.ndarray) -> np.ndarray:
    return l2_normalize(np.asarray(X, np.float32))


def center_unit(X: np.ndarray, mu: np.ndarray | None) -> np.ndarray:
    """L2(X - mu) in row blocks (mu None = plain L2)."""
    X = np.asarray(X)
    out = np.empty(X.shape, np.float32)
    for a in range(0, len(X), 262144):
        b = min(len(X), a + 262144)
        x = np.asarray(X[a:b], np.float32)
        if mu is not None:
            x = x - mu[None, :].astype(np.float32)
        out[a:b] = l2_normalize(x)
    return out


def fuse(xd: np.ndarray, xs: np.ndarray, w: float) -> np.ndarray:
    """x(w) = concat(sqrt(w) * x_dino, sqrt(1 - w) * x_siglip): unit norm when both halves are."""
    a, b = float(np.sqrt(w)), float(np.sqrt(1.0 - w))
    out = np.empty((len(xd), xd.shape[1] + xs.shape[1]), np.float32)
    for s in range(0, len(xd), 262144):
        e = min(len(xd), s + 262144)
        out[s:e, :xd.shape[1]] = a * np.asarray(xd[s:e], np.float32)
        out[s:e, xd.shape[1]:] = b * np.asarray(xs[s:e], np.float32)
    return out


def slice_unit(Cf: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """Re-normalised slice of the fused centroids (columns lo:hi)."""
    return l2_normalize(np.ascontiguousarray(np.asarray(Cf)[:, lo:hi], np.float32))


def cone_stat(X: np.ndarray, n: int = 200000, seed: int = 0) -> float:
    """Norm of the mean of unit vectors (sample)."""
    X = np.asarray(X)
    idx = np.sort(np.random.default_rng(seed).choice(len(X), min(n, len(X)), replace=False))
    return float(np.linalg.norm(unit(X[idx]).astype(np.float64).mean(0)))


# ---------------------------------------------------------------------------------------------
# Placement and the map builder (round 5's builder with explicit counts, 8 threads)
# ---------------------------------------------------------------------------------------------
def top15(X: np.ndarray, Cf: np.ndarray, k: int = 15) -> tuple[np.ndarray, np.ndarray]:
    s, i = faiss_exact_topk(np.ascontiguousarray(X, np.float32), np.ascontiguousarray(Cf, np.float32), k=min(k, len(Cf)), use_gpu=True)
    return i.astype(np.int32), s.astype(np.float32)


def place_I15(I15: np.ndarray, X: np.ndarray, Cf: np.ndarray, Wf: np.ndarray) -> np.ndarray:
    """The map's own rule on given top-15 lists (exactly the call place_vectors_on_frozen_map makes)."""
    from experiments.local_surgery_20261123.surgery_core import place_rows_ms10
    X = np.ascontiguousarray(X, np.float32)
    return np.asarray(place_rows_ms10(np.asarray(I15, np.int32), lambda s: np.asarray(X[np.asarray(s)], np.float32),
                                      np.asarray(Wf, np.float64), np.ascontiguousarray(Cf, np.float32), threads=THREADS), np.float32)


def place(X: np.ndarray, Cf: np.ndarray, Wf: np.ndarray, return_lists: bool = False):
    I15, S15 = top15(X, Cf)
    p = place_I15(I15, X, Cf, Wf)
    return (p, I15, S15) if return_lists else p


def chain(Cf: np.ndarray, Cc: np.ndarray, Wc: np.ndarray, K: int = 15, rfrac: float = 0.45) -> np.ndarray:
    """Round 1's chain step (as r4_l1.chain) with this campaign's thread count."""
    assert K == 15 and abs(rfrac - 0.45) < 1e-12
    I, _ = top15(Cf, Cc)
    return np.asarray(place_I15(I, Cf, Cc, Wc), np.float64)


def build_map(X_ref: np.ndarray, X_anc: np.ndarray, X_q: np.ndarray, d: Path, seed: int, mb: dict, k_fine: int,
              k_coarse: int | None = None, tag: str = "ep") -> dict[str, np.ndarray]:
    """Round 5's build_map (r5_r1.build_map) with explicit centroid counts; cached in d."""
    from experiments.plato_20261126.p1_docking import _plato_cuml_umap, _plato_gpu_emeans
    if all((d / f"{f}.npy").exists() for f in MAP_FILES):
        return {f: np.load(d / f"{f}.npy") for f in MAP_FILES}
    C.assert_writable(d); d.mkdir(parents=True, exist_ok=True)
    k_c = int(k_coarse if k_coarse is not None else mb["k_coarse"])
    t0 = time.monotonic()
    c_coarse = l2_normalize(_plato_gpu_emeans(X_ref, k_c, seed=seed, epochs=int(mb["emeans_epochs"]), tag=f"{d.name}-cc"))
    c_fine = l2_normalize(_plato_gpu_emeans(X_ref, int(k_fine), seed=seed + int(mb["fine_seed_offset"]), epochs=int(mb["emeans_epochs"]), tag=f"{d.name}-cf"))
    np.save(d / "c_coarse.npy", c_coarse)
    w_coarse = _plato_cuml_umap(d / "c_coarse.npy", d / "w_coarse.npy", seed=seed, n_neighbors=15, tag=d.name).astype(np.float64)
    w_fine = chain(c_fine, c_coarse, w_coarse, int(mb["chain_K"]), float(mb["chain_rfrac"]))
    out = {"c_coarse": c_coarse, "w_coarse": w_coarse, "c_fine": c_fine, "w_fine": w_fine,
           "pos_ref": place(X_ref, c_fine, w_fine), "pos_anc": place(X_anc, c_fine, w_fine), "pos_q": place(X_q, c_fine, w_fine)}
    for f, v in out.items():
        np.save(d / f"{f}.npy", v)
    C.log(tag, f"built map {d.name} (n={len(X_ref):,}, k_c={k_c}, k_f={k_fine}) in {time.monotonic() - t0:.0f}s")
    return out


def load_map(d: Path) -> dict[str, np.ndarray]:
    if not all((d / f"{f}.npy").exists() for f in MAP_FILES):
        raise FileNotFoundError(f"map missing (no silent rebuild): {d}")
    return {f: np.load(d / f"{f}.npy") for f in MAP_FILES}


# ---------------------------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------------------------
def knn3d(q: np.ndarray, ref: np.ndarray, k: int) -> np.ndarray:
    from experiments.plato_20261126.r2_t2_upgrade import knn3d as _k
    return _k(q, ref, k)


def knn3d_excl_self(q_rows: np.ndarray, pos: np.ndarray, k: int) -> np.ndarray:
    """3D k nearest of rows that are themselves in `pos` (self removed)."""
    ids = knn3d(pos[q_rows], pos, k + 1)
    out = np.empty((len(q_rows), k), np.int64)
    for i, r in enumerate(q_rows):
        row = ids[i][ids[i] != r]
        out[i] = row[:k]
    return out


def map_score(qpos, rpos, truth, ks) -> dict[str, np.ndarray]:
    ids = knn3d(qpos, rpos, max(ks))
    return {f"k{k}": mknn_per_query(ids, truth, k).astype(np.float32) for k in ks}


def summ(pq: dict[str, np.ndarray], n_boot: int) -> dict[str, Any]:
    return {k: bootstrap_mean_ci(100.0 * v, n_boot=n_boot, seed=7) for k, v in pq.items()}


def exact_truth(Q: np.ndarray, R: np.ndarray, k: int) -> np.ndarray:
    _, nn = faiss_exact_topk(np.ascontiguousarray(Q, np.float32), np.ascontiguousarray(R, np.float32), k=k, use_gpu=True)
    return nn.astype(np.int32)


def exact_truth_excl_self(rows: np.ndarray, X: np.ndarray, k: int) -> np.ndarray:
    nn = exact_truth(X[rows], X, k + 1)
    out = np.empty((len(rows), k), np.int32)
    for i, r in enumerate(rows):
        row = nn[i][nn[i] != r]
        out[i] = row[:k]
    return out


class Rooms:
    """Round 3's Rooms (r3_u3.Rooms: mass-weighted 3D k-means of the map's fine-centroid positions;
    a position's room is its nearest room center) with this campaign's thread count."""

    def __init__(self, w_fine, mass, k, pos_ref_A, seed=0):
        from experiments.plato_20261126.r3_u3 import Rooms as _R
        _R.room_of = lambda self, pos: self.tree.query(np.asarray(pos, np.float64), k=1, workers=THREADS)[1].astype(np.int64)
        self._r = _R(w_fine, mass, k, pos_ref_A, seed)

    def __getattr__(self, name):
        return getattr(self._r, name)

    def stability(self, pos_ref_A, pos_new):
        return self._r.stability(pos_ref_A, pos_new)

    def room_of(self, pos):
        return self._r.room_of(pos)

    def nn5_of_rooms(self) -> np.ndarray:
        """Five nearest rooms of every room by room-center distance (for landing scores)."""
        c = self._r.center_cut
        dd = np.linalg.norm(c[:, None] - c[None], axis=2)
        np.fill_diagonal(dd, np.inf)
        return np.argsort(dd, 1)[:, :5]


def transfer_centroids(memb: np.ndarray, Xb: np.ndarray, k: int):
    from experiments.plato_20261126.r3_u3 import transfer_centroids as _t
    return _t(memb, Xb, k)


def membership(XA: np.ndarray, Cf: np.ndarray) -> np.ndarray:
    _, m1 = faiss_exact_topk(np.ascontiguousarray(XA, np.float32), np.ascontiguousarray(Cf, np.float32), k=1, use_gpu=True)
    return m1[:, 0].astype(np.int64)


# ---------------------------------------------------------------------------------------------
# Landing (text on an image map)
# ---------------------------------------------------------------------------------------------
def landing_hits(pos_txt: np.ndarray, pos_img: np.ndarray, rooms: Rooms) -> dict[str, np.ndarray]:
    """Per query: text's room == image's room; text's room in image's room or its five nearest;
    distance text-image in radii of the image's room."""
    rt, ri = rooms.room_of(pos_txt), rooms.room_of(pos_img)
    nn5 = rooms.nn5_of_rooms()
    same = rt == ri
    six = same | (nn5[ri] == rt[:, None]).any(1)
    rad = rooms.radius[ri]
    dist = np.linalg.norm(np.asarray(pos_txt, np.float64) - np.asarray(pos_img, np.float64), axis=1) / np.where(np.isfinite(rad) & (rad > 0), rad, np.nan)
    return {"room": same.astype(np.float32), "six": six.astype(np.float32), "dist_radii": dist.astype(np.float32)}


def landing_summary(h: dict[str, np.ndarray], n_boot: int) -> dict[str, Any]:
    d = h["dist_radii"]
    return {"room": bootstrap_mean_ci(100.0 * h["room"], n_boot=n_boot, seed=7),
            "six": bootstrap_mean_ci(100.0 * h["six"], n_boot=n_boot, seed=7),
            "dist_median_radii": float(np.nanmedian(d)), "dist_p90_radii": float(np.nanquantile(d, 0.9))}


def strata_summary(h: dict[str, np.ndarray], groups: dict[str, np.ndarray]) -> dict[str, Any]:
    out = {}
    for g, m in groups.items():
        if m.sum() == 0:
            out[g] = {"n": 0}
            continue
        out[g] = {"n": int(m.sum()), "room": float(100 * h["room"][m].mean()), "six": float(100 * h["six"][m].mean()),
                  "dist_median_radii": float(np.nanmedian(h["dist_radii"][m]))}
    return out


def paired_diff(a: np.ndarray, b: np.ndarray, n_boot: int, seed: int = 91) -> dict[str, Any]:
    return paired_bootstrap_diff_ci(100.0 * np.asarray(a, np.float64), 100.0 * np.asarray(b, np.float64), n_boot=n_boot, seed=seed)


# ---------------------------------------------------------------------------------------------
# Decision rules (pure; inputs are result numbers)
# ---------------------------------------------------------------------------------------------
def u3_line(r15: float, r100: float, kept150: float, move_med: float, rule: dict) -> dict[str, Any]:
    """Round 3's U3 lines at the owner's rows-kept line, with the 0.80 reading beside it."""
    q = r15 >= rule["min_ratio"] and r100 >= rule["min_ratio"]
    mv = move_med < rule["max_median_move_radii"]
    s = kept150 >= rule["min_room_kept_150"] and mv
    s80 = kept150 >= rule["continuity_room_kept_150"] and mv
    return {"ratio15": float(r15), "ratio100": float(r100), "room_kept150": float(kept150), "move_median": float(move_med),
            "quality": bool(q), "stability": bool(s), "meets": bool(q and s), "meets_at_080": bool(q and s80),
            "clauses": {"ratio15": bool(r15 >= rule["min_ratio"]), "ratio100": bool(r100 >= rule["min_ratio"]),
                        "room_kept": bool(kept150 >= rule["min_room_kept_150"]),
                        "room_kept_080": bool(kept150 >= rule["continuity_room_kept_150"]), "move": bool(mv)}}


def worst_of(per_seed: dict[str, dict[str, Any]]) -> dict[str, Any]:
    v = list(per_seed.values())
    return {"ratio15": min(p["ratio15"] for p in v), "ratio100": min(p["ratio100"] for p in v),
            "room_kept150": min(p["room_kept150"] for p in v), "move_median": max(p["move_median"] for p in v),
            "meets": bool(all(p["meets"] for p in v)), "meets_at_080": bool(all(p["meets_at_080"] for p in v))}


def e1_clause(r100_dino: float, r100_sig: float, six150_orig: float, rule: dict) -> dict[str, Any]:
    a = r100_dino >= rule["min_b100_ratio"] and r100_sig >= rule["min_b100_ratio"]
    b = six150_orig >= rule["min_six150_orig_pct"]
    return {"fidelity": bool(a), "text": bool(b), "meets": bool(a and b)}


def e4b_clause(arr_r15: float, arr_r100: float, d15_pts: float, d100_pts: float, same_dist_on_new: float, rule: dict) -> dict[str, Any]:
    a = arr_r15 >= rule["arrival_min_ratio"] and arr_r100 >= rule["arrival_min_ratio"]
    b = d15_pts >= -rule["existing_max_loss_pts"] and d100_pts >= -rule["existing_max_loss_pts"]
    c = same_dist_on_new <= rule["same_dist_max_on_new"]
    return {"arrivals": bool(a), "existing": bool(b), "minting": bool(c), "meets": bool(a and b and c)}
