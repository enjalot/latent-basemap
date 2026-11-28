"""Round 3: the frozen 19.3M MONET map (ruler-20261109/m/hunt-monet, read-only) as a place to land.

Placement is the map's own rule: exact top-15 fine (2^18) centroids by cosine, then
micro_source10 (`place_vectors_on_frozen_map`, round 1's wrapper of the ruler's t3.place_all),
which returns a position in the map's raw 3D frame (`map/raw.f32.npy`, the frame `world-18.npy`
lives in). A position's room is the room label of the nearest map row in that frame, so an
image's own vector re-placed lands on its own row (the oracle check below asserts this).
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from experiments.plato_20261126 import r3_common as R

MAP = R.MAP19


class Map19:
    def __init__(self, levels: dict[str, str], n_six: int = 5, threads: int = 12):
        from scipy.spatial import cKDTree
        from experiments.plato_20261126.plato_metrics import l2_normalize
        t0 = time.monotonic()
        self.c_fine = np.ascontiguousarray(l2_normalize(np.load(MAP / "levels" / "18" / "centroids.npy").astype(np.float32)))
        self.w_fine = np.load(MAP / "map" / "world-18.npy").astype(np.float64)
        self.raw = np.ascontiguousarray(np.load(MAP / "map" / "raw.f32.npy"), np.float32)
        self.n = len(self.raw)
        self.rows = np.load(MAP / "rows.npy")
        assert self.rows.shape == (self.n,) and np.all(np.diff(self.rows) > 0)
        self.labels = {lv: np.ascontiguousarray(np.load(MAP / f), np.int32) for lv, f in levels.items()}
        self.threads = threads
        self.tree = cKDTree(self.raw, leafsize=32, balanced_tree=False, compact_nodes=False)
        self.rooms = {}
        for lv, lab in self.labels.items():
            assert lab.shape == (self.n,)
            k = int(lab.max()) + 1
            cnt = np.bincount(lab, minlength=k).astype(np.float64)
            cen = np.zeros((k, 3))
            for d in range(3):
                cen[:, d] = np.bincount(lab, weights=self.raw[:, d].astype(np.float64), minlength=k) / np.maximum(cnt, 1)
            dist = np.linalg.norm(self.raw.astype(np.float64) - cen[lab], axis=1)
            order = np.argsort(lab, kind="stable")
            bounds = np.searchsorted(lab[order], np.arange(k + 1))
            rad = np.array([np.median(dist[order[bounds[r]:bounds[r + 1]]]) if bounds[r + 1] > bounds[r] else np.nan for r in range(k)])
            cd = np.linalg.norm(cen[:, None, :] - cen[None, :, :], axis=2)
            np.fill_diagonal(cd, np.inf)
            nb = np.argsort(cd, axis=1)[:, :n_six]
            six = np.concatenate([np.arange(k)[:, None], nb], axis=1)
            self.rooms[lv] = {"k": k, "count": cnt, "center": cen, "radius": rad, "six": six,
                              "mass": cnt / self.n, "six_mass": cnt[six].sum(1) / self.n}
        R.log("map19", f"loaded map ({self.n:,} rows, {len(self.c_fine):,} fine centroids) in {time.monotonic() - t0:.0f}s; "
                       + ", ".join(f"{lv}: {r['k']} rooms" for lv, r in self.rooms.items()))

    def map_positions(self, pool_rows: np.ndarray) -> np.ndarray:
        pos = np.searchsorted(self.rows, pool_rows)
        assert np.all(self.rows[pos] == pool_rows), "row not on the map"
        return pos

    def place(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        from experiments.plato_20261126.p1_docking import place_vectors_on_frozen_map
        pos, i15, s15 = place_vectors_on_frozen_map(np.ascontiguousarray(X, np.float32), self.c_fine, self.w_fine, use_gpu=True)
        return np.asarray(pos, np.float32), i15, s15

    def nearest_rows(self, pos: np.ndarray, k: int = 1) -> np.ndarray:
        _, idx = self.tree.query(np.asarray(pos, np.float64), k=k, workers=self.threads)
        return np.asarray(idx, np.int64).reshape(len(pos), k)

    def rooms_of_rows(self, lv: str, rows_topk: np.ndarray) -> np.ndarray:
        """Room of each query from a ranked list of map rows: k=1 -> that row's room; k>1 ->
        majority label, ties broken by the best-ranked tied row."""
        lab = self.labels[lv][rows_topk]
        if lab.shape[1] == 1:
            return lab[:, 0]
        out = np.empty(len(lab), np.int32)
        for i, row in enumerate(lab):
            u, c = np.unique(row, return_counts=True)
            best = u[c == c.max()]
            out[i] = row[np.isin(row, best)][0]
        return out

    def score(self, land_rows: np.ndarray, land_pos: np.ndarray, true_rows: np.ndarray, *, k_room: int = 1) -> dict[str, np.ndarray]:
        """Per-query arrays: in-room and six-room hits at every level, distance from the landing
        position to the true row's position in radii of the true row's room, and the mass
        (share of map rows) of the true room and of its six-room set."""
        out: dict[str, np.ndarray] = {}
        tpos = self.raw[true_rows].astype(np.float64)
        d = np.linalg.norm(np.asarray(land_pos, np.float64) - tpos, axis=1)
        for lv, rm in self.rooms.items():
            troom = self.labels[lv][true_rows]
            lroom = self.rooms_of_rows(lv, land_rows[:, :k_room])
            out[f"{lv}_room"] = (lroom == troom).astype(np.float32)
            out[f"{lv}_six"] = (rm["six"][troom] == lroom[:, None]).any(1).astype(np.float32)
            out[f"{lv}_dist_radii"] = (d / rm["radius"][troom]).astype(np.float32)
            out[f"{lv}_mass_room"] = rm["mass"][troom].astype(np.float32)
            out[f"{lv}_mass_six"] = rm["six_mass"][troom].astype(np.float32)
        return out


def summarize(pq: dict[str, np.ndarray], n_boot: int, seed: int = 7) -> dict[str, Any]:
    from experiments.plato_20261126.plato_metrics import bootstrap_mean_ci
    out: dict[str, Any] = {}
    for k, v in pq.items():
        v = np.asarray(v, np.float64)
        if k.endswith("dist_radii"):
            out[k] = {"median": float(np.median(v)), "p90": float(np.quantile(v, 0.9)), "mean": float(v.mean())}
        elif k.endswith(("_room", "_six")):
            out[k] = bootstrap_mean_ci(100.0 * v, n_boot=n_boot, seed=seed)
        else:
            out[k] = {"mean": float(v.mean())}
    return out


def gallery_topk(Q: np.ndarray, k: int = 15, block_rows: int = 1 << 20, q_chunk: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    """Exact cosine top-k of unit queries Q against all 19.3M map rows (pca768.f16.npy), on the
    GPU (fp16 operands, fp32 accumulation). Returns (sims f32, map positions i64)."""
    import torch
    G = np.load(MAP / "pca768.f16.npy", mmap_mode="r")
    n = G.shape[0]
    Qt = torch.from_numpy(np.ascontiguousarray(Q, np.float16)).cuda()
    best_s = torch.full((len(Qt), k), -1e4, dtype=torch.float32, device="cuda")
    best_i = torch.zeros((len(Qt), k), dtype=torch.long, device="cuda")
    t0 = time.monotonic()
    for a in range(0, n, block_rows):
        b = min(n, a + block_rows)
        Gt = torch.from_numpy(np.ascontiguousarray(G[a:b])).cuda()
        for q0 in range(0, len(Qt), q_chunk):
            s = Qt[q0:q0 + q_chunk] @ Gt.T  # fp16 result, fp32 accumulation inside the GEMM
            sv, si = torch.topk(s, k, dim=1)
            sv = sv.float()
            cs = torch.cat([best_s[q0:q0 + q_chunk], sv], 1)
            ci = torch.cat([best_i[q0:q0 + q_chunk], si + a], 1)
            ns, o = torch.topk(cs, k, dim=1)
            best_s[q0:q0 + q_chunk] = ns
            best_i[q0:q0 + q_chunk] = torch.gather(ci, 1, o)
            del s, sv, si, cs, ci
        del Gt
        R.gpu_free_guard("gallery_topk")
        if (a // block_rows) % 4 == 0:
            R.log("gallery", f"rows {b:,}/{n:,} queries {len(Qt):,} ({time.monotonic() - t0:.0f}s)")
    out = best_s.cpu().numpy(), best_i.cpu().numpy()
    del Qt, best_s, best_i
    torch.cuda.empty_cache()
    return out
