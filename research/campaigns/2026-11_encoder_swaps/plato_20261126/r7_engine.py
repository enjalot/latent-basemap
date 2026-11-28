"""Plato round 7: shared machinery for M1 and M2.

Data access for every row set (fw1m, fwall, fw120 = round 5's 2M 120-token rows, fw120_1m = a 1M
subset of them, m2 = MONET 2M), frozen maps A and native maps B, exact truth, keep-fine (imported
round 3/4/5 code, unchanged) and keep-fine-local(m), the confined arm of M2.

keep-fine-local(m): for each existing row, its 15 placement centroids are the 15 most similar (by
cosine in the new encoder) among the m transferred centroids nearest on the map (3D positions of the
kept centroids) to its old fine centroid, that centroid included; positions by the map's own rule
(place_rows_ms10, the same call `keep-fine` makes through place_vectors_on_frozen_map).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from experiments.plato_20261126 import r7_common as R
from experiments.plato_20261126 import r2_common as C2
from experiments.plato_20261126 import r4_l1
from experiments.plato_20261126 import r5_r1
from experiments.plato_20261126.r3_u3 import Rooms, map_score, summ, transfer_centroids  # noqa: F401
from experiments.plato_20261126.r2_t2_upgrade import knn3d
from experiments.plato_20261126.plato_metrics import faiss_exact_topk, l2_normalize, mknn_per_query

R.repatch_imported()
R5_MAPS = R.R5_ROOT / "maps"
R5_TRUTH = R.R5_ROOT / "r1" / "truth"
R5_COORDS = R.R5_ROOT / "r1" / "coords"
R7_MAPS = R.R7_ROOT / "maps"
R7_TRUTH = R.R7_ROOT / "truth"
MAP_FILES = r5_r1.MAP_FILES


# ---------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------
class Data:
    """Vectors and exact truth for one row set. fw1m / fwall / fw120 delegate to round 5's Data
    (read-only); fw120_1m slices fw120's reference rows to the frozen subset; m2 is round 1's MONET 2M."""

    def __init__(self, kind: str, settings: dict):
        self.kind, self.settings = kind, settings
        self._nn: dict[str, np.ndarray] = {}
        self._E: dict[str, dict[str, np.ndarray]] = {}
        if kind in ("fw1m", "fwall", "fw120"):
            self.base = r5_r1.Data(kind, settings)
        elif kind == "fw120_1m":
            self.base = r5_r1.Data("fw120", settings)
            self.subset = subset_idx(settings)
        elif kind == "m2":
            self.base = None
            self._m2 = C2.load_m2_encoders(settings)
        else:
            raise ValueError(kind)

    def enc(self, e: str) -> dict[str, np.ndarray]:
        if e in self._E:
            return self._E[e]
        if self.kind in ("fw1m", "fwall", "fw120"):
            out = self.base.enc(e)
        elif self.kind == "fw120_1m":
            b = self.base.enc(e)
            out = {"ref": np.ascontiguousarray(b["ref"][self.subset]), "query": b["query"], "anchor": b["anchor"]}
            self.base.drop(())
        else:
            d = self._m2[e]
            out = {"ref": d["ref"], "query": d["query"], "anchor": d["anchor_100k"]}
        self._E[e] = out
        return out

    def drop(self, keep: tuple[str, ...]) -> None:
        for e in list(self._E):
            if e not in keep:
                del self._E[e]
        if self.base is not None:
            self.base.drop(keep if self.kind != "fw120_1m" else ())

    def truth(self, e: str) -> np.ndarray:
        if e in self._nn:
            return self._nn[e]
        if self.kind == "fw1m":
            nn = C2.load_native_nn("fw", e)
        elif self.kind == "m2":
            nn = C2.load_native_nn("m2", e)
        elif self.kind in ("fwall", "fw120"):
            p = R5_TRUTH / f"{self.kind}_{e}_top400.i32.npy"
            if not p.exists():
                raise FileNotFoundError(f"round-5 truth missing (no silent recompute): {p}")
            nn = np.load(p)
        else:
            p = R7_TRUTH / f"fw120_1m_{e}_top400.i32.npy"
            if p.exists():
                nn = np.load(p)
            else:
                E = self.enc(e)
                _, nn = faiss_exact_topk(E["query"], E["ref"], k=400, use_gpu=True)
                nn = nn.astype(np.int32)
                R.save_npy(p, nn)
        assert nn.shape[1] >= 400
        self._nn[e] = nn
        return nn


def subset_idx(settings: dict) -> np.ndarray:
    c = settings["r7"]["m1"]
    n_full = int(settings["r5"]["fw120"]["n_ref"])
    idx = np.sort(np.random.default_rng(int(c["subset_seed"])).choice(n_full, int(c["subset_n"]), replace=False)).astype(np.int64)
    return idx


# ---------------------------------------------------------------------------------------------
# Maps
# ---------------------------------------------------------------------------------------------
def _load_dir(d: Path, suffix_pos: bool) -> dict[str, np.ndarray]:
    out = {f: np.load(d / f"{f}.npy") for f in ("c_coarse", "w_coarse", "c_fine", "w_fine")}
    if suffix_pos:
        out.update({"pos_ref": np.load(d / "pos_ref.f32.npy"), "pos_q": np.load(d / "pos_q.f32.npy"), "pos_anc": np.load(d / "pos_anc.f32.npy")})
    else:
        out.update({f: np.load(d / f"{f}.npy") for f in ("pos_ref", "pos_q", "pos_anc")})
    return out


def get_map(D: Data, enc: str, seed: int, settings: dict) -> dict[str, np.ndarray]:
    """Frozen map of encoder `enc`, seed `seed`, on D's rows. Earlier rounds' maps are only read;
    fw120_1m maps are built here with round 5's builder (r5_r1.build_map, unchanged)."""
    k = D.kind
    if k == "fw1m":
        if enc == "jina" and seed == 42:
            return r5_r1.round1_map("frozen_jina1m_map")
        if enc in ("qwen3", "nomic"):
            return r5_r1.round1_map(f"native_{enc}_map_s{seed}")
        d = R5_MAPS / f"fw1m_{enc}_s{seed}"
    elif k in ("fwall", "fw120"):
        d = R5_MAPS / f"{k}_{enc}_s{seed}"
    elif k == "fw120_1m":
        d = R7_MAPS / f"fw120_1m_{enc}_s{seed}"
        if not all((d / f"{f}.npy").exists() for f in MAP_FILES):
            E = D.enc(enc)
            return r5_r1.build_map(E["ref"], E["anchor"], E["query"], d, seed, settings["r5"]["r1"]["map_builder"])
    elif k == "m2":
        if enc == "dino":
            if seed != 42:
                raise ValueError("DINOv2's M1 map exists once (no seeds)")
            t = C2.load_target_map(settings, "dino")
            return {kk: t[kk] for kk in ("c_coarse", "w_coarse", "c_fine", "w_fine", "pos_ref", "pos_q", "pos_anc")}
        return _load_dir(R.R1_ROOT / "p1" / f"native_{enc}_map_s{seed}", True)
    else:
        raise ValueError(k)
    if not all((d / f"{f}.npy").exists() for f in MAP_FILES):
        raise FileNotFoundError(f"map missing (no silent rebuild of an earlier round's map): {d}")
    return _load_dir(d, False)


def a_seeds(D: Data, A: str, settings: dict) -> list[int]:
    if D.kind == "m2" and A == "dino":
        return [42]
    return [int(s) for s in settings["r7"]["a_map_seeds"]]


# ---------------------------------------------------------------------------------------------
# keep-fine pieces (round 3/4/5 code) and keep-fine-local
# ---------------------------------------------------------------------------------------------
def membership(XA: np.ndarray, Cf: np.ndarray) -> np.ndarray:
    _, m1 = faiss_exact_topk(XA, Cf, k=1, use_gpu=True)
    return m1[:, 0].astype(np.int64)


def top15_unconfined(X: np.ndarray, Cb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s, i = faiss_exact_topk(np.ascontiguousarray(X, np.float32), np.ascontiguousarray(Cb, np.float32), k=min(15, len(Cb)), use_gpu=True)
    return i.astype(np.int32), s.astype(np.float32)


def place_I15(I15: np.ndarray, X: np.ndarray, Cb: np.ndarray, Wk: np.ndarray) -> np.ndarray:
    """The map's own rule on given top-15 lists: exactly the call place_vectors_on_frozen_map makes."""
    from experiments.local_surgery_20261123.surgery_core import place_rows_ms10
    X = np.ascontiguousarray(X, np.float32)
    return np.asarray(place_rows_ms10(np.asarray(I15, np.int32), lambda s: np.asarray(X[np.asarray(s)], np.float32),
                                      np.asarray(Wk, np.float64), np.asarray(Cb, np.float32), threads=12), np.float32)


def neighbourhoods(Wk: np.ndarray, m: int) -> tuple[np.ndarray, int]:
    """m nearest kept centroids on the map (3D) to each kept centroid, itself included."""
    from scipy.spatial import cKDTree
    m = int(min(m, len(Wk)))
    _, N = cKDTree(np.asarray(Wk, np.float64)).query(np.asarray(Wk, np.float64), k=m, workers=12)
    N = np.asarray(N, np.int64).reshape(len(Wk), m)
    own = np.arange(len(Wk))
    has = (N == own[:, None]).any(1)
    n_fix = int((~has).sum())  # duplicate 3D positions can push a centroid out of its own list
    if n_fix:
        N[~has, -1] = own[~has]
    return N, n_fix


def top15_local(X: np.ndarray, Cb: np.ndarray, N: np.ndarray, anchor: np.ndarray, gather_bytes: float, device: str = "cuda") -> tuple[np.ndarray, np.ndarray]:
    """Top 15 by cosine among each row's candidate list N[anchor[row]] (GPU, fp32, TF32 off)."""
    assert len(anchor) == len(X)
    m = N.shape[1]
    kk = min(15, m)
    d = Cb.shape[1]
    Ct = torch.from_numpy(np.ascontiguousarray(Cb, np.float32)).to(device)
    Nt = torch.from_numpy(N).to(device)
    B = max(1, int(gather_bytes // (m * d * 4)))
    I = np.empty((len(X), kk), np.int32)
    S = np.empty((len(X), kk), np.float32)
    for a in range(0, len(X), B):
        b = min(len(X), a + B)
        x = torch.from_numpy(np.ascontiguousarray(X[a:b], np.float32)).to(device)
        cand = Nt[torch.from_numpy(np.asarray(anchor[a:b], np.int64)).to(device)]      # (B, m)
        sims = torch.bmm(Ct[cand], x[:, :, None]).squeeze(2)                          # (B, m)
        sv, si = torch.topk(sims, kk, dim=1, largest=True, sorted=True)
        I[a:b] = torch.gather(cand, 1, si).cpu().numpy().astype(np.int32)
        S[a:b] = sv.cpu().numpy()
    del Ct, Nt
    if device == "cuda":
        torch.cuda.empty_cache()
    return I, S


def selfcheck_local(X: np.ndarray, Cb: np.ndarray, n: int, gather_bytes: float) -> dict:
    """With m = every centroid, the confined search must return the unconfined faiss lists."""
    rows = np.linspace(0, len(X) - 1, n).astype(np.int64)
    Xs = np.ascontiguousarray(X[rows], np.float32)
    k = len(Cb)
    Nall = np.broadcast_to(np.arange(k, dtype=np.int64), (1, k)).copy()
    Il, Sl = top15_local(Xs, Cb, Nall, np.zeros(len(Xs), np.int64), gather_bytes)
    Iu, Su = top15_unconfined(Xs, Cb)
    same = (Il == Iu).all(1)
    return {"rows": int(n), "identical_lists_share": float(same.mean()), "max_abs_sim_diff": float(np.abs(Sl - Su).max())}


# ---------------------------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------------------------
def score_arm(qpos, rpos, nnB, nnA, ks, n_boot, rooms=None, posA=None) -> dict:
    pqB = map_score(qpos, rpos, nnB, ks)
    rec = {"B_truth": summ(pqB, n_boot)}
    if nnA is not None:
        rec["A_truth"] = summ(map_score(qpos, rpos, nnA, ks), n_boot)
    if rooms is not None:
        rec["stability"] = {str(K): r.stability(posA, rpos) for K, r in rooms.items()}
    return rec


def subset_score(qpos, rpos_sub, truth_sub, ks) -> dict[str, float]:
    ids = knn3d(qpos, rpos_sub, max(ks))
    return {f"k{k}": float(100.0 * mknn_per_query(ids, truth_sub, k).mean()) for k in ks}


def confined_check(QB, XB, conf_mask, qpos, pos_local, pos_kf, native_ref_pos: dict, ks) -> dict:
    """Queries scored only against the confined existing rows."""
    sub = np.flatnonzero(conf_mask)
    rec = {"n_confined": int(len(sub)), "share_confined": float(conf_mask.mean())}
    if len(sub) < max(ks):
        rec["skipped"] = f"fewer than {max(ks)} confined rows"
        return rec
    _, tr = faiss_exact_topk(np.ascontiguousarray(QB, np.float32), np.ascontiguousarray(XB[sub], np.float32), k=max(ks), use_gpu=True)
    rec["local"] = subset_score(qpos, pos_local[sub], tr, ks)
    rec["keep_fine"] = subset_score(qpos, pos_kf[sub], tr, ks)
    rec["native"] = {str(s): subset_score(v["pos_q"], v["pos_ref"][sub], tr, ks) for s, v in native_ref_pos.items()}
    best = {f"k{k}": max(v[f"k{k}"] for v in rec["native"].values()) for k in ks}
    rec["native_best"] = best
    rec["ratio_local"] = {kk: rec["local"][kk] / best[kk] for kk in best}
    rec["ratio_keep_fine"] = {kk: rec["keep_fine"][kk] / best[kk] for kk in best}
    return rec


def ratio_line(rec: dict, nat: dict, settings: dict) -> dict:
    c = settings["r7"]
    r = {k: rec["B_truth"][k]["mean"] / nat[k] for k in ("k15", "k100", "k400")}
    st = rec["stability"]["150"]
    q = r["k15"] >= c["rule_min_ratio"] and r["k100"] >= c["rule_min_ratio"]
    s = st["room_kept"] >= c["rule_min_room_kept_150"] and st["move_median_radii"] < c["rule_max_median_move_radii"]
    return {"ratio15": r["k15"], "ratio100": r["k100"], "ratio400": r["k400"], "room_kept150": st["room_kept"],
            "room_kept2000": rec["stability"]["2000"]["room_kept"], "move_median": st["move_median_radii"],
            "move_p90": st["move_p90_radii"], "nn5_150": st["nn5_rooms_kept"], "nn5_2000": rec["stability"]["2000"]["nn5_rooms_kept"],
            "quality": bool(q), "stability": bool(s), "meets": bool(q and s),
            "clauses": {"ratio15": bool(r["k15"] >= c["rule_min_ratio"]), "ratio100": bool(r["k100"] >= c["rule_min_ratio"]),
                        "room_kept": bool(st["room_kept"] >= c["rule_min_room_kept_150"]),
                        "move": bool(st["move_median_radii"] < c["rule_max_median_move_radii"])}}


def timer() -> float:
    return time.monotonic()


def dumps(x) -> str:
    return json.dumps(x, default=float)
