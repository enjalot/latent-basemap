"""Separately written CPU check of headline numbers (numpy matmuls for exact truth, scipy cKDTree for
3D neighbours and rooms; shares only the saved coordinates and positions with the GPU pipeline).

  E4a production arm, map-A seed 42: keep-fine B15 and B100 (Nomic truth), rows kept at 150 rooms.
  E1: zero-translator caption_original six-room share at 150 rooms on one map, recomputed from the
      saved per-query hits' inputs is not possible without positions, so E1 is checked on B100.
Writes check_cpu.json. CPU only, 8 threads.
  python -m experiments.embedding_push_20261126.ep_check_cpu --what e4a
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "6"  # the GPU job beside it keeps the rest of the 8-thread allowance
import numpy as np  # noqa: E402

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.embedding_push_20261126 import ep_common as C  # noqa: E402


def unit(x):
    x = np.asarray(x, np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def topk_cpu(Q, R, k, block=50000):
    best_s = np.full((len(Q), k), -np.inf, np.float32); best_i = np.zeros((len(Q), k), np.int64)
    for a in range(0, len(R), block):
        s = Q @ R[a:a + block].T
        ii = np.argpartition(-s, k - 1, axis=1)[:, :k]
        ss = np.take_along_axis(s, ii, 1)
        cs = np.concatenate([best_s, ss], 1); ci = np.concatenate([best_i, ii + a], 1)
        o = np.argpartition(-cs, k - 1, axis=1)[:, :k]
        best_s = np.take_along_axis(cs, o, 1); best_i = np.take_along_axis(ci, o, 1)
        print(time.strftime("%H:%M:%S"), f"truth block {a:,}", flush=True)
    return best_i


def overlap(a, b, k):
    return np.array([len(np.intersect1d(x[:k], y[:k])) / k for x, y in zip(a, b)])


def e4a(S):
    from scipy.spatial import cKDTree
    from sklearn.cluster import KMeans
    arm = "fw120"
    z = np.load(C.EP_ROOT / "e4" / arm / "split.npz"); ref, q = z["ref"], z["query"]
    nb = np.load(C.EP_ROOT / "e4" / arm / "nomic.f16.npy", mmap_mode="r")
    Q = unit(nb[q]); R = np.empty((len(ref), 768), np.float32)
    for a in range(0, len(ref), 1 << 20):
        R[a:a + (1 << 20)] = unit(nb[ref[a:a + (1 << 20)]])
    tr = topk_cpu(Q, R, 100)
    # order the top-100 by similarity (needed for top-15)
    sims = np.einsum("qd,qkd->qk", Q, R[tr]); tr = np.take_along_axis(tr, np.argsort(-sims, 1), 1)
    del R
    c = np.load(C.EP_ROOT / "e4" / arm / "coords" / "keepfine_A42.npz")
    tree = cKDTree(c["pos_ref"].astype(np.float64))
    _, nn3 = tree.query(c["pos_q"].astype(np.float64), k=100, workers=6)
    b15, b100 = 100 * overlap(nn3, tr, 15).mean(), 100 * overlap(nn3, tr, 100).mean()
    M = C.EP_ROOT / "e4" / arm / "maps" / "frozen_minilm_s42"
    Wf = np.load(M / "w_fine.npy")
    mass = np.bincount(c["memb"], minlength=len(Wf)).astype(np.float64)
    keep = mass > 0
    km = KMeans(n_clusters=150, n_init=2, random_state=0, max_iter=100).fit(Wf[keep], sample_weight=mass[keep])
    t2 = cKDTree(km.cluster_centers_)
    before = t2.query(c["posA_ref"].astype(np.float64), k=1, workers=6)[1]; after = t2.query(c["pos_ref"].astype(np.float64), k=1, workers=6)[1]
    kept = float((before == after).mean())
    stored = C.read_result(C.EP_ROOT / "e4" / arm / "e4a_results.json")["arms"]["keep-fine@A42"]
    return {"arm": arm, "seed": 42, "B15_cpu": b15, "B15_stored": stored["B_truth"]["k15"]["mean"], "B100_cpu": b100, "B100_stored": stored["B_truth"]["k100"]["mean"],
            "kept150_cpu": kept, "kept150_stored": stored["stability"]["150"]["room_kept"]}


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--what", default="e4a")
    a = ap.parse_args()
    S, sha = C.load_settings()
    p = C.EP_ROOT / "check_cpu.json"
    out = json.loads(p.read_text()) if p.exists() else {}
    for kk in ("settings_sha256", "settings_used", "timestamp_utc"):
        out.pop(kk, None)
    if a.what == "e4a":
        out["e4a"] = e4a(S)
    print(json.dumps(out, indent=1))
    C.write_result(p, out, S, sha)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
