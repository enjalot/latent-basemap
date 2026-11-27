"""Round 3 V1 self-check with separately written scoring code (not used by any page table).

Re-places V1's saved docked captions (seed 42) with the map's rule, then recomputes the six-room
shares with code that shares nothing with r3_map19's scoring: rooms' centers via pandas groupby,
nearest map row via sklearn KDTree on the raw 3D frame, five nearest rooms via sklearn. Writes
v1/check_v1_s42.json and prints the comparison with v1_results.json.
"""
from __future__ import annotations

import json
import sys

import numpy as np

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.plato_20261126 import r3_common as R  # noqa: E402


def main() -> int:
    import pandas as pd
    from sklearn.neighbors import NearestNeighbors
    from experiments.plato_20261126.p1_docking import place_vectors_on_frozen_map
    settings, sha = R.load_r3_settings()
    M = R.MAP19
    raw = np.load(M / "map" / "raw.f32.npy")
    rows = np.load(M / "rows.npy")
    sp = np.load(R.R1_ROOT / "p5_pre" / "monet250k_split.npz")
    pool = np.load(R.R1_ROOT / "cache" / "monet250k_pool20m_row_idx.i64.npy")
    true = np.searchsorted(rows, pool[sp["test_idx"]])
    D = np.load(R.R3_ROOT / "v1" / "docked_test_s42.npz")["v"].astype(np.float32)
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    cf = np.load(M / "levels" / "18" / "centroids.npy").astype(np.float32)
    cf /= np.linalg.norm(cf, axis=1, keepdims=True)
    with R.gpu_lease("r3-check-v1", "round 3 V1 self-check placement", vram_gb=8):
        pos, _, _ = place_vectors_on_frozen_map(D, cf, np.load(M / "map" / "world-18.npy").astype(np.float64), use_gpu=True)
    from sklearn.neighbors import KDTree
    kt = KDTree(np.asarray(raw, np.float64), leaf_size=40)
    _, nr = kt.query(np.asarray(pos, np.float64), k=1)
    nr = nr[:, 0]
    res = {}
    v1 = json.loads((R.R3_ROOT / "v1" / "v1_results.json").read_text())
    for lv, f in (("e150", "labels-emeans150.i32.npy"), ("l2", "labels-l2.i32.npy")):
        lab = np.load(M / f)
        df = pd.DataFrame({"r": lab, "x": raw[:, 0], "y": raw[:, 1], "z": raw[:, 2]})
        cen = df.groupby("r")[["x", "y", "z"]].mean().sort_index()
        nn = NearestNeighbors(n_neighbors=6).fit(cen.values)
        _, six = nn.kneighbors(cen.values)
        ids = cen.index.values
        six_ids = ids[six]
        troom, lroom = lab[true], lab[nr]
        rowpos = {r: i for i, r in enumerate(ids)}
        tpos = np.array([rowpos[r] for r in troom])
        hit_six = np.array([lroom[i] in set(six_ids[tpos[i]]) for i in range(len(true))])
        res[lv] = {"room": float(100 * (lroom == troom).mean()), "six": float(100 * hit_six.mean()),
                   "v1_room": v1["arms"]["translate-place-s42"][f"{lv}_room"]["mean"], "v1_six": v1["arms"]["translate-place-s42"][f"{lv}_six"]["mean"]}
    out = {"seed": 42, "scores": res, "note": "separately written scoring; six-room = room + its 5 nearest rooms by center (sklearn includes self as first neighbour)"}
    R.write_result(R.R3_ROOT / "v1" / "check_v1_s42.json", out, settings, sha)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
