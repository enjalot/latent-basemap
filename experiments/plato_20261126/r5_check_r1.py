"""Plato round 5: separately written CPU check of R1's key numbers from the saved coordinates.

For a few configuration/seed pairs: the B15 map score with sklearn's exact 3D neighbours and Python
sets (R1 used a GPU torch kNN and a vectorised overlap), and rows kept in their 150-room room with a
NumPy argmin over the saved room centres (R1 used a cKDTree). Writes r1/coords/check_cpu.json.
"""
from __future__ import annotations

import json
import sys

import numpy as np

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.plato_20261126 import r5_common as R  # noqa: E402

CASES = [("qwen3_onto_jina", "42", "fw1m", "qwen3", "jina"), ("bge_onto_minilm", "42", "fw120", "bge", "minilm"),
         ("minilm_onto_bge", "44", "fw120", "minilm", "bge"), ("nomic_onto_minilm", "43", "fw120", "nomic", "minilm")]


def main() -> int:
    from sklearn.neighbors import NearestNeighbors
    from experiments.plato_20261126 import r2_common as C2
    settings, sha = R.load_r5_settings()
    r1 = json.loads((R.R5_ROOT / "r1" / "r1_results.json").read_text())
    out = {}
    for name, s, kind, B, A in CASES:
        z = np.load(R.R5_ROOT / "r1" / "coords" / f"{name}_A{s}.npz")
        truth = C2.load_native_nn("fw", B) if kind == "fw1m" else np.load(R.R5_ROOT / "r1" / "truth" / f"{kind}_{B}_top400.i32.npy")
        nn = NearestNeighbors(n_neighbors=15, algorithm="kd_tree", n_jobs=8).fit(z["pos_ref"].astype(np.float64))
        _, ids = nn.kneighbors(z["pos_q"].astype(np.float64))
        b15 = 100 * np.mean([len(set(a.tolist()) & set(t[:15].tolist())) / 15 for a, t in zip(ids, truth)])
        C = z["room_centers150"]; P = z["pos_ref"].astype(np.float64)
        after = np.concatenate([np.argmin(((P[a:a + 200000, None, :] - C[None]) ** 2).sum(-1), 1) for a in range(0, len(P), 200000)])
        pA = np.load(R.R1_ROOT / "p1" / "frozen_jina1m_map" / "pos_ref.f32.npy") if (kind == "fw1m" and s == "42") else np.load(R.R5_ROOT / "maps" / f"{kind}_{A}_s{s}" / "pos_ref.npy")
        PA = pA.astype(np.float64)
        before = np.concatenate([np.argmin(((PA[a:a + 200000, None, :] - C[None]) ** 2).sum(-1), 1) for a in range(0, len(PA), 200000)])
        kept = float((after == before).mean())
        st = r1[name]["arms"][f"keep-fine@A{s}"]
        out[f"{name}@A{s}"] = {"B15_cpu": float(b15), "B15_r1": st["B_truth"]["k15"]["mean"], "room_kept_cpu": kept,
                               "room_kept_r1": st["stability"]["150"]["room_kept"]}
        print(name, s, json.dumps(out[f"{name}@A{s}"]), flush=True)
    R.write_result(R.R5_ROOT / "r1" / "coords" / "check_cpu.json", out, settings, sha)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
