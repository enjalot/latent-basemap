"""Plato round 5: persist `keep-fine` coordinates for every R1 configuration and map seed, and check
that re-running the (deterministic) swap reproduces r1_results.json's scores.

R1 scored in-process and did not save the swapped positions; this re-runs `keep-fine` exactly as
r5_r1.run_pair does (same functions, same inputs), saves reference/query positions and the 150-room
centres, and records the difference to the stored scores. A later rescoring needs no GPU.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.plato_20261126 import r5_common as R  # noqa: E402
from experiments.plato_20261126 import r4_l1  # noqa: E402
from experiments.plato_20261126.r3_u3 import Rooms, map_score, transfer_centroids  # noqa: E402
from experiments.plato_20261126.r5_r1 import CONFIG_PAIRS, Data, get_map, EXPECTED as R1_EXPECTED  # noqa: E402
from experiments.plato_20261126.plato_metrics import faiss_exact_topk, l2_normalize  # noqa: E402

R.repatch_imported()
TAG = "r5_coords"
OUT = R.R5_ROOT / "r1" / "coords"


def main() -> int:
    torch.backends.cuda.matmul.allow_tf32 = False
    settings, sha = R.load_r5_settings()
    R.assert_constants(settings, R1_EXPECTED, TAG)
    r1 = json.loads((R.R5_ROOT / "r1" / "r1_results.json").read_text())
    if r1["settings_sha256"] != sha:
        raise R.SettingsMismatchError("r1_results.json ran under another freeze")
    cfg = settings["r5"]["r1"]
    R.check_all(TAG)
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"pairs": {}}
    t0 = time.monotonic()
    data = {}
    with R.gpu_lease("r5-coords", "round 5: re-run keep-fine to persist coordinates", vram_gb=16):
        for c in ("a", "b", "c", "d"):
            for name, A, B, kind, _ in CONFIG_PAIRS[c]:
                for k in list(data):
                    if k != kind:
                        del data[k]
                D = data.setdefault(kind, Data(kind, settings))
                D.drop((A, B))
                EA, EB = D.enc(A), D.enc(B)
                nnB = D.truth(B, int(cfg["truth_k"]))
                for sA in cfg["a_map_seeds"]:
                    R.heartbeat("r5-coords")
                    tmap = get_map(D, A, int(sA), cfg["map_builder"])
                    Cf = np.ascontiguousarray(l2_normalize(np.asarray(tmap["c_fine"], np.float32)))
                    Wf = np.asarray(tmap["w_fine"], np.float64)
                    posA = tmap["pos_ref"].astype(np.float64)
                    _, m1 = faiss_exact_topk(EA["ref"], Cf, k=1, use_gpu=True)
                    memb = m1[:, 0].astype(np.int64)
                    Cb, keep, _ = transfer_centroids(memb, EB["ref"], len(Cf))
                    pr, pq = r4_l1.place(EB["ref"], Cb, Wf[keep]), r4_l1.place(EB["query"], Cb, Wf[keep])
                    rooms = Rooms(Wf, np.bincount(memb, minlength=len(Cf)).astype(np.float64), 150, posA)
                    st = rooms.stability(posA, pr)
                    sc = map_score(pq, pr, nnB, [15, 100])
                    stored = r1[name]["arms"][f"keep-fine@A{sA}"]
                    rec = {"B15": float(100 * sc["k15"].mean()), "B100": float(100 * sc["k100"].mean()), "room_kept150": st["room_kept"],
                           "stored_B15": stored["B_truth"]["k15"]["mean"], "stored_B100": stored["B_truth"]["k100"]["mean"],
                           "stored_room_kept150": stored["stability"]["150"]["room_kept"]}
                    rec["max_abs_diff_pts"] = max(abs(rec["B15"] - rec["stored_B15"]), abs(rec["B100"] - rec["stored_B100"]),
                                                  100 * abs(rec["room_kept150"] - rec["stored_room_kept150"]))
                    p = OUT / f"{name}_A{sA}.npz"
                    R.save_npz(p, pos_ref=pr.astype(np.float32), pos_q=pq.astype(np.float32), room_centers150=rooms.center_cut,
                               room_before150=rooms.before.astype(np.int32), room_radius150=rooms.radius)
                    res["pairs"][f"{name}@A{sA}"] = rec
                    R.log(TAG, f"{name}@A{sA}", json.dumps(rec))
                    R.write_result(OUT / "coords_check.json", res, settings, sha)
    res["max_abs_diff_pts"] = max(v["max_abs_diff_pts"] for v in res["pairs"].values())
    res["wall_s"] = round(time.monotonic() - t0, 1)
    R.write_result(OUT / "coords_check.json", res, settings, sha)
    R.log(TAG, "max abs diff (points)", res["max_abs_diff_pts"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
