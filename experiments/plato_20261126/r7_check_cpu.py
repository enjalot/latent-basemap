"""Round 7: separately written CPU check of M2's headline numbers on qwen3_onto_jina, Jina map seed 42
(keep-fine-local, m = frozen m; keep-fine beside). Numpy matmuls instead of faiss/torch for membership,
centroid means, confined and unconfined top-15; cKDTree instead of the GPU 3D search for the map
score. Shares only the map's placement routine (place_rows_ms10) and the room cut (r3_u3.Rooms).
Saves the confined coordinates. No GPU."""
from __future__ import annotations

import json
import sys
import time

import numpy as np

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.plato_20261126 import r7_common as R  # noqa: E402
from experiments.plato_20261126 import r2_common as C2  # noqa: E402
from experiments.plato_20261126 import r5_r1  # noqa: E402
from experiments.plato_20261126.r3_u3 import Rooms  # noqa: E402

R.repatch_imported()
TAG = "r7_check_cpu"


def topk_rows(X, C, k, chunk=8192):
    I = np.empty((len(X), k), np.int64)
    for a in range(0, len(X), chunk):
        s = X[a:a + chunk] @ C.T
        p = np.argpartition(-s, k - 1, axis=1)[:, :k]
        o = np.argsort(-np.take_along_axis(s, p, 1), axis=1, kind="stable")
        I[a:a + chunk] = np.take_along_axis(p, o, 1)
    return I


def score(qpos, rpos, truth, k):
    from scipy.spatial import cKDTree
    _, ids = cKDTree(rpos).query(qpos, k=k, workers=12)
    return float(np.mean([len(np.intersect1d(ids[i], truth[i, :k])) / k for i in range(len(qpos))]) * 100)


def main() -> int:
    from experiments.local_surgery_20261123.surgery_core import place_rows_ms10
    from scipy.spatial import cKDTree
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=12)  # main-process BLAS at the round's 12-thread limit (placement workers stay single-threaded)
    settings, sha = R.load_r7_settings()
    m = int(settings["r7"]["m2"]["m_frozen"])
    t0 = time.monotonic()
    E = C2.load_fw_encoders(settings, ("jina", "qwen3"))
    XA = E["jina"]["ref"]; XB = E["qwen3"]["ref"]; QB = E["qwen3"]["query"]
    nnB = C2.load_native_nn("fw", "qwen3")
    tm = r5_r1.round1_map("frozen_jina1m_map")
    Cf = tm["c_fine"].astype(np.float32); Cf /= np.linalg.norm(Cf, axis=1, keepdims=True)
    Wf = tm["w_fine"].astype(np.float64); posA = tm["pos_ref"].astype(np.float64)
    R.log(TAG, "loaded"); memb = topk_rows(XA, Cf, 1)[:, 0]; R.log(TAG, "membership")
    k = len(Cf)
    cnt = np.bincount(memb, minlength=k); keep = np.flatnonzero(cnt > 0)
    order = np.argsort(memb, kind="stable"); starts = np.searchsorted(memb[order], keep)
    Cb = np.add.reduceat(XB[order].astype(np.float64), starts, axis=0).astype(np.float32); Cb /= np.linalg.norm(Cb, axis=1, keepdims=True)
    Wk = Wf[keep]; anchor = np.searchsorted(keep, memb)
    _, N = cKDTree(Wk).query(Wk, k=m, workers=12); N = np.asarray(N)
    I15 = np.empty((len(XB), 15), np.int64)
    for a in range(0, len(XB), 1024):
        cand = N[anchor[a:a + 1024]]
        s = np.einsum("bmd,bd->bm", Cb[cand], XB[a:a + 1024])
        o = np.argsort(-s, axis=1, kind="stable")[:, :15]
        I15[a:a + 1024] = np.take_along_axis(cand, o, 1)
    R.log(TAG, "confined lists"); Iu = topk_rows(XB, Cb, 15); Iq = topk_rows(QB, Cb, 15); R.log(TAG, "unconfined lists")
    pl = lambda I, X: np.asarray(place_rows_ms10(I.astype(np.int32), lambda r: np.asarray(X[np.asarray(r)], np.float32), Wk, Cb, threads=12), np.float32)
    pos_loc, pos_kf, qpos = pl(I15, XB), pl(Iu, XB), pl(Iq, QB)
    R.log(TAG, "placed"); nat = max(score(r5_r1.round1_map(f"native_qwen3_map_s{s}")["pos_q"], r5_r1.round1_map(f"native_qwen3_map_s{s}")["pos_ref"], nnB, 15) for s in (42, 43, 44))
    rooms = Rooms(Wf, cnt.astype(np.float64), 150, posA)
    out = {"m": m, "B15_local": score(qpos, pos_loc, nnB, 15), "B15_keep_fine": score(qpos, pos_kf, nnB, 15), "native_best_B15": nat,
           "room_kept150_local": rooms.stability(posA, pos_loc)["room_kept"], "room_kept150_keep_fine": rooms.stability(posA, pos_kf)["room_kept"],
           "confined_share": float((I15 != Iu).any(1).mean())}
    out["ratio15_local"] = out["B15_local"] / nat; out["ratio15_keep_fine"] = out["B15_keep_fine"] / nat
    d = json.loads((R.R7_ROOT / "m2" / "m2_results.json").read_text())
    a = d["qwen3_onto_jina"]["arms"]
    out["stored"] = {"B15_local": a[f"local-m{m}@A42"]["B_truth"]["k15"]["mean"], "B15_keep_fine": a["keep-fine@A42"]["B_truth"]["k15"]["mean"],
                     "room_kept150_local": a[f"local-m{m}@A42"]["stability"]["150"]["room_kept"], "confined_share": a[f"local-m{m}@A42"]["confine"]["confined_share"]}
    out["max_abs_diff_pts"] = max(abs(out["B15_local"] - out["stored"]["B15_local"]), abs(out["B15_keep_fine"] - out["stored"]["B15_keep_fine"]),
                                  100 * abs(out["room_kept150_local"] - out["stored"]["room_kept150_local"]), 100 * abs(out["confined_share"] - out["stored"]["confined_share"]))
    out["wall_s"] = round(time.monotonic() - t0, 1)
    R.save_npz(R.R7_ROOT / "m2" / "coords" / f"qwen3_onto_jina_local-m{m}_A42.npz", pos_ref=pos_loc, pos_q=qpos)
    R.write_result(R.R7_ROOT / "m2" / "check_cpu.json", out, settings, sha)
    R.log(TAG, json.dumps({k: v for k, v in out.items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
