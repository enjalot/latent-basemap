"""Plato round 4, L1: the level at which a layout can be shared (decision test, rule L1 = round 3's U3 per level).

New encoder B on frozen map A (round 1's maps, as round 3's U3). Arms, finest kept level first:
  keep-fine         round 3's `transfer` (A's fine centroids keep members + 3D positions; vectors
                    re-averaged in B; rows placed by the map's rule). No randomness.
  keep-coarse-sN    A's coarse centroids keep members + 3D positions (vectors re-averaged in B);
                    B's own fine centroids (round 1's native e-means, A's fine count, seed N+1000)
                    chained among them by round 1's chain rule; rows placed by the map's rule.
  keep-rooms-sN     A's 150 rooms kept (round 3's 3D cut); inside each room B's own coarse/fine
                    centroids (counts in proportion to the room's share), coarse laid out by round
                    1's top-level UMAP recipe, fine chained, the room's rows placed, and the room's
                    layout scaled/centred to the room's extent on A.
  ctrl-keep-*       the arm with its kept membership permuted across rows (first seed).
  native-sN, native-aligned-sN, A-map (no change)   round 3's references, recomputed.
Scores: round 3's (r3_u3.map_score, r3_u3.Rooms) exactly.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from multiprocessing import get_context

import numpy as np
import torch

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.plato_20261126 import r4_common as R  # noqa: E402  (patches earlier writers first)
from experiments.plato_20261126 import r2_common as C2  # noqa: E402
from experiments.plato_20261126.r3_u3 import Rooms, map_score, native_map, summ, transfer_centroids  # noqa: E402
from experiments.plato_20261126.p1_docking import _plato_gpu_emeans, apply_umeyama_3d, fit_umeyama_3d, place_vectors_on_frozen_map  # noqa: E402
from experiments.plato_20261126.plato_metrics import faiss_exact_topk, l2_normalize  # noqa: E402
from experiments.local_surgery_20261123.surgery_core import place_rows_ms10  # noqa: E402

TAG = "r4_l1"
OUT = R.R4_ROOT / "l1"
CUML_PY = "/data/latent-basemap/cuml_py"
EXPECTED = {
    "r4.l1.seeds": [42, 43, 44],
    "r4.l1.emeans_epochs": 5,
    "r4.l1.fine_seed_offset": 1000,
    "r4.l1.umap": {"n_components": 3, "n_neighbors": 15, "min_dist": 0.1, "metric": "cosine", "init": "spectral"},
    "r4.l1.chain_rfrac": 0.45,
    "r4.l1.chain_K": 15,
    "r4.l1.shuffle_seed": 8128,
    "r4.l1.room_ks": [150, 2000],
    "r4.l1.keep_rooms_k": 150,
    "r4.l1.keep_rooms_coarse_floor": 16,
    "r4.l1.keep_rooms_fine_floor_factor": 2,
    "r4.l1.ks": [15, 100, 400],
    "r4.l1.native_seeds": [42, 43, 44],
    "r4.l1.rule_l1_min_ratio": 0.90,
    "r4.l1.rule_l1_min_room_kept_150": 0.80,
    "r4.l1.rule_l1_max_median_move_radii": 1.0,
    "r4.l1.border_k": 15,
    "r3.u3.shuffle_seed": 8128,
    "r3.u3.room_ks": [150, 2000],
    "p1.primary_anchor_n": 25000,
    "stats.query_n_boot": 1000,
}

_CUML_SNIPPET = r"""
import sys, json, numpy as np
from cuml.manifold import UMAP
inp, outp, seed, nn, md = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
z = np.load(inp)
res = {}
for k in sorted(z.files):
    V = z[k].astype(np.float32)
    Y = UMAP(n_components=3, n_neighbors=min(nn, len(V) - 1), min_dist=md, metric="cosine", random_state=seed, init="spectral").fit_transform(V)
    Y = np.asarray(Y, dtype=np.float64)
    assert np.isfinite(Y).all(), f"non-finite UMAP coords {k}"
    res[k] = Y
np.savez(outp, **res)
print(json.dumps({"n": len(res)}))
"""


def cuml_umap_many(arrays: dict[str, np.ndarray], seed: int, cfg: dict, tag: str) -> dict[str, np.ndarray]:
    tmp = OUT / "tmp"
    inp, outp = tmp / f"{tag}_in.npz", tmp / f"{tag}_out.npz"
    R.save_npz(inp, **arrays)
    R.assert_writable(outp)
    r = subprocess.run([CUML_PY, "-c", _CUML_SNIPPET, str(inp), str(outp), str(seed), str(cfg["n_neighbors"]), str(cfg["min_dist"])],
                       capture_output=True, text=True, env={"OMP_NUM_THREADS": "1", "PATH": "/usr/bin:/bin", "HOME": "/home/enjalot"})
    if r.returncode != 0:
        raise RuntimeError(f"cuML UMAP failed ({tag}): {r.stderr[-3000:]}")
    z = np.load(outp)
    out = {k: z[k] for k in z.files}
    inp.unlink(missing_ok=True); outp.unlink(missing_ok=True)
    if set(out) != set(arrays):
        raise RuntimeError(f"cuML UMAP returned {len(out)} of {len(arrays)} layouts ({tag})")
    return out


def chain(Cf: np.ndarray, Cc: np.ndarray, Wc: np.ndarray, K: int, rfrac: float) -> np.ndarray:
    """Round 1's chain_step (j1.step_place -> t3.place, rfrac 0.45, K 15) through t3.place_all with
    12 single-threaded workers (chain_step itself raises BLAS to 16 threads, over the 12-thread limit)."""
    assert K == 15 and abs(rfrac - 0.45) < 1e-12, "t3.place defaults are K=15, rfrac=0.45"
    _, par = faiss_exact_topk(np.ascontiguousarray(Cf, np.float32), np.ascontiguousarray(Cc, np.float32), k=min(K, len(Cc)), use_gpu=True)
    return np.asarray(place_rows_ms10(par.astype(np.int32), lambda s: np.asarray(Cf[np.asarray(s)], np.float32),
                                      np.asarray(Wc, np.float64), np.asarray(Cc, np.float32), threads=12), np.float64)


def place(X: np.ndarray, Cf: np.ndarray, Wf: np.ndarray) -> np.ndarray:
    p, _, _ = place_vectors_on_frozen_map(np.ascontiguousarray(X, np.float32), np.ascontiguousarray(Cf, np.float32), np.asarray(Wf, np.float64), use_gpu=True)
    return np.asarray(p, np.float32)


# ---------------------------------------------------------------------------------------------
# keep-rooms: per-room local layout (worker pool, single-threaded t3.place)
# ---------------------------------------------------------------------------------------------
_G: dict = {}


def _room_worker(r: int):
    from threadpoolctl import threadpool_limits
    from scipy.spatial import cKDTree
    from experiments.ruler_20261109 import t3
    g = _G
    with threadpool_limits(limits=1):
        Cc, Wc, Cf, par = g["Cc"][r], g["Wc"][r], g["Cf"][r], g["par"][r]
        Wf = t3.place(par, Cf, Wc, Cc, cKDTree(np.unique(Wc, axis=0)), K=15, rfrac=0.45)
        tree_f = cKDTree(np.unique(Wf, axis=0))
        out = []
        for role in ("ref", "q"):
            idx, I15 = g[f"idx_{role}"][r], g[f"I15_{role}"][r]
            if len(idx) == 0:
                out.append(np.zeros((0, 3)))
                continue
            X = g[f"X_{role}"][idx].astype(np.float32)
            out.append(t3.place(I15, X, Wf, Cf, tree_f, K=15, rfrac=0.45))
    return r, Wf, out[0], out[1]


def keep_rooms_layout(XB, QB, lab_ref, lab_q, posA, Kc, Kf, seed, cfg, tag):
    """Returns ref positions, query positions (in-room), union fine centroids + world positions, info."""
    K = int(cfg["keep_rooms_k"])
    n = len(XB)
    floor_c, ff = int(cfg["keep_rooms_coarse_floor"]), int(cfg["keep_rooms_fine_floor_factor"])
    ep, off = int(cfg["emeans_epochs"]), int(cfg["fine_seed_offset"])
    Cc, Cf, par, idx_ref, idx_q, I15r, I15q = {}, {}, {}, {}, {}, {}, {}
    info = {"rooms": 0, "rooms_coarse_floor": 0, "rooms_capped_by_rows": 0, "k_coarse_total": 0, "k_fine_total": 0, "empty_rooms": 0}
    for r in range(K):
        ir = np.flatnonzero(lab_ref == r)
        iq = np.flatnonzero(lab_q == r)
        if len(ir) == 0:
            info["empty_rooms"] += 1
            if len(iq):
                raise RuntimeError(f"room {r} has queries but no reference rows ({tag})")
            continue
        share = len(ir) / n
        kc = max(floor_c, int(round(Kc * share))); kf = max(ff * kc, int(round(Kf * share)))
        if kc == floor_c and int(round(Kc * share)) < floor_c:
            info["rooms_coarse_floor"] += 1
        if kf > len(ir) or kc > len(ir):
            info["rooms_capped_by_rows"] += 1
            kc, kf = min(kc, len(ir)), min(kf, len(ir))
        Xr = np.ascontiguousarray(XB[ir], np.float32)
        Cc[r] = l2_normalize(_plato_gpu_emeans(Xr, kc, seed=seed, epochs=ep, tag=f"{tag}-r{r}-c"))
        Cf[r] = l2_normalize(_plato_gpu_emeans(Xr, kf, seed=seed + off, epochs=ep, tag=f"{tag}-r{r}-f"))
        _, p = faiss_exact_topk(Cf[r], Cc[r], k=min(15, len(Cc[r])), use_gpu=True); par[r] = p.astype(np.int32)
        _, i1 = faiss_exact_topk(Xr, Cf[r], k=min(15, len(Cf[r])), use_gpu=True); I15r[r] = i1.astype(np.int32)
        if len(iq):
            _, i2 = faiss_exact_topk(np.ascontiguousarray(QB[iq], np.float32), Cf[r], k=min(15, len(Cf[r])), use_gpu=True); I15q[r] = i2.astype(np.int32)
        else:
            I15q[r] = np.zeros((0, 15), np.int32)
        idx_ref[r], idx_q[r] = ir, iq
        info["rooms"] += 1; info["k_coarse_total"] += len(Cc[r]); info["k_fine_total"] += len(Cf[r])
    rooms = sorted(Cc)
    if any(len(Cc[r]) < 16 or len(Cf[r]) < 15 for r in rooms):
        raise RuntimeError(f"a room has fewer than 16 coarse or 15 fine centroids ({tag}); K=15 placement undefined")
    lay = cuml_umap_many({f"r{r:04d}": Cc[r] for r in rooms}, seed, cfg["umap"], tag)
    Wc = {r: lay[f"r{r:04d}"] for r in rooms}
    _G.clear(); _G.update(Cc=Cc, Wc=Wc, Cf=Cf, par=par, idx_ref=idx_ref, idx_q=idx_q, I15_ref=I15r, I15_q=I15q, X_ref=XB, X_q=QB)
    pos_ref = np.zeros((n, 3)); pos_q = np.zeros((len(QB), 3))
    Wf_all, Cf_all = [], []
    with get_context("fork").Pool(12) as pool:
        for r, Wf, pr, pq in pool.imap_unordered(_room_worker, rooms):
            ir, iq = idx_ref[r], idx_q[r]
            # similarity transform: rows' mean -> A rows' mean; rows' median distance to mean -> A's
            mA = posA[ir].mean(0); sA = np.median(np.linalg.norm(posA[ir] - mA, axis=1))
            mL = pr.mean(0); sL = np.median(np.linalg.norm(pr - mL, axis=1))
            if not (np.isfinite(sL) and sL > 0):
                raise RuntimeError(f"degenerate local layout in room {r} ({tag})")
            s = sA / sL
            pos_ref[ir] = mA + s * (pr - mL)
            if len(iq):
                pos_q[iq] = mA + s * (pq - mL)
            Wf_all.append(mA + s * (Wf - mL)); Cf_all.append(Cf[r])
    _G.clear()
    return pos_ref.astype(np.float32), pos_q.astype(np.float32), np.concatenate(Cf_all), np.concatenate(Wf_all), info


# ---------------------------------------------------------------------------------------------
def run_pair(pair, A, B, kind, E, settings, sha, out, n_boot):
    cfg = settings["r4"]["l1"]
    ks = [int(k) for k in cfg["ks"]]
    seeds = [int(s) for s in cfg["seeds"]]
    t0 = time.monotonic()
    tmap = C2.load_target_map(settings, A)
    Cf_A = np.ascontiguousarray(l2_normalize(np.asarray(tmap["c_fine"], np.float32)))
    Wf_A = np.asarray(tmap["w_fine"], np.float64)
    Cc_A = np.ascontiguousarray(l2_normalize(np.asarray(tmap["c_coarse"], np.float32)))
    Wc_A = np.asarray(tmap["w_coarse"], np.float64)
    nnA, nnB = C2.load_native_nn(kind, A), C2.load_native_nn(kind, B)
    XA, XB, QB = E[A]["ref"], E[B]["ref"], E[B]["query"]
    n_ref = len(XA)
    assert len(XB) == n_ref and len(tmap["pos_ref"]) == n_ref and len(QB) == len(tmap["pos_q"]) == len(nnB)
    posA, posA_q = tmap["pos_ref"].astype(np.float64), np.asarray(tmap["pos_q"], np.float64)
    _, m1 = faiss_exact_topk(XA, Cf_A, k=1, use_gpu=True)
    memb_f = m1[:, 0].astype(np.int64)
    _, m1c = faiss_exact_topk(XA, Cc_A, k=1, use_gpu=True)
    memb_c = m1c[:, 0].astype(np.int64)
    kf, kc = len(Cf_A), len(Cc_A)
    res = {"pair": pair, "A": A, "B": B, "n_ref": n_ref, "n_query": int(len(QB)), "k_fine": kf, "k_coarse": kc, "arms": {}}
    rooms = {K: Rooms(Wf_A, np.bincount(memb_f, minlength=kf).astype(np.float64), int(K), posA) for K in cfg["room_ks"]}
    res["rooms"] = {str(K): {"k": K, "empty_rooms": r.n_empty, "radius_median": float(np.nanmedian(r.radius))} for K, r in rooms.items()}
    r150 = rooms[int(cfg["keep_rooms_k"])]
    lab_ref = r150.before.astype(np.int64)
    lab_q = r150.room_of(posA_q).astype(np.int64)
    # border split on B's truth: all 15 true nearest reference rows in one 150-room room?
    nb = nnB[:, :int(cfg["border_k"])]
    inside = (lab_ref[nb] == lab_ref[nb][:, :1]).all(1)
    res["border"] = {"n_inside": int(inside.sum()), "n_spanning": int((~inside).sum())}

    def record(arm, qpos, rpos, extra=None, stab=True):
        pqB = map_score(qpos, rpos, nnB, ks); pqA = map_score(qpos, rpos, nnA, ks)
        rec = {"B_truth": summ(pqB, n_boot), "A_truth": summ(pqA, n_boot), **(extra or {})}
        rec["border_B15"] = {"inside": float(100 * pqB["k15"][inside].mean()), "spanning": float(100 * pqB["k15"][~inside].mean())}
        if stab:
            rec["stability"] = {str(K): r.stability(posA, rpos) for K, r in rooms.items()}
        res["arms"][arm] = rec
        R.log(TAG, f"{pair} {arm}: B15 {100 * pqB['k15'].mean():.2f} B100 {100 * pqB['k100'].mean():.2f} A15 {100 * pqA['k15'].mean():.2f}"
                   + (f" kept150 {rec['stability']['150']['room_kept']:.3f} move {rec['stability']['150']['move_median_radii']:.2f}" if stab else "")
                   + f" | border in/span {rec['border_B15']['inside']:.2f}/{rec['border_B15']['spanning']:.2f}")
        out[pair] = res
        R.write_result(OUT / "l1_results.json", out, settings, sha)

    # references (round 3's)
    record("A-map (no change)", posA_q, posA.astype(np.float32))
    for s in cfg["native_seeds"]:
        nbm = native_map(B, int(s))
        record(f"native-s{s}", nbm["pos_q"], nbm["pos_ref"])
        um = fit_umeyama_3d(nbm["pos_anc"][:int(settings["p1"]["primary_anchor_n"])], tmap["pos_anc"][:int(settings["p1"]["primary_anchor_n"])])
        record(f"native-aligned-s{s}", apply_umeyama_3d(nbm["pos_q"], um), apply_umeyama_3d(nbm["pos_ref"], um))
    # keep-fine (= round 3 transfer) and its control
    Cb, keep, cnt = transfer_centroids(memb_f, XB, kf)
    Wk = Wf_A[keep]
    record("keep-fine", place(QB, Cb, Wk), place(XB, Cb, Wk), extra={"centroids_kept": int(len(keep))})
    perm = np.random.default_rng(int(cfg["shuffle_seed"])).permutation(n_ref)
    Cs, keep_s, _ = transfer_centroids(memb_f[perm], XB, kf)
    assert np.array_equal(keep_s, keep)
    record("ctrl-keep-fine", place(QB, Cs, Wk), place(XB, Cs, Wk))
    del Cb, Cs
    # keep-coarse
    Ccb, keep_c, _ = transfer_centroids(memb_c, XB, kc)
    Wc_k = Wc_A[keep_c]
    res["keep_coarse_info"] = {"coarse_kept": int(len(keep_c)), "coarse_empty": int(kc - len(keep_c)), "fine_count": kf}
    Cfb = {}
    for s in seeds:
        R.check_all(TAG)
        Cf_B = l2_normalize(_plato_gpu_emeans(XB, kf, seed=s + int(cfg["fine_seed_offset"]), epochs=int(cfg["emeans_epochs"]), tag=f"{pair}-kc-s{s}"))
        Cfb[s] = Cf_B
        Wf_B = chain(Cf_B, Ccb, Wc_k, int(cfg["chain_K"]), float(cfg["chain_rfrac"]))
        record(f"keep-coarse-s{s}", place(QB, Cf_B, Wf_B), place(XB, Cf_B, Wf_B))
    Ccs, keep_cs, _ = transfer_centroids(memb_c[perm], XB, kc)
    if not np.array_equal(keep_cs, keep_c):
        raise RuntimeError("shuffled coarse membership changed the kept set")
    Wf_S = chain(Cfb[seeds[0]], Ccs, Wc_k, int(cfg["chain_K"]), float(cfg["chain_rfrac"]))
    record("ctrl-keep-coarse", place(QB, Cfb[seeds[0]], Wf_S), place(XB, Cfb[seeds[0]], Wf_S))
    del Cfb
    # keep-rooms
    for s in seeds + ["ctrl"]:
        R.check_all(TAG)
        if s == "ctrl":
            rng = np.random.default_rng(int(cfg["shuffle_seed"]))
            lr, lq, sd, arm = lab_ref[rng.permutation(n_ref)], lab_q[rng.permutation(len(lab_q))], seeds[0], "ctrl-keep-rooms"
        else:
            lr, lq, sd, arm = lab_ref, lab_q, int(s), f"keep-rooms-s{s}"
        pr, pq, Cf_all, Wf_all, info = keep_rooms_layout(XB, QB, lr, lq, posA, kc, kf, sd, cfg, f"{pair}-{arm}")
        record(arm, pq, pr, extra={"keep_rooms_info": info})
        if s != "ctrl":
            pq_g = place(QB, Cf_all, Wf_all)
            record(f"{arm}-globalq", pq_g, pr, stab=False)
    res["wall_s"] = round(time.monotonic() - t0, 1)
    out[pair] = res
    R.write_result(OUT / "l1_results.json", out, settings, sha)


def rules(out, settings):
    cfg = settings["r4"]["l1"]
    seeds = cfg["seeds"]
    rr = {}
    for pair, res in out.items():
        if not isinstance(res, dict) or "arms" not in res:
            continue
        arms = res["arms"]
        nat = {k: max(arms[f"native-s{s}"]["B_truth"][k]["mean"] for s in cfg["native_seeds"]) for k in ("k15", "k100", "k400")}

        def line(a):
            r15 = arms[a]["B_truth"]["k15"]["mean"] / nat["k15"]; r100 = arms[a]["B_truth"]["k100"]["mean"] / nat["k100"]
            st = arms[a]["stability"]["150"]
            q = r15 >= cfg["rule_l1_min_ratio"] and r100 >= cfg["rule_l1_min_ratio"]
            s = st["room_kept"] >= cfg["rule_l1_min_room_kept_150"] and st["move_median_radii"] < cfg["rule_l1_max_median_move_radii"]
            return {"ratio15": r15, "ratio100": r100, "ratio400": arms[a]["B_truth"]["k400"]["mean"] / nat["k400"],
                    "room_kept150": st["room_kept"], "move_median": st["move_median_radii"], "quality": bool(q), "stability": bool(s), "meets": bool(q and s)}

        levels = {"keep-fine": ["keep-fine"], "keep-coarse": [f"keep-coarse-s{s}" for s in seeds], "keep-rooms": [f"keep-rooms-s{s}" for s in seeds]}
        lv = {}
        for g, members in levels.items():
            if not all(m in arms for m in members):
                continue
            per = {m: line(m) for m in members}
            ctrl = line(f"ctrl-{g}")
            lv[g] = {"per_seed": per, "meets": bool(all(p["meets"] for p in per.values())),
                     "quality_all_seeds": bool(all(p["quality"] for p in per.values())),
                     "control": ctrl, "control_fails": not ctrl["meets"], "control_fails_quality": not ctrl["quality"]}
        order = [g for g in cfg["levels_fine_to_coarse"] if g in lv]
        finest = next((g for g in order if lv[g]["meets"]), None)
        nal = {f"native-aligned-s{s}": line(f"native-aligned-s{s}") for s in cfg["native_seeds"]}
        rr[pair] = {"native_denominator": nat, "levels": lv, "finest_passing": finest,
                    "native_aligned": nal, "native_aligned_fails": bool(not any(v["meets"] for v in nal.values())),
                    "a_map_unchanged": line("A-map (no change)"),
                    "a_map_fails": not line("A-map (no change)")["meets"]}
    return rr


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="*", default=None)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    settings, sha = R.load_r4_settings()
    R.assert_constants(settings, EXPECTED, TAG)
    n_boot = int(settings["stats"]["query_n_boot"])
    R.check_all(TAG)
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "l1_results.json"
    out = json.loads(p.read_text()) if p.exists() else {}
    if out and out.get("settings_sha256") not in (None, sha):
        raise R.SettingsMismatchError(f"existing l1_results.json ran under {out.get('settings_sha256')}, now {sha}")
    for kk in ("settings_sha256", "settings_used", "timestamp_utc", "rules", "complete"):
        out.pop(kk, None)
    pairs = [x for x in settings["r4"]["l1"]["pairs"] if a.pairs is None or x[0] in a.pairs]
    t0 = time.monotonic()
    with R.gpu_lease("r4-l1", "round 4 L1: keep-fine / keep-coarse / keep-rooms layouts, placement", vram_gb=20):
        for kind in ("fw", "m2"):
            todo = [x for x in pairs if x[3] == kind and not (x[0] in out and "wall_s" in out[x[0]])]
            if not todo:
                continue
            if kind == "fw":
                encs = tuple(sorted({e for x in todo for e in (x[1], x[2])}))
                E = C2.load_fw_encoders(settings, encs)
            else:
                E = C2.load_m2_encoders(settings)
            for pair, A, B, _ in todo:
                run_pair(pair, A, B, kind, E, settings, sha, out, n_boot)
            del E
    out["rules"] = rules(out, settings)
    out["complete"] = all(x[0] in out and "wall_s" in out[x[0]] for x in settings["r4"]["l1"]["pairs"])
    R.write_result(p, out, settings, sha)
    R.ledger({"step": "l1_process", "accounting": "step", "wall_h": round((time.monotonic() - t0) / 3600, 4)})
    R.log(TAG, json.dumps({k: v["finest_passing"] for k, v in out["rules"].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
