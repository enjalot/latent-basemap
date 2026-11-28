"""E4a (5M-row keep-fine swap) and E4c (room and landmark survival), for one arm.

  fw120 (production arm, A3): saved MiniLM frozen maps (K_fine 65,536, ~76 rows per centroid) -> Nomic
  fw500 (favourable arm):    saved Jina frozen maps (K_fine 131,072, ~38 rows per centroid) -> Nomic
Rows: the first 5,000,000 of the corpus; 10,000 query rows held out of the maps; anchors are 25,000 map
rows. Every map uses round 1's quick recipe (e-means levels, UMAP top, chain), not the production
trained top network. Arms per map-A seed: A-map (no change), native-aligned (Umeyama on anchors, three
B seeds), keep-fine (round 3's transfer: members by nearest A fine centroid in A's vectors, centroid
vector = L2 mean of members' B vectors, empty centroids dropped, every row placed by the map's rule),
ctrl-shuffled-membership (first seed).
  python -m experiments.embedding_push_20261126.e4_scale --arm fw120
"""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time

import numpy as np

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.embedding_push_20261126 import ep_common as C  # noqa: E402
from experiments.embedding_push_20261126 import ep_core as K  # noqa: E402
from experiments.embedding_push_20261126 import ep_data as D  # noqa: E402
from experiments.plato_20261126.plato_metrics import l2_normalize  # noqa: E402

TAG = "e4"
OUT = C.EP_ROOT / "e4"
EXPECTED = {"e4.fw500.k_fine": 131072, "e4.fw120.k_fine": 65536, "e4.fw500.n_query": 10000, "e4.fw120.n_query": 10000,
            "u3_rule.min_ratio": 0.90, "u3_rule.min_room_kept_150": 0.75, "u3_rule.continuity_room_kept_150": 0.80,
            "u3_rule.max_median_move_radii": 1.0, "common.map_seeds": [42, 43, 44], "common.shuffle_seed": 8128,
            "common.anchor_n": 25000, "e4.e4c.jaccard_line": 0.80, "e4.e4c.shift_line_radii": 0.25, "e4.e4c.exemplars_k": 10,
            "e4.e4c.exemplar_line": 0.5, "map_builder.k_coarse": 2048}


def split(S, arm):
    c = S["e4"][arm]
    p = OUT / arm / "split.npz"
    if not p.exists():
        n = int(c["n_rows"])
        rng = np.random.default_rng(int(c["query_seed"]))
        q = np.sort(rng.choice(n, int(c["n_query"]), replace=False))
        ref = np.setdiff1d(np.arange(n), q)
        anc = np.sort(rng.choice(len(ref), int(S["common"]["anchor_n"]), replace=False))
        C.save_npz(p, ref=ref, query=q, anchor_pos=anc)
    z = np.load(p)
    assert len(np.intersect1d(z["ref"], z["query"])) == 0, "map rows and query rows overlap"
    return z["ref"], z["query"], z["anchor_pos"]


def load_vectors(S, arm, ref, q):
    c = S["e4"][arm]
    sh = D.fw_shards(S, arm, int(c["n_rows"]))
    t0 = time.monotonic()
    A = {"ref": D.saved_vectors(sh, arm, ref), "q": D.saved_vectors(sh, arm, q)}
    nb = np.load(OUT / arm / "nomic.f16.npy", mmap_mode="r")
    B = {"ref": np.empty((len(ref), 768), np.float32), "q": l2_normalize(np.asarray(nb[q], np.float32))}
    for a in range(0, len(ref), 1 << 20):
        B["ref"][a:a + (1 << 20)] = l2_normalize(np.asarray(nb[ref[a:a + (1 << 20)]], np.float32))
    C.log(TAG, f"{arm}: vectors loaded in {time.monotonic() - t0:.0f}s (A {A['ref'].shape}, B {B['ref'].shape})")
    return A, B


def room_survival(rooms: K.Rooms, posA, posN, k_ex: int) -> dict:
    """E4c per room: member Jaccard, 3D centroid shift in radii, top-k exemplars nearest the center."""
    from scipy.spatial import cKDTree
    rA, rN = rooms.room_of(posA), rooms.room_of(posN)
    k = rooms.k
    inter = np.bincount(rA[rA == rN], minlength=k).astype(np.float64)
    nA, nN = np.bincount(rA, minlength=k).astype(np.float64), np.bincount(rN, minlength=k).astype(np.float64)
    jac = inter / np.maximum(nA + nN - inter, 1)
    def cen(pos, lab):
        out = np.zeros((k, 3))
        for d in range(3):
            out[:, d] = np.bincount(lab, weights=np.asarray(pos[:, d], np.float64), minlength=k) / np.maximum(np.bincount(lab, minlength=k), 1)
        return out
    shift = np.linalg.norm(cen(posA, rA) - cen(posN, rN), axis=1) / rooms.radius
    _, eA = cKDTree(np.asarray(posA, np.float64)).query(rooms.center_cut, k=k_ex, workers=K.THREADS)
    _, eN = cKDTree(np.asarray(posN, np.float64)).query(rooms.center_cut, k=k_ex, workers=K.THREADS)
    ex = np.array([len(np.intersect1d(eA[r], eN[r])) / k_ex for r in range(k)])
    ok = (nA > 0) & np.isfinite(shift)
    return {"rooms": int(ok.sum()), "jaccard": jac[ok], "shift_radii": shift[ok], "exemplar_overlap": ex[ok]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["fw120", "fw500"])
    a = ap.parse_args()
    arm = a.arm
    S, sha = C.load_settings()
    C.assert_constants(S, EXPECTED, f"{TAG}-{arm}")
    emb = C.read_result(OUT / "embed_results.json", sha)
    if not emb.get(arm, {}).get("complete"):
        raise RuntimeError(f"HARD STOP: Nomic embeddings for {arm} not complete")
    if arm == "fw500" and not emb.get("fw500_alignment_vs_round1", {}).get("passed"):
        raise RuntimeError("HARD STOP: fw500 Nomic alignment vs round 1 not passed")
    C.check_all(TAG)
    c = S["e4"][arm]; rule = S["u3_rule"]; mb = dict(S["map_builder"]); e4c = S["e4"]["e4c"]
    ks = [int(k) for k in S["common"]["ks"]]; n_boot = int(S["common"]["n_boot"]); seeds = [int(s) for s in S["common"]["map_seeds"]]
    p = OUT / arm / "e4a_results.json"
    out = json.loads(p.read_text()) if p.exists() else {"arms": {}, "per_seed": {}}
    for kk in ("settings_sha256", "settings_used", "timestamp_utc"):
        out.pop(kk, None)
    ref, q, anc = split(S, arm)
    A, B = load_vectors(S, arm, ref, q)
    out.update({"arm": arm, "A": c["A"], "B": c["B"], "n_ref": int(len(ref)), "n_query": int(len(q)), "k_fine": int(c["k_fine"]),
                "rows_per_centroid": float(len(ref) / int(c["k_fine"]))})
    forecast_h = 1.2 if arm == "fw500" else 0.9
    with C.gpu_lease(f"ep-e4a-{arm}", f"E4a {arm}: 5M maps, truth, keep-fine swaps", vram_gb=22, job_timeout_s=3 * forecast_h * 3600):
        tp = OUT / arm / "truth.npz"
        if tp.exists():
            z = np.load(tp); nnA, nnB = z["A"], z["B"]
        else:
            nnA = K.exact_truth(A["q"], A["ref"], int(S["common"]["truth_k"])); nnB = K.exact_truth(B["q"], B["ref"], int(S["common"]["truth_k"]))
            C.save_npz(tp, A=nnA, B=nnB)

        def record(name, qpos, rpos, rooms=None, posA=None, extra=None):
            rec = {"B_truth": K.summ(K.map_score(qpos, rpos, nnB, ks), n_boot), "A_truth": K.summ(K.map_score(qpos, rpos, nnA, ks), n_boot), **(extra or {})}
            if rooms is not None:
                rec["stability"] = {str(k): r.stability(posA, rpos) for k, r in rooms.items()}
            out["arms"][name] = rec
            C.write_result(p, out, S, sha)
            C.log(TAG, f"{arm} {name}: B15 {rec['B_truth']['k15']['mean']:.2f} B100 {rec['B_truth']['k100']['mean']:.2f}"
                  + (f" kept150 {rec['stability']['150']['room_kept']:.3f} move {rec['stability']['150']['move_median_radii']:.2f}" if rooms else ""))

        natB = {}
        for s in seeds:
            t0 = time.monotonic()
            natB[s] = K.build_map(B["ref"], B["ref"][anc], B["q"], OUT / arm / "maps" / f"native_{c['B']}_s{s}", s, mb, int(c["k_fine"]), int(c["k_coarse"]), TAG)
            out.setdefault("build_s", {})[f"native_{c['B']}_s{s}"] = round(time.monotonic() - t0, 1)
            if f"native-s{s}" not in out["arms"]:
                record(f"native-s{s}", natB[s]["pos_q"], natB[s]["pos_ref"])
            C.check_all(TAG); C.heartbeat()
        from experiments.plato_20261126.p1_docking import apply_umeyama_3d, fit_umeyama_3d
        for i, sA in enumerate(seeds):
            if f"keep-fine@A{sA}" in out["arms"] and (i > 0 or f"ctrl-shuffled-membership@A{sA}" in out["arms"]):
                continue
            C.check_all(TAG); C.heartbeat()
            t0 = time.monotonic()
            MA = K.build_map(A["ref"], A["ref"][anc], A["q"], OUT / arm / "maps" / f"frozen_{c['A']}_s{sA}", sA, mb, int(c["k_fine"]), int(c["k_coarse"]), TAG)
            out.setdefault("build_s", {})[f"frozen_{c['A']}_s{sA}"] = round(time.monotonic() - t0, 1)
            Cf = np.ascontiguousarray(MA["c_fine"], np.float32); Wf = np.asarray(MA["w_fine"], np.float64)
            posA = MA["pos_ref"].astype(np.float64)
            k = len(Cf)
            memb = K.membership(A["ref"], Cf)
            rooms = {int(K_): K.Rooms(Wf, np.bincount(memb, minlength=k).astype(np.float64), int(K_), posA) for K_ in S["common"]["room_ks"]}
            out["per_seed"][str(sA)] = {"k_fine": k, "rooms": {str(K_): {"empty": r.n_empty, "radius_median": float(np.nanmedian(r.radius))} for K_, r in rooms.items()}}
            record(f"A-map-s{sA}", MA["pos_q"], MA["pos_ref"].astype(np.float32), rooms, posA)
            for s in seeds:
                um = fit_umeyama_3d(natB[s]["pos_anc"], MA["pos_anc"])
                record(f"native-aligned-s{s}@A{sA}", apply_umeyama_3d(natB[s]["pos_q"], um), apply_umeyama_3d(natB[s]["pos_ref"], um), rooms, posA)
            # keep-fine: the swap's own cost
            t1 = time.monotonic()
            Cb, keep, cnt = K.transfer_centroids(memb, B["ref"], k)
            Wk = Wf[keep]
            pr = K.place(B["ref"], Cb, Wk); pq_ = K.place(B["q"], Cb, Wk)
            swap_s = time.monotonic() - t1
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2
            out["per_seed"][str(sA)]["keep_fine_info"] = {"centroids_kept": int(len(keep)), "centroids_empty": int(k - len(keep)),
                                                        "members_median": float(np.median(cnt[keep])), "swap_wall_s": round(swap_s, 1),
                                                        "process_max_rss_gib": round(rss, 2),
                                                        "native_rebuild_wall_s": out["build_s"].get(f"native_{c['B']}_s{sA}")}
            C.save_npz(OUT / arm / "coords" / f"keepfine_A{sA}.npz", pos_ref=pr.astype(np.float32), pos_q=pq_.astype(np.float32),
                       posA_ref=MA["pos_ref"].astype(np.float32), memb=memb.astype(np.int32))
            record(f"keep-fine@A{sA}", pq_, pr, rooms, posA)
            # E4c on this seed
            surv = {}
            for K_, r in rooms.items():
                rs = room_survival(r, posA, pr, int(e4c["exemplars_k"]))
                surv[str(K_)] = {"rooms": rs["rooms"], "share_jaccard_ge_line": float((rs["jaccard"] >= e4c["jaccard_line"]).mean()),
                                 "share_shift_lt_line": float((rs["shift_radii"] < e4c["shift_line_radii"]).mean()),
                                 "share_exemplars_ge_line": float((rs["exemplar_overlap"] >= e4c["exemplar_line"]).mean()),
                                 "jaccard_median": float(np.median(rs["jaccard"])), "shift_median_radii": float(np.median(rs["shift_radii"])),
                                 "exemplar_overlap_median": float(np.median(rs["exemplar_overlap"]))}
            out["per_seed"][str(sA)]["e4c"] = surv
            C.log(TAG, f"{arm} E4c A{sA}", json.dumps(surv))
            if i == 0:
                perm = np.random.default_rng(int(S["common"]["shuffle_seed"])).permutation(len(memb))
                Cs, keep_s, _ = K.transfer_centroids(memb[perm], B["ref"], k)
                assert np.array_equal(keep_s, keep)
                record(f"ctrl-shuffled-membership@A{sA}", K.place(B["q"], Cs, Wk), K.place(B["ref"], Cs, Wk), rooms, posA)
                del Cs
            del Cb, MA, rooms
    # rule lines
    nat = {kk: max(out["arms"][f"native-s{s}"]["B_truth"][kk]["mean"] for s in seeds) for kk in ("k15", "k100", "k400")}

    def line(name):
        r = out["arms"][name]
        st = r["stability"]["150"]
        L = K.u3_line(r["B_truth"]["k15"]["mean"] / nat["k15"], r["B_truth"]["k100"]["mean"] / nat["k100"], st["room_kept"], st["move_median_radii"], rule)
        L.update({"ratio400": r["B_truth"]["k400"]["mean"] / nat["k400"], "room_kept2000": r["stability"]["2000"]["room_kept"],
                  "move_p90": st["move_p90_radii"]})
        return L
    per = {str(s): line(f"keep-fine@A{s}") for s in seeds}
    ctrl = line(f"ctrl-shuffled-membership@A{seeds[0]}")
    nal = {nm: line(nm) for nm in out["arms"] if nm.startswith("native-aligned-")}
    amap = {nm: line(nm) for nm in out["arms"] if nm.startswith("A-map-s")}
    out["rule"] = {"native_denominator": nat, "per_seed": per, "worst": K.worst_of(per), "control": ctrl,
                   "control_fails_quality": not ctrl["quality"], "control_fails": not ctrl["meets"],
                   "native_aligned_fails_stability": bool(all(not v["stability"] for v in nal.values())),
                   "a_map_fails": bool(all(not v["meets"] for v in amap.values())), "a_map": amap,
                   "baseline_can_fail": "the A-map (no change) arm keeps every row by construction; it can fail only on quality"}
    out["complete"] = True
    C.write_result(p, out, S, sha)
    C.log(TAG, f"{arm} rule", json.dumps(out["rule"]["worst"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
