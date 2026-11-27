"""E4b: post-swap Local Surgery arrivals on the 1M 500-token keep-fine maps (Nomic onto Jina, three
map-A seeds), with the local-surgery frozen recipe (r4_core.apply_arrival_r4, fit_all, margin 0.033).

Batches (A3): same-distribution (100,000 fw500 rows of shards 10-11 in no round-1 role) arriving on the
full post-swap map; new territory (round 2's topical split: rows whose nearest coarse centroid of map A
is in a random 20% of the coarse centroids are withheld; the map is cut by dropping those coarse
centroids and the fine centroids nearest them; keep-fine runs on the cut map; the withheld rows arrive).
The coarse level is transferred like the fine level (members by nearest A coarse centroid, Nomic means)
because the recipe needs coarse centroids in the arriving encoder's space.
Scores: arrivals (10,000 sampled, self excluded) on Nomic truth among all rows vs native Nomic maps of
the same rows (three seeds, best decides); pre-existing rows: round 1's 4,096 queries placed before and
after the arrival, scored against the pre-existing rows only; minting shares; control: arrivals placed
on 15 random centroids.
  python -m experiments.embedding_push_20261126.e4_surgery
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.embedding_push_20261126 import ep_common as C  # noqa: E402
from experiments.embedding_push_20261126 import ep_core as K  # noqa: E402
from experiments.embedding_push_20261126 import ep_data as D  # noqa: E402
from experiments.embedding_push_20261126.e4_embed import r1_to_first5m  # noqa: E402
from experiments.plato_20261126.plato_metrics import l2_normalize  # noqa: E402

TAG = "e4b"
OUT = C.EP_ROOT / "e4" / "e4b"
EXPECTED = {"e4.e4b.same_dist.n": 100000, "e4.e4b.same_dist.shards": [10, 11], "e4.e4b.topical.withheld_frac": 0.20,
            "e4.e4b.score_arrivals_n": 10000, "e4.e4b.familiar_probe_n": 10000, "e4.e4b.native_k_fine": 32768,
            "e4.rule.arrival_min_ratio": 0.90, "e4.rule.existing_max_loss_pts": 0.5, "e4.rule.same_dist_max_on_new": 0.05,
            "common.map_seeds": [42, 43, 44], "common.ks": [15, 100, 400]}
R1 = Path("/data2/latent-basemap-research/plato-20261126")
R5M = Path("/data2/latent-basemap-research/plato-20261126-r5/maps")


def jina_map(s: int) -> dict:
    if s == 42:
        d = R1 / "p1" / "frozen_jina1m_map"
        out = {f: np.load(d / f"{f}.npy") for f in ("c_coarse", "w_coarse", "c_fine", "w_fine")}
        out.update({f: np.load(d / f"{f}.f32.npy") for f in ("pos_ref", "pos_q")})
        return out
    d = R5M / f"fw1m_jina_s{s}"
    return {f: np.load(d / f"{f}.npy") for f in ("c_coarse", "w_coarse", "c_fine", "w_fine", "pos_ref", "pos_q")}


def r1_native_nomic(s: int) -> dict:
    d = R1 / "p1" / f"native_nomic_map_s{s}"
    return {f: np.load(d / f"{f}.f32.npy") for f in ("pos_ref", "pos_q")}


def transfer_level(XA, XB, Cl, Wl):
    memb = K.membership(XA, Cl)
    Cb, keep, cnt = K.transfer_centroids(memb, XB, len(Cl))
    return Cb, np.asarray(Wl, np.float64)[keep], keep, memb


def surgery(X_arr, Cb, Wk, Ccb, Wcb, frozen, tag):
    from experiments.local_surgery_20261123.r4_core import apply_arrival_r4
    from experiments.local_surgery_20261123.surgery_core import compute_centroid_radii_gpu, cut_rooms_kmeans, room_stats
    rad = compute_centroid_radii_gpu(Cb, k=15, tag=f"{tag}-rad")
    k_obs = min(512, max(16, len(Cb) // 64))
    node_room, _ = cut_rooms_kmeans(Wk, np.ones(len(Cb)), k_rooms=k_obs, seed=42)
    _, obs_cen, obs_rad = room_stats(Wk, np.ones(len(Cb)), node_room, k_obs)
    return apply_arrival_r4(X_arr=np.ascontiguousarray(X_arr, np.float32), C_cur=np.ascontiguousarray(Cb, np.float32), W_cur=Wk, rad_cur=rad,
                            C15_t0=np.ascontiguousarray(Ccb, np.float32), W15_t0=Wcb, obs_cen=obs_cen, obs_rad=obs_rad, frozen=frozen,
                            cos1_p01=0.0, seed=42, tag=tag, use_subproc_emeans_threshold=10 ** 9, tmp_dir=OUT / "tmp_surgery")


def arrival_scores(pos_all, X_all, rows, truth_rows, ks):
    ids = K.knn3d_excl_self(rows, pos_all, max(ks))
    from experiments.plato_20261126.plato_metrics import mknn_per_query
    return {f"k{k}": mknn_per_query(ids, truth_rows, k).astype(np.float32) for k in ks}


def main() -> int:
    S, sha = C.load_settings()
    C.assert_constants(S, EXPECTED, TAG)
    emb = C.read_result(C.EP_ROOT / "e4" / "embed_results.json", sha)
    if not emb.get("fw500_alignment_vs_round1", {}).get("passed"):
        raise RuntimeError("HARD STOP: fw500 Nomic embeddings not aligned/complete")
    C.check_all(TAG)
    cfg = S["e4"]["e4b"]; rule = S["e4"]["rule"]; ks = [int(k) for k in S["common"]["ks"]]
    n_boot = int(S["common"]["n_boot"]); seeds = [int(s) for s in S["common"]["map_seeds"]]
    frozen = json.loads(Path(S["assets"]["surgery_frozen"]).read_text())
    p = OUT / "e4b_results.json"
    out = json.loads(p.read_text()) if p.exists() else {"seeds": {}}
    for kk in ("settings_sha256", "settings_used", "timestamp_utc"):
        out.pop(kk, None)
    # ---- rows and vectors
    from experiments.plato_20261126 import r2_common as C2
    r1s = D.settings_r1()
    E = C2.load_fw_encoders(r1s, ("jina", "nomic"))
    XA, XB, QB = E["jina"]["ref"], E["nomic"]["ref"], E["nomic"]["query"]
    n_ref = len(XA)
    spl = np.load(R1 / "p0" / "splits_fw500.npz")
    roles = np.concatenate([spl[r] for r in spl.files if spl[r].ndim == 1])
    roles_mine = r1_to_first5m(S, roles)
    assert (roles_mine >= 0).all()
    sh = {s_["i"]: s_ for s_ in D.fw_shards(S, "fw500", int(S["e4"]["fw500"]["n_rows"]))}
    cand = np.concatenate([np.arange(sh[i]["start"], sh[i]["end"]) for i in cfg["same_dist"]["shards"]])
    cand = np.setdiff1d(cand, roles_mine)
    arr_rows = np.sort(np.random.default_rng(int(cfg["same_dist"]["seed"])).choice(cand, int(cfg["same_dist"]["n"]), replace=False))
    assert len(np.intersect1d(arr_rows, roles_mine)) == 0, "an arrival row is a round-1 role row (in map A)"
    nb = np.load(C.EP_ROOT / "e4" / "fw500" / "nomic.f16.npy", mmap_mode="r")
    XB_arr = l2_normalize(np.asarray(nb[arr_rows], np.float32))
    # the round-1 rows in this campaign's Nomic embedding equal round 1's cache (alignment shown in e4_embed)
    out["same_dist_rows"] = {"n": int(len(arr_rows)), "candidates": int(len(cand)), "shards": cfg["same_dist"]["shards"]}
    rng = np.random.default_rng(int(cfg["same_dist"]["seed"]) + 1)
    sc_arr = np.sort(rng.choice(len(arr_rows), int(cfg["score_arrivals_n"]), replace=False))
    fam = np.sort(rng.choice(n_ref, int(cfg["familiar_probe_n"]), replace=False))
    nnQ = C2.load_native_nn("fw", "nomic")  # round 1: queries vs the 1M reference rows (Nomic), top 2000
    X_all = np.concatenate([XB, XB_arr])
    mb = dict(S["map_builder"])
    with C.gpu_lease("ep-e4b", "E4b: keep-fine + local-surgery arrivals on 1M fw500 maps", vram_gb=20, job_timeout_s=3 * 0.8 * 3600):
        tp = OUT / "truth.npz"
        if tp.exists():
            z = np.load(tp); tr_same, = (z["same"],)
        else:
            tr_same = K.exact_truth_excl_self(n_ref + sc_arr, X_all, max(ks)); C.save_npz(tp, same=tr_same)
        # native Nomic maps on the 1.1M rows (same-distribution batch)
        nat_same = {}
        for s in seeds:
            M = K.build_map(X_all, X_all[:25000], QB, OUT / "maps" / f"native_nomic_1p1m_s{s}", s, mb, int(cfg["native_k_fine"]), None, TAG)
            nat_same[s] = K.summ(arrival_scores(M["pos_ref"], X_all, n_ref + sc_arr, tr_same, ks), n_boot)
        out["native_same"] = nat_same
        C.write_result(p, out, S, sha)
        for sA in seeds:
            key = str(sA)
            if key in out["seeds"] and out["seeds"][key].get("complete"):
                continue
            C.check_all(TAG); C.heartbeat()
            MA = jina_map(sA)
            Cf, Wf = l2_normalize(np.asarray(MA["c_fine"], np.float32)), np.asarray(MA["w_fine"], np.float64)
            Cc, Wc = l2_normalize(np.asarray(MA["c_coarse"], np.float32)), np.asarray(MA["w_coarse"], np.float64)
            rec = {}
            # ----------------- same-distribution batch on the full post-swap map
            Cb, Wk, keep, memb = transfer_level(XA, XB, Cf, Wf)
            Ccb, Wcb, _, _ = transfer_level(XA, XB, Cc, Wc)
            pr = K.place(XB, Cb, Wk); pq_before = K.place(QB, Cb, Wk)
            t0 = time.monotonic()
            r = surgery(XB_arr, Cb, Wk, Ccb, Wcb, frozen, f"ep-same-s{sA}")
            K_prev = len(Cb)
            pq_after = K.place(QB, r["C_next"], r["W_next"])
            pos_all = np.concatenate([pr, r["pos_arr"]]).astype(np.float32)
            arr_sc = arrival_scores(pos_all, X_all, n_ref + sc_arr, tr_same, ks)
            before, after = K.map_score(pq_before, pr, nnQ, ks), K.map_score(pq_after, pr, nnQ, ks)
            I_fam, _ = K.top15(XB[fam], r["C_next"])
            rec["same"] = {"arrivals": K.summ(arr_sc, n_boot), "existing_before": K.summ(before, n_boot), "existing_after": K.summ(after, n_boot),
                           "existing_delta_pts": {kk: float(100 * (after[kk].mean() - before[kk].mean())) for kk in after},
                           "arrivals_on_new": float((r["I15_app"][:, 0] >= K_prev).mean()), "familiar_on_new": float((I_fam[:, 0] >= K_prev).mean()),
                           "new_fine": int(r["meta"]["k_nf_final"]), "new_coarse": int(r["meta"]["k_nc"]), "K_prev": int(K_prev),
                           "surgery_meta": {k: v for k, v in r["meta"].items() if isinstance(v, (int, float, str, bool))}, "surgery_s": round(time.monotonic() - t0, 1)}
            if sA == seeds[0]:
                rr = np.random.default_rng(int(cfg["ctrl_seed"]))
                I_rand = np.stack([rr.choice(len(r["C_next"]), 15, replace=False) for _ in range(len(XB_arr))]).astype(np.int32)
                p_rand = K.place_I15(I_rand, XB_arr, r["C_next"], r["W_next"])
                rec["same"]["ctrl_random_centroids"] = K.summ(arrival_scores(np.concatenate([pr, p_rand]).astype(np.float32), X_all, n_ref + sc_arr, tr_same, ks), n_boot)
            C.log(TAG, f"s{sA} same: arr B15 {rec['same']['arrivals']['k15']['mean']:.2f} dEx15 {rec['same']['existing_delta_pts']['k15']:+.2f} on_new {rec['same']['arrivals_on_new']:.4f}")
            del r
            # ----------------- new territory (topical split, cut map)
            trng = np.random.default_rng(int(cfg["topical"]["seed"]) + sA)
            room = K.membership(XA, Cc)
            kc = len(Cc)
            withheld = np.sort(trng.choice(kc, int(round(cfg["topical"]["withheld_frac"] * kc)), replace=False))
            arr_m = np.isin(room, withheld); nat_idx, arr_idx = np.flatnonzero(~arr_m), np.flatnonzero(arr_m)
            froom = K.membership(Cf, Cc)
            keep_f = ~np.isin(froom, withheld); keep_c = ~np.isin(np.arange(kc), withheld)
            Cb2, Wk2, _, _ = transfer_level(XA[nat_idx], XB[nat_idx], Cf[keep_f], Wf[keep_f])
            Ccb2, Wcb2, _, _ = transfer_level(XA[nat_idx], XB[nat_idx], Cc[keep_c], Wc[keep_c])
            pr2 = K.place(XB[nat_idx], Cb2, Wk2); pqb2 = K.place(QB, Cb2, Wk2)
            t0 = time.monotonic()
            r2 = surgery(XB[arr_idx], Cb2, Wk2, Ccb2, Wcb2, frozen, f"ep-top-s{sA}")
            K2 = len(Cb2)
            pqa2 = K.place(QB, r2["C_next"], r2["W_next"])
            pos2 = np.empty((n_ref, 3), np.float32); pos2[nat_idx] = pr2; pos2[arr_idx] = r2["pos_arr"]
            sc2 = np.sort(trng.choice(arr_idx, min(int(cfg["score_arrivals_n"]), len(arr_idx)), replace=False))
            tr2 = K.exact_truth_excl_self(sc2, XB, max(ks))
            a2 = arrival_scores(pos2, XB, sc2, tr2, ks)
            nat2 = {s: K.summ(arrival_scores(r1_native_nomic(s)["pos_ref"], XB, sc2, tr2, ks), n_boot) for s in seeds}
            trq = K.exact_truth(QB, XB[nat_idx], max(ks))
            b2, a2q = K.map_score(pqb2, pr2, trq, ks), K.map_score(pqa2, pr2, trq, ks)
            fam2 = np.sort(trng.choice(nat_idx, int(cfg["familiar_probe_n"]), replace=False))
            I_f2, _ = K.top15(XB[fam2], r2["C_next"])
            rec["topical"] = {"withheld_coarse": int(len(withheld)), "n_arriving": int(len(arr_idx)), "n_native": int(len(nat_idx)),
                              "arrivals": K.summ(a2, n_boot), "native": nat2, "existing_before": K.summ(b2, n_boot), "existing_after": K.summ(a2q, n_boot),
                              "existing_delta_pts": {kk: float(100 * (a2q[kk].mean() - b2[kk].mean())) for kk in a2q},
                              "arrivals_on_new": float((r2["I15_app"][:, 0] >= K2).mean()), "familiar_on_new": float((I_f2[:, 0] >= K2).mean()),
                              "new_fine": int(r2["meta"]["k_nf_final"]), "new_coarse": int(r2["meta"]["k_nc"]), "K_prev": int(K2),
                              "surgery_meta": {k: v for k, v in r2["meta"].items() if isinstance(v, (int, float, str, bool))}, "surgery_s": round(time.monotonic() - t0, 1)}
            C.log(TAG, f"s{sA} topical: arr B15 {rec['topical']['arrivals']['k15']['mean']:.2f} on_new {rec['topical']['arrivals_on_new']:.3f} false-mint {rec['topical']['familiar_on_new']:.4f}")
            rec["complete"] = True
            out["seeds"][key] = rec
            C.write_result(p, out, S, sha)
            del r2
    # ---- rule (E4b clause), worst seed
    natS = {kk: max(v[kk]["mean"] for v in out["native_same"].values()) for kk in ("k15", "k100", "k400")}
    per = {}
    for sA, rec in out["seeds"].items():
        natT = {kk: max(v[kk]["mean"] for v in rec["topical"]["native"].values()) for kk in ("k15", "k100", "k400")}
        sd, tp_ = rec["same"], rec["topical"]
        rs = {kk: sd["arrivals"][kk]["mean"] / natS[kk] for kk in ("k15", "k100", "k400")}
        rt = {kk: tp_["arrivals"][kk]["mean"] / natT[kk] for kk in ("k15", "k100", "k400")}
        cl_s = K.e4b_clause(rs["k15"], rs["k100"], sd["existing_delta_pts"]["k15"], sd["existing_delta_pts"]["k100"], sd["arrivals_on_new"], rule)
        cl_t = K.e4b_clause(rt["k15"], rt["k100"], tp_["existing_delta_pts"]["k15"], tp_["existing_delta_pts"]["k100"], sd["arrivals_on_new"], rule)
        per[sA] = {"same_ratio": rs, "topical_ratio": rt, "same": cl_s, "topical": cl_t, "meets": bool(cl_s["meets"] and cl_t["meets"])}
    ctrl = out["seeds"][str(seeds[0])]["same"].get("ctrl_random_centroids")
    cr = {kk: ctrl[kk]["mean"] / natS[kk] for kk in ("k15", "k100")} if ctrl else None
    out["rule"] = {"per_seed": per, "meets": bool(len(per) == len(seeds) and all(v["meets"] for v in per.values())),
                   "native_same_denominator": natS, "control_ratio": cr,
                   "control_fails": bool(cr is not None and not (cr["k15"] >= rule["arrival_min_ratio"] and cr["k100"] >= rule["arrival_min_ratio"]))}
    out["complete"] = True
    C.write_result(p, out, S, sha)
    C.log(TAG, "rule", json.dumps({k: v["meets"] for k, v in per.items()}), "meets", out["rule"]["meets"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
