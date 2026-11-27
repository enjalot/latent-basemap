"""E2: within-family vision keep-fine (decision test, rule E2 = round 3's U3 at kept150 >= 0.75, both
directions of at least one pair, worst of three map-A seeds).

Encoders on the same thumbnails (A4): dinov2_giant, dinov2_base, clip_b32, clip_l14 (L2 of each model's
own output). Labelled extra: the stored full-resolution vectors (random-2m dino-substrate ViT-g/14,
clip-substrate B/32) paired with the thumbnail B/14 and L/14. Maps: 500,000 rows, K_fine 16,384, round
1's quick recipe, seeds 42-44; queries: the next 10,000 rows. Diagnostics (measurement): neighbour
agreement at 15 and at 1% of the pool, AMI over the seed ceiling at K = 16,384, linear CKA.
  python -m experiments.embedding_push_20261126.e2_vision
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.embedding_push_20261126 import ep_common as C  # noqa: E402
from experiments.embedding_push_20261126 import ep_core as K  # noqa: E402
from experiments.plato_20261126.plato_metrics import l2_normalize, mknn_per_query  # noqa: E402

TAG = "e2"
OUT = C.EP_ROOT / "e2"
EXPECTED = {"e2.n_map": 500000, "e2.n_query": 10000, "e2.k_fine": 16384, "e2.k_coarse": 2048,
            "e2.pairs": [["dinov2_giant", "dinov2_base"], ["clip_l14", "clip_b32"]], "u3_rule.min_room_kept_150": 0.75,
            "u3_rule.min_ratio": 0.90, "common.map_seeds": [42, 43, 44], "common.shuffle_seed": 8128}


def load(S, name, n_map, n_q):
    if name.endswith("_stored"):
        a = S["assets"]["random2m_dino"] if name.startswith("dinov2") else S["assets"]["random2m_clip"]
        X = np.load(a, mmap_mode="r")
        V = l2_normalize(np.asarray(X[:n_map + n_q], np.float32))
    else:
        V = l2_normalize(np.load(OUT / "emb" / f"{name}.f16.npy").astype(np.float32))
    return {"ref": V[:n_map], "q": V[n_map:n_map + n_q]}


def linear_cka(X, Y):
    """Round 5 R2's linear CKA (r5_r2.linear_cka), copied to avoid importing round 5's module (it
    re-points TMPDIR at round 5's folder)."""
    import torch
    X = torch.from_numpy(np.asarray(X, np.float64)).cuda(); Y = torch.from_numpy(np.asarray(Y, np.float64)).cuda()
    X = X - X.mean(0, keepdim=True); Y = Y - Y.mean(0, keepdim=True)
    xy = torch.linalg.matrix_norm(X.T @ Y) ** 2
    xx = torch.linalg.matrix_norm(X.T @ X); yy = torch.linalg.matrix_norm(Y.T @ Y)
    return float(xy / (xx * yy))


def main() -> int:
    S, sha = C.load_settings()
    C.assert_constants(S, EXPECTED, TAG)
    emb = C.read_result(OUT / "embed_results.json", sha)
    if not emb.get("complete"):
        raise RuntimeError("HARD STOP: E2 embeddings incomplete")
    C.check_all(TAG)
    cfg = S["e2"]; rule = S["u3_rule"]; mb = dict(S["map_builder"])
    ks = [int(k) for k in S["common"]["ks"]]; n_boot = int(S["common"]["n_boot"]); seeds = [int(s) for s in S["common"]["map_seeds"]]
    n_map, n_q = int(cfg["n_map"]), int(cfg["n_query"])
    have = set(emb["embedded"]["models"])
    encs = [m for m in ("dinov2_giant", "dinov2_base", "clip_b32", "clip_l14") if m in have] + ["dinov2_giant_stored", "clip_b32_stored"]
    directions = []  # (name, A, B, arm)
    for big, small in cfg["pairs"]:
        if big in have and small in have:
            directions += [(f"{big}_onto_{small}", small, big, "thumbnails"), (f"{small}_onto_{big}", big, small, "thumbnails")]
    for thumb, stored in (("dinov2_base", "dinov2_giant_stored"), ("clip_l14", "clip_b32_stored")):
        if thumb in have:
            directions += [(f"{stored}_onto_{thumb}", thumb, stored, "stored-extra"), (f"{thumb}_onto_{stored}", stored, thumb, "stored-extra")]
    p = OUT / "e2_results.json"
    out = json.loads(p.read_text()) if p.exists() else {"directions": {}}
    for kk in ("settings_sha256", "settings_used", "timestamp_utc"):
        out.pop(kk, None)
    out["skipped_models"] = emb.get("skipped", {})
    E = {e: load(S, e, n_map, n_q) for e in encs}
    anc = np.arange(0, n_map, n_map // 25000)[:25000]
    from experiments.plato_20261126.p1_docking import apply_umeyama_3d, fit_umeyama_3d
    with C.gpu_lease("ep-e2", "E2: 500K vision maps (6 encoders x 3 seeds), keep-fine both directions", vram_gb=16, job_timeout_s=3 * 1.0 * 3600):
        truth = {e: K.exact_truth(E[e]["q"], E[e]["ref"], int(S["common"]["truth_k"])) for e in encs}
        maps = {}
        for e in encs:
            for s in seeds:
                maps[(e, s)] = K.build_map(E[e]["ref"], E[e]["ref"][anc], E[e]["q"], OUT / "maps" / f"{e}_s{s}", s, mb, int(cfg["k_fine"]), int(cfg["k_coarse"]), TAG)
            C.heartbeat(); C.check_all(TAG)
        out["native"] = {e: {str(s): K.summ(K.map_score(maps[(e, s)]["pos_q"], maps[(e, s)]["pos_ref"], truth[e], ks), n_boot) for s in seeds} for e in encs}
        C.write_result(p, out, S, sha)
        for name, A, B, arm in directions:
            if name in out["directions"] and out["directions"][name].get("complete"):
                continue
            C.heartbeat(); C.check_all(TAG)
            rec = {"A": A, "B": B, "arm": arm, "arms": {}, "per_seed": {}}
            nat = {kk: max(out["native"][B][str(s)][kk]["mean"] for s in seeds) for kk in ("k15", "k100", "k400")}
            rec["native_denominator"] = nat
            for i, sA in enumerate(seeds):
                MA = maps[(A, sA)]
                Cf = l2_normalize(np.asarray(MA["c_fine"], np.float32)); Wf = np.asarray(MA["w_fine"], np.float64)
                posA = MA["pos_ref"].astype(np.float64)
                memb = K.membership(E[A]["ref"], Cf)
                rooms = {int(k): K.Rooms(Wf, np.bincount(memb, minlength=len(Cf)).astype(np.float64), int(k), posA) for k in S["common"]["room_ks"]}

                def rec_arm(nm, qpos, rpos):
                    r = {"B_truth": K.summ(K.map_score(qpos, rpos, truth[B], ks), n_boot), "A_truth": K.summ(K.map_score(qpos, rpos, truth[A], ks), n_boot),
                         "stability": {str(k): rr.stability(posA, rpos) for k, rr in rooms.items()}}
                    st = r["stability"]["150"]
                    r["line"] = K.u3_line(r["B_truth"]["k15"]["mean"] / nat["k15"], r["B_truth"]["k100"]["mean"] / nat["k100"], st["room_kept"], st["move_median_radii"], rule)
                    r["line"].update({"ratio400": r["B_truth"]["k400"]["mean"] / nat["k400"], "room_kept2000": r["stability"]["2000"]["room_kept"], "move_p90": st["move_p90_radii"]})
                    rec["arms"][nm] = r
                    C.log(TAG, f"{name} {nm}: r15 {r['line']['ratio15']:.3f} r100 {r['line']['ratio100']:.3f} kept {st['room_kept']:.3f} move {st['move_median_radii']:.2f}")
                rec_arm(f"A-map-s{sA}", MA["pos_q"], MA["pos_ref"])
                Cb, keep, cnt = K.transfer_centroids(memb, E[B]["ref"], len(Cf))
                Wk = Wf[keep]
                pr, pq_ = K.place(E[B]["ref"], Cb, Wk), K.place(E[B]["q"], Cb, Wk)
                rec["per_seed"][str(sA)] = {"centroids_kept": int(len(keep)), "members_median": float(np.median(cnt[keep]))}
                C.save_npz(OUT / "coords" / f"{name}_A{sA}.npz", pos_ref=pr.astype(np.float32), pos_q=pq_.astype(np.float32))
                rec_arm(f"keep-fine@A{sA}", pq_, pr)
                for s in seeds:
                    um = fit_umeyama_3d(maps[(B, s)]["pos_anc"], MA["pos_anc"])
                    rec_arm(f"native-aligned-s{s}@A{sA}", apply_umeyama_3d(maps[(B, s)]["pos_q"], um), apply_umeyama_3d(maps[(B, s)]["pos_ref"], um))
                if i == 0:
                    perm = np.random.default_rng(int(S["common"]["shuffle_seed"])).permutation(len(memb))
                    Cs, _, _ = K.transfer_centroids(memb[perm], E[B]["ref"], len(Cf))
                    rec_arm(f"ctrl-shuffled-membership@A{sA}", K.place(E[B]["q"], Cs, Wk), K.place(E[B]["ref"], Cs, Wk))
            per = {str(s): rec["arms"][f"keep-fine@A{s}"]["line"] for s in seeds}
            rec["rule"] = {"per_seed": per, "worst": K.worst_of(per),
                           "control_fails_quality": not rec["arms"][f"ctrl-shuffled-membership@A{seeds[0]}"]["line"]["quality"],
                           "native_aligned_fails_stability": bool(all(not v["line"]["stability"] for k, v in rec["arms"].items() if k.startswith("native-aligned"))),
                           "a_map_meets": bool(all(rec["arms"][f"A-map-s{s}"]["line"]["meets"] for s in seeds))}
            rec["complete"] = True
            out["directions"][name] = rec
            C.write_result(p, out, S, sha)
        # diagnostics (measurement)
        from experiments.plato_20261126 import p2_scale_horizon as P2
        from experiments.plato_20261126.p1_docking import _plato_gpu_emeans
        diag = out.get("diagnostics", {})
        kp = max(15, n_map // 100)
        labs = {}
        for big, small in cfg["pairs"] + [["dinov2_giant_stored", "dinov2_base"], ["clip_b32_stored", "clip_l14"]]:
            key = f"{big}|{small}"
            if key in diag or big not in E or small not in E:
                continue
            a15 = mknn_per_query(truth[big], truth[small], 15).mean()
            from experiments.plato_20261126.plato_metrics import faiss_exact_topk
            _, ba = faiss_exact_topk(E[big]["q"][:2000], E[big]["ref"], k=kp, use_gpu=True, batch_size=256)
            _, bb = faiss_exact_topk(E[small]["q"][:2000], E[small]["ref"], k=kp, use_gpu=True, batch_size=256)
            a1 = float(mknn_per_query(ba, bb, kp).mean())
            for e in (big, small):
                for s in (42, 43):
                    if (e, s) not in labs:
                        Cl = l2_normalize(_plato_gpu_emeans(E[e]["ref"], int(cfg["k_fine"]), seed=s, epochs=5, tag=f"e2-ami-{e}-{s}"))
                        labs[(e, s)] = K.membership(E[e]["ref"], Cl).astype(np.int32)
            am = {"sameA": P2.compute_ari_ami(labs[(big, 42)], labs[(big, 43)], seed=1)["ami"], "sameB": P2.compute_ari_ami(labs[(small, 42)], labs[(small, 43)], seed=2)["ami"],
                  "cross": float(np.mean([P2.compute_ari_ami(labs[(big, sa)], labs[(small, sb)], seed=7 + sa * 10 + sb)["ami"] for sa in (42, 43) for sb in (42, 43)]))}
            sel = np.arange(0, n_map, n_map // 20000)[:20000]
            diag[key] = {"nbr15": float(a15), "nbr1pct": a1, "k_1pct": kp, "ami_cross": am["cross"], "ami_same_big": am["sameA"], "ami_same_small": am["sameB"],
                         "ami_ratio": float(am["cross"] / max(0.5 * (am["sameA"] + am["sameB"]), 1e-12)), "cka": linear_cka(E[big]["ref"][sel], E[small]["ref"][sel])}
            out["diagnostics"] = diag
            C.write_result(p, out, S, sha)
            C.log(TAG, "diag", key, json.dumps(diag[key]))
    thumb = [n for n, (_, _, _, arm) in zip([d[0] for d in directions], directions) if arm == "thumbnails"]
    pairs_met = {}
    for big, small in cfg["pairs"]:
        d1, d2 = f"{big}_onto_{small}", f"{small}_onto_{big}"
        if d1 in out["directions"] and d2 in out["directions"]:
            pairs_met[f"{big}|{small}"] = {"up": out["directions"][d1]["rule"]["worst"]["meets"], "down": out["directions"][d2]["rule"]["worst"]["meets"],
                                           "both": bool(out["directions"][d1]["rule"]["worst"]["meets"] and out["directions"][d2]["rule"]["worst"]["meets"]),
                                           "both_at_080": bool(out["directions"][d1]["rule"]["worst"]["meets_at_080"] and out["directions"][d2]["rule"]["worst"]["meets_at_080"])}
    out["rule_e2"] = {"pairs": pairs_met, "met": bool(any(v["both"] for v in pairs_met.values())),
                      "met_at_080": bool(any(v["both_at_080"] for v in pairs_met.values())), "thumb_directions": thumb,
                      "controls_fail_quality": bool(all(out["directions"][d]["rule"]["control_fails_quality"] for d in out["directions"])),
                      "native_aligned_fail_stability": bool(all(out["directions"][d]["rule"]["native_aligned_fails_stability"] for d in out["directions"]))}
    out["complete"] = True
    C.write_result(p, out, S, sha)
    C.log(TAG, "rule E2", json.dumps(out["rule_e2"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
