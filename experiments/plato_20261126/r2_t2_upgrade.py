"""Plato round 2, T2: upgrading a frozen map to a second encoder through a translator (rules U1, U2).

Two splits of round 1's reference pool (frozen manifest):
  random  - a random half of the pool arrives only through the arriving encoder (round 1's design)
  topical - the rows of a random 20% of the target map's coarse rooms arrive only through the
            arriving encoder; the target map is cut to the centroids outside those rooms
            (fine centroids whose nearest coarse centroid is withheld are removed), so the
            arriving territory is new to the map, which is the case surgery was built for.
The translator is refitted on the non-arriving rows of the pairs pool only (arrivals are never
trained on, and the gallery-only rows stay out of training as in T1).

Arms: append; surgery-r4 (local-surgery R4 as frozen, margin 0.033); surgery-docked (same recipe,
margin recalibrated on docked-familiar rows of the random split: smallest grid margin at which
under 5% of them end on new centroids; frozen before the topical split); native-rebuild (the
arriving encoder's own round-1 map, ceiling for arriving queries).
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.plato_20261126 import r2_common as C  # noqa: E402
from experiments.plato_20261126 import r2_t1_translators as T  # noqa: E402
from experiments.plato_20261126.plato_metrics import (  # noqa: E402
    apply_ridge_rescaled,
    apply_whitened_procrustes,
    bootstrap_mean_ci,
    faiss_exact_topk,
    l2_normalize,
    mknn_per_query,
    paired_bootstrap_diff_ci,
)

TAG = "r2_t2"
OUT = C.R2_ROOT / "t2"

EXPECTED = {
    "r2.t2.random_arrive_frac": 0.5,
    "r2.t2.topical_withheld_room_frac": 0.2,
    "r2.t2.cross_cohort_band": [0.2, 0.8],
    "r2.t2.margin_grid": [0.033, 0.04, 0.05, 0.06, 0.07, 0.08, 0.1, 0.12, 0.15, 0.2, 0.3],
    "r2.t2.false_mint_max": 0.05,
    "r2.t2.rule_u1_min_ratio": 0.85,
    "r2.t2.rule_u1_max_native_drop_pts": 1.0,
    "r2.t2.rule_u2_min_gain_pts": 3.0,
    "r2.t2.rule_u2_max_native_drop_pts": 0.5,
    "r2.t2.ks": [15, 100, 400],
    "r2.t1.seeds": [42, 43, 44],
    "p1.surgery_fit_all_margin": 0.033,
}


def knn3d(q: np.ndarray, ref: np.ndarray, k: int) -> np.ndarray:
    """Exact 3D Euclidean top-k on GPU (round 1's score_3d_queries search, returning ids)."""
    R = torch.from_numpy(np.ascontiguousarray(ref, np.float32)).cuda()
    Q = torch.from_numpy(np.ascontiguousarray(q, np.float32)).cuda()
    out = np.empty((len(Q), k), np.int64)
    CH = 1 << 19
    for q0 in range(0, len(Q), 256):
        qb = Q[q0:q0 + 256]
        bd = torch.full((len(qb), k), float("inf"), device="cuda"); bi = torch.zeros((len(qb), k), dtype=torch.long, device="cuda")
        for a in range(0, len(R), CH):
            r = R[a:a + CH]
            d = ((qb[:, None, :] - r[None, :, :]) ** 2).sum(-1)
            dv, di = torch.topk(d, min(k, len(r)), dim=1, largest=False)
            cd = torch.cat([bd, dv], 1); ci = torch.cat([bi, di + a], 1)
            bd, s = torch.topk(cd, k, dim=1, largest=False); bi = torch.gather(ci, 1, s)
        out[q0:q0 + 256] = bi.cpu().numpy()
    del R, Q
    return out


def map_scores(qpos, ref_pos, truth, ks, sel=None) -> dict[str, np.ndarray]:
    ids = knn3d(qpos if sel is None else qpos[sel], ref_pos, max(ks))
    tr = truth if sel is None else truth[sel]
    return {f"k{k}": mknn_per_query(ids, tr, k).astype(np.float32) for k in ks}


def summ(pq: dict[str, np.ndarray], n_boot: int) -> dict[str, Any]:
    return {k: bootstrap_mean_ci(100 * v, n_boot=n_boot, seed=7) for k, v in pq.items()}


def place(X, Cf, Wf):
    from experiments.plato_20261126.p1_docking import place_vectors_on_frozen_map
    pos, i15, _ = place_vectors_on_frozen_map(np.ascontiguousarray(X, np.float32), Cf, Wf, use_gpu=True)
    return pos, i15


def build_manifest(pair: str, settings, n_ref: int, Yref: np.ndarray, tmap: dict) -> dict[str, np.ndarray]:
    cfg = settings["r2"]["t2"]
    p = OUT / f"manifest_{pair}.npz"
    if not p.exists():
        rng = np.random.default_rng(int(cfg["manifest_seed"]))
        rand_arr = np.zeros(n_ref, bool)
        rand_arr[rng.choice(n_ref, size=int(round(cfg["random_arrive_frac"] * n_ref)), replace=False)] = True
        _, room = faiss_exact_topk(Yref, l2_normalize(tmap["c_coarse"]), k=1, use_gpu=True)
        room = room[:, 0].astype(np.int64)
        kc = len(tmap["c_coarse"])
        withheld = np.sort(rng.choice(kc, size=int(round(cfg["topical_withheld_room_frac"] * kc)), replace=False))
        top_arr = np.isin(room, withheld)
        _, froom = faiss_exact_topk(l2_normalize(tmap["c_fine"]), l2_normalize(tmap["c_coarse"]), k=1, use_gpu=True)
        froom = froom[:, 0].astype(np.int64)
        C.assert_writable(p); p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(p, random_arrive=rand_arr, topical_arrive=top_arr, row_room=room, withheld_rooms=withheld,
                 fine_room=froom)
    return dict(np.load(p))


def train_split_translator(pair_ctx: T.PairCtx, arrive_mask: np.ndarray, settings, probe, seed: int, split: str, arm_kind: str):
    """Translator (or closed form) refit on pairs-pool rows that do not arrive."""
    cfg = settings["r2"]["t1"]
    po = pair_ctx.man["pairs_order"]
    pos = np.sort(po[~arrive_mask[po]])
    assert not arrive_mask[pos].any(), "translator would train on arriving rows"
    assert len(np.intersect1d(pos, pair_ctx.man["gallery_only"])) == 0, "translator would train on gallery-only rows"
    X, Y = pair_ctx.Xs["ref"][pos], pair_ctx.Ys["ref"][pos]
    M = T.moments(X, Y)
    ridge = T.ridge_from_moments(M, pair_ctx.Xs["val"], pair_ctx.Ys["val"], list(cfg["ridge_alphas"]))
    meta = {"n_pairs": int(len(pos)), "split": split, "seed": seed, "arm": arm_kind}
    if arm_kind == "whitened-procrustes":
        m = T.whitened_from_moments(M, float(cfg["whitened_eps"]))
        return (lambda Z: apply_whitened_procrustes(Z, m)), meta
    if arm_kind == "ridge-rescaled":
        return (lambda Z: apply_ridge_rescaled(Z, ridge)), meta
    model, tm = T.train_translator(X, Y, pair_ctx.Xs["val"], probe, ridge, cfg["chosen_loss"], seed, cfg, "full",
                                   cent=(torch.from_numpy(pair_ctx.cf).cuda().to(torch.bfloat16) if cfg["chosen_loss"] == "centroid" else None),
                                   tau_c=settings["r2"]["t2"].get("centroid_tau"))
    meta.update({k: v for k, v in tm.items() if k != "history"})
    return (lambda Z: T.dock_np(model, Z)), meta


def run_surgery(D_arr, Cf, Wf, Cc, Wc, margin: float, tag: str, settings) -> dict[str, Any]:
    from experiments.plato_20261126.p1_docking import _patch_local_surgery_guards
    from experiments.local_surgery_20261123.r4_core import apply_arrival_r4
    from experiments.local_surgery_20261123.surgery_core import compute_centroid_radii_gpu, cut_rooms_kmeans, room_stats
    frozen = json.loads(Path(settings["assets"]["surgery_frozen_settings"]).read_text())
    frozen = dict(frozen, fit_all_margin=float(margin))
    with _patch_local_surgery_guards():
        rad = compute_centroid_radii_gpu(Cf, k=15, tag=f"r2-{tag}-rad")
        k_obs = min(512, max(16, len(Cf) // 64))
        node_room, _ = cut_rooms_kmeans(Wf, np.ones(len(Cf)), k_rooms=k_obs, seed=42)
        _, obs_cen, obs_rad = room_stats(Wf, np.ones(len(Cf)), node_room, k_obs)
        res = apply_arrival_r4(X_arr=np.ascontiguousarray(D_arr, np.float32), C_cur=Cf, W_cur=Wf, rad_cur=rad,
                               C15_t0=Cc, W15_t0=Wc, obs_cen=obs_cen, obs_rad=obs_rad, frozen=frozen, cos1_p01=0.0,
                               seed=42, tag=f"r2-{tag}", use_subproc_emeans_threshold=10 ** 9, tmp_dir=OUT / "tmp_surgery")
    return res


def pass1_new_share_by_margin(D_arr, Cf, grid, settings) -> dict[str, float]:
    """fit_all pass-1 recruitment (rows kept for new centroids) as a function of margin, using
    r4's own candidate fit (same k, seed, epochs) and candidate statistics."""
    from experiments.plato_20261126.p1_docking import _patch_local_surgery_guards
    from experiments.local_surgery_20261123.r3_c4_whole_recipe import _gpu_emeans
    from experiments.local_surgery_20261123.r4_core import compute_fit_all_candidates_stats
    frozen = json.loads(Path(settings["assets"]["surgery_frozen_settings"]).read_text())
    n = len(D_arr)
    k_cand = max(16, int(round(n / 64.0)))
    with _patch_local_surgery_guards():
        Cc = _gpu_emeans(np.ascontiguousarray(D_arr, np.float32), k_cand, seed=20268000 + 42 * 100, epochs=5, tag="r2-cal-cand")
    s_ex, _ = faiss_exact_topk(D_arr, Cf, k=1, use_gpu=True)
    s_c, i_c = faiss_exact_topk(D_arr, Cc, k=1, use_gpu=True)
    cnt, mg, beats = compute_fit_all_candidates_stats(i_c, s_c, s_ex[:, 0], k_cand)
    out = {}
    for m in grid:
        keep = np.flatnonzero((cnt >= int(frozen["min_group_size"])) & (mg >= float(m)))
        km = np.zeros(k_cand, bool); km[keep] = True
        out[str(m)] = float((beats & km[i_c[:, 0]]).mean())
    return out


def new_centroid_share(X: np.ndarray, C_next: np.ndarray, K_prev: int) -> float:
    _, i = faiss_exact_topk(X, C_next, k=1, use_gpu=True)
    return float((i[:, 0] >= K_prev).mean())


def evaluate_split(split: str, ctx, E, man2, tmap, qmap_b, settings, sha, dock_fns, margins, n_boot, out,
                   surgery_all_seeds: bool = False, result_name: str = "t2_upgrade.json") -> dict[str, Any]:
    cfg = settings["r2"]["t2"]
    ks = list(cfg["ks"])
    arr = man2[f"{split}_arrive"]
    Xs, Ys = ctx.Xs, ctx.Ys
    n_ref = len(Ys["ref"])
    arr_idx = np.flatnonzero(arr)
    nat_idx = np.flatnonzero(~arr)
    # pre-upgrade map
    if split == "random":
        Cf, Wf = np.ascontiguousarray(tmap["c_fine"], np.float32), np.asarray(tmap["w_fine"], np.float64)
        Cc, Wc = np.ascontiguousarray(tmap["c_coarse"], np.float32), np.asarray(tmap["w_coarse"], np.float64)
        pos_nat_rows = tmap["pos_ref"][nat_idx]
        pos_q_nat = tmap["pos_q"]
    else:
        keep_f = ~np.isin(man2["fine_room"], man2["withheld_rooms"])
        keep_c = ~np.isin(np.arange(len(tmap["c_coarse"])), man2["withheld_rooms"])
        Cf = np.ascontiguousarray(tmap["c_fine"][keep_f], np.float32); Wf = np.asarray(tmap["w_fine"][keep_f], np.float64)
        Cc = np.ascontiguousarray(tmap["c_coarse"][keep_c], np.float32); Wc = np.asarray(tmap["w_coarse"][keep_c], np.float64)
        pos_nat_rows, _ = place(Ys["ref"][nat_idx], Cf, Wf)
        pos_q_nat, _ = place(Ys["query"], Cf, Wf)
    K_prev = len(Cf)
    nn_t, nn_s = ctx.nn_t, ctx.nn_s
    frac_arr = arr[nn_t[:, :100]].mean(1)
    lo, hi = cfg["cross_cohort_band"]
    cross = np.flatnonzero((frac_arr >= lo) & (frac_arr <= hi))
    _, q_room = faiss_exact_topk(Ys["query"], l2_normalize(tmap["c_coarse"]), k=1, use_gpu=True)
    q_withheld = np.flatnonzero(np.isin(q_room[:, 0], man2["withheld_rooms"]))
    res = {"split": split, "n_arriving_rows": int(len(arr_idx)), "n_native_rows": int(len(nat_idx)), "K_fine_pre": int(K_prev),
           "K_coarse_pre": int(len(Cc)), "n_cross_cohort_queries": int(len(cross)), "n_queries_in_withheld_rooms": int(len(q_withheld)),
           "arms": {}}
    # references: full native target map (pre-cut, no arrivals) and the arriving encoder's own map
    res["native_map_full"] = {"native_q_A": summ(map_scores(tmap["pos_q"], tmap["pos_ref"], nn_t, ks), n_boot)}
    res["native_rebuild"] = {"arriving_q_B": summ(map_scores(qmap_b["pos_q"], qmap_b["pos_ref"], nn_s, ks), n_boot)}
    if split == "topical":
        res["native_rebuild"]["arriving_q_B_withheld"] = summ(map_scores(qmap_b["pos_q"], qmap_b["pos_ref"], nn_s, ks, q_withheld), n_boot)
    perq = {}
    gal = ctx.man["gallery_only"]
    fam_probe = gal[~arr[gal]]  # gallery-only rows that stay native: docked-familiar probes (never trained on)
    for seed, fn_meta in dock_fns.items():
        fn, meta = fn_meta
        D_arr = fn(Xs["ref"][arr_idx]); D_q = fn(Xs["query"]); D_fam = fn(Xs["ref"][fam_probe])
        arms = {"append": None, "surgery-r4": float(settings["p1"]["surgery_fit_all_margin"])}
        if margins.get("docked") is not None:
            arms["surgery-docked"] = float(margins["docked"])
        if seed != min(dock_fns) and not surgery_all_seeds:
            arms = {"append": None}  # seeds beyond the first: append only (seed spread for U1)
        for arm, margin in arms.items():
            C.check_wall(); C.check_kernel_journal()
            t0 = time.monotonic()
            if margin is None:
                pos_arr, _ = place(D_arr, Cf, Wf)
                pos_q_arr, _ = place(D_q, Cf, Wf)
                info = {"existing_centroid_share": 1.0, "new_fine": 0, "new_coarse": 0, "arrivals_on_new": 0.0, "familiar_on_new": 0.0}
            else:
                r = run_surgery(D_arr, Cf, Wf, Cc, Wc, margin, f"{split}-{arm}-s{seed}", settings)
                pos_arr = r["pos_arr"]
                pos_q_arr, _ = place(D_q, r["C_next"], r["W_next"])
                info = {"existing_centroid_share": float(r["meta"]["existing_centroid_share"]), "new_fine": int(r["meta"]["k_nf_final"]),
                        "new_coarse": int(r["meta"]["k_nc"]), "arrivals_on_new": float((r["I15_app"][:, 0] >= K_prev).mean()),
                        "familiar_on_new": new_centroid_share(D_fam, r["C_next"], K_prev), "margin": margin,
                        "arrival_meta": {k: v for k, v in r["meta"].items() if isinstance(v, (int, float, str, bool))}}
            ref_pos = np.empty((n_ref, 3), np.float32)
            ref_pos[nat_idx] = pos_nat_rows
            ref_pos[arr_idx] = pos_arr
            pq = {"native_q_A": map_scores(pos_q_nat, ref_pos, nn_t, ks),
                  "arriving_q_B": map_scores(pos_q_arr, ref_pos, nn_s, ks)}
            pq["cross_q_B"] = {k: v[cross] for k, v in pq["arriving_q_B"].items()}
            if split == "topical":
                pq["arriving_q_B_withheld"] = {k: v[q_withheld] for k, v in pq["arriving_q_B"].items()}
                pq["native_q_A_withheld"] = {k: v[q_withheld] for k, v in pq["native_q_A"].items()}
            perq[(arm, seed)] = pq
            res["arms"][f"{arm}-s{seed}"] = {"arm": arm, "seed": seed, "translator_meta": meta, **info,
                                             "scores": {g: summ(v, n_boot) for g, v in pq.items()}, "wall_s": round(time.monotonic() - t0, 1)}
            C.log(TAG, f"{split} {arm} s{seed}: native A15 {pq['native_q_A']['k15'].mean():.4f} arriving B15 {pq['arriving_q_B']['k15'].mean():.4f} "
                       f"existing {info['existing_centroid_share']:.3f} familiar_on_new {info['familiar_on_new']:.3f}")
            np.savez(OUT / f"perq_{result_name.split('.')[0]}_{split}_{arm}_s{seed}.npz", **{f"{g}__{k}": v for g, d in pq.items() for k, v in d.items()})
            out[split] = res
            C.write_result(OUT / result_name, out, settings, sha)
    return res, perq


def rules(out, settings, perq_r, perq_t, n_boot) -> dict[str, Any]:
    cfg = settings["r2"]["t2"]
    seeds = sorted({s for (_, s) in perq_r})
    s0 = seeds[0]
    nat_full = out["random"]["native_map_full"]["native_q_A"]
    rb = out["random"]["native_rebuild"]["arriving_q_B"]
    u1 = {}
    for arm in ("append", "surgery-r4", "surgery-docked"):
        rows = [s for s in seeds if (arm, s) in perq_r]
        if not rows:
            continue
        per = []
        for s in rows:
            pq = perq_r[(arm, s)]
            r15 = 100 * pq["arriving_q_B"]["k15"].mean() / nat_full["k15"]["mean"]
            r100 = 100 * pq["arriving_q_B"]["k100"].mean() / nat_full["k100"]["mean"]
            d15 = 100 * pq["native_q_A"]["k15"].mean() - nat_full["k15"]["mean"]
            d100 = 100 * pq["native_q_A"]["k100"].mean() - nat_full["k100"]["mean"]
            rr15 = 100 * pq["arriving_q_B"]["k15"].mean() / rb["k15"]["mean"]
            rr100 = 100 * pq["arriving_q_B"]["k100"].mean() / rb["k100"]["mean"]
            per.append({"seed": s, "ratio15_vs_native_map": r15, "ratio100_vs_native_map": r100,
                        "ratio15_vs_native_rebuild": rr15, "ratio100_vs_native_rebuild": rr100,
                        "native_change15_pts": d15, "native_change100_pts": d100})
        meets = all(p["ratio15_vs_native_map"] >= cfg["rule_u1_min_ratio"] and p["ratio100_vs_native_map"] >= cfg["rule_u1_min_ratio"]
                    and p["native_change15_pts"] >= -cfg["rule_u1_max_native_drop_pts"] and p["native_change100_pts"] >= -cfg["rule_u1_max_native_drop_pts"]
                    for p in per)
        u1[arm] = {"per_seed": per, "meets": bool(meets), "meets_if_denominator_were_native_rebuild": bool(all(
            p["ratio15_vs_native_rebuild"] >= cfg["rule_u1_min_ratio"] and p["ratio100_vs_native_rebuild"] >= cfg["rule_u1_min_ratio"]
            and p["native_change15_pts"] >= -cfg["rule_u1_max_native_drop_pts"] and p["native_change100_pts"] >= -cfg["rule_u1_max_native_drop_pts"] for p in per))}
    u2 = {}
    if perq_t:
        base = perq_t[("append", s0)]
        for arm in ("surgery-docked", "surgery-r4", "append"):
            if (arm, s0) not in perq_t:
                continue
            pq = perq_t[(arm, s0)]
            g = paired_bootstrap_diff_ci(100 * pq["arriving_q_B_withheld"]["k15"], 100 * base["arriving_q_B_withheld"]["k15"], n_boot=n_boot, seed=91)
            dn = paired_bootstrap_diff_ci(100 * pq["native_q_A"]["k15"], 100 * base["native_q_A"]["k15"], n_boot=n_boot, seed=92)
            fm = out["topical"]["arms"][f"{arm}-s{s0}"]["familiar_on_new"]
            u2[arm] = {"gain_withheld_arriving_B15_pts": g, "native_change_A15_pts": dn, "false_minting": fm,
                       "meets": bool(g["diff_mean"] >= cfg["rule_u2_min_gain_pts"] and g["ci_low"] > 0 and fm < cfg["false_mint_max"]
                                     and dn["diff_mean"] >= -cfg["rule_u2_max_native_drop_pts"])}
    return {"U1": u1, "U2": u2, "u1_denominator": "native map (frozen target map, native queries, own truth)",
            "u2_reading": "mean gain >= 3.0 and paired CI clear of zero (conservative), false minting < 5%, native change >= -0.5 vs append"}


def seed_extension(a, settings, sha, ctx, E, man2, tmap, qmap_b, probe, n_boot) -> None:
    """Addendum run after the frozen seed-42 result: surgery arms for the other two translator
    seeds on both splits (the frozen decision stays the seed-42 one; this shows the seed spread)."""
    cfg = settings["r2"]["t2"]
    seeds = [s for s in settings["r2"]["t1"]["seeds"] if s != min(settings["r2"]["t1"]["seeds"])]
    margins = {"docked": cfg.get("margin_docked", {}).get(a.pair)}
    out = {"pair": a.pair, "seeds": seeds, "note": "addendum: surgery arms for seeds beyond the frozen first seed",
           "margin_docked": margins["docked"]}
    perq = {}
    for split in ("random", "topical"):
        fns = {s: train_split_translator(ctx, man2[f"{split}_arrive"], settings, probe, s, split, "translator") for s in seeds}
        res, pq = evaluate_split(split, ctx, E, man2, tmap, qmap_b, settings, sha, fns, margins, n_boot, out,
                                 surgery_all_seeds=True, result_name="t2_seedext.json")
        out[split] = res
        perq[split] = pq
        del fns
        torch.cuda.empty_cache()
    u2 = {}
    for s in seeds:
        base = perq["topical"][("append", s)]
        for arm in ("surgery-docked", "surgery-r4"):
            if (arm, s) not in perq["topical"]:
                continue
            pq = perq["topical"][(arm, s)]
            g = paired_bootstrap_diff_ci(100 * pq["arriving_q_B_withheld"]["k15"], 100 * base["arriving_q_B_withheld"]["k15"], n_boot=n_boot, seed=91)
            dn = paired_bootstrap_diff_ci(100 * pq["native_q_A"]["k15"], 100 * base["native_q_A"]["k15"], n_boot=n_boot, seed=92)
            fm = out["topical"]["arms"][f"{arm}-s{s}"]["familiar_on_new"]
            u2[f"{arm}-s{s}"] = {"gain_withheld_arriving_B15_pts": g, "native_change_A15_pts": dn, "false_minting": fm,
                                 "meets": bool(g["diff_mean"] >= cfg["rule_u2_min_gain_pts"] and g["ci_low"] > 0 and fm < cfg["false_mint_max"]
                                               and dn["diff_mean"] >= -cfg["rule_u2_max_native_drop_pts"])}
    out["U2_by_seed"] = u2
    out["complete"] = True
    C.write_result(OUT / "t2_seedext.json", out, settings, sha)
    C.log(TAG, f"seed extension U2: {[(k, v['meets']) for k, v in u2.items()]}")


def main() -> int:
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", default="qwen3_to_jina")
    ap.add_argument("--seed-extension", action="store_true")
    ap.add_argument("--arm-kind", default="translator", choices=["translator", "whitened-procrustes", "ridge-rescaled"])
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    settings, sha = C.load_r2_settings()
    C.assert_constants(settings, {**EXPECTED, "r2.t1.chosen_loss": settings["r2"]["t1"]["chosen_loss"]}, TAG)
    C.redirect_round1_leases()
    cfg = settings["r2"]["t2"]
    n_boot = int(settings["stats"]["query_n_boot"])
    pairs = {p[0]: p for p in settings["r2"]["t1"]["pairs"]}
    _, src, tgt, kind = pairs[a.pair]
    E = C.load_fw_encoders(settings, (src, tgt)) if kind == "fw" else C.load_m2_encoders(settings)
    mans = {kind: C.build_or_load_t1_manifest(kind, settings)}
    OUT = C.R2_ROOT / "t2" / a.pair
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    with C.gpu_lease("r2-t2-upgrade", f"round 2 T2 upgrade {a.pair}", vram_gb=24):
        ctx = T.build_ctx(settings, a.pair, src, tgt, kind, E, mans)
        tmap = ctx.tmap
        qmap_b = C.load_target_map(settings, src)
        man2 = build_manifest(a.pair, settings, len(E[tgt]["ref"]), E[tgt]["ref"], tmap)
        probe = T.ValProbe(E[tgt]["val"], int(settings["r2"]["t1"]["val_k"]))
        if a.seed_extension:
            seed_extension(a, settings, sha, ctx, E, man2, tmap, qmap_b, probe, n_boot)
            return 0
        seeds = list(settings["r2"]["t1"]["seeds"]) if a.arm_kind == "translator" else [0]
        out = {"pair": a.pair, "arm_kind": a.arm_kind, "chosen_loss": settings["r2"]["t1"]["chosen_loss"]}
        # ---- random split: translators, calibration of the docked margin, arms
        fns = {s: train_split_translator(ctx, man2["random_arrive"], settings, probe, s, "random", a.arm_kind) for s in seeds}
        cal_path = OUT / "t2_calibration.json"
        if not cal_path.exists():
            arr_idx = np.flatnonzero(man2["random_arrive"])
            D_cal = fns[seeds[0]][0](ctx.Xs["ref"][arr_idx])
            grid = list(cfg["margin_grid"])
            Cf = np.ascontiguousarray(tmap["c_fine"], np.float32)
            p1 = pass1_new_share_by_margin(D_cal, Cf, grid, settings)
            i = next((j for j, m in enumerate(grid) if p1[str(m)] < cfg["false_mint_max"]), len(grid) - 1)
            tried = {}
            # full-recipe check of the end state, walking down while it still holds and up when it fails
            while True:
                m = grid[i]
                if str(m) not in tried:
                    r = run_surgery(D_cal, Cf, np.asarray(tmap["w_fine"], np.float64), np.ascontiguousarray(tmap["c_coarse"], np.float32),
                                    np.asarray(tmap["w_coarse"], np.float64), m, f"cal-m{m}", settings)
                    tried[str(m)] = float((r["I15_app"][:, 0] >= len(Cf)).mean())
                    C.log(TAG, f"calibration margin {m}: docked-familiar rows on new centroids {tried[str(m)]:.4f} (pass-1 {p1[str(m)]:.4f})")
                ok = tried[str(m)] < cfg["false_mint_max"]
                if ok and i > 0 and str(grid[i - 1]) not in tried:
                    i -= 1; continue
                if not ok and i < len(grid) - 1:
                    i += 1; continue
                break
            passing = [float(m) for m in grid if str(m) in tried and tried[str(m)] < cfg["false_mint_max"]]
            m_star = min(passing) if passing else None
            cal = {"grid": grid, "pass1_recruit_share": p1, "full_recipe_new_share": tried, "margin_docked": m_star,
                   "calibration_set": "docked arriving rows of the random split (all familiar territory: no rooms withheld), seed-%d translator" % seeds[0],
                   "rule": "smallest grid margin whose full-recipe end state puts under 5% of docked-familiar rows on new centroids"}
            C.write_result(cal_path, cal, settings, sha)
            if m_star is not None and settings["r2"]["t2"].get("margin_docked", {}).get(a.pair) != m_star:
                doc = copy.deepcopy(settings); doc["r2"]["t2"].setdefault("margin_docked", {})[a.pair] = m_star
                C.write_r2_settings(doc, reason="T2 surgery-docked margin calibrated on the random split's docked-familiar rows; frozen before the topical split")
                settings, sha = C.load_r2_settings()
        cal = json.loads(cal_path.read_text())
        margins = {"docked": settings["r2"]["t2"].get("margin_docked", {}).get(a.pair)}
        res_r, perq_r = evaluate_split("random", ctx, E, man2, tmap, qmap_b, settings, sha, fns, margins, n_boot, out)
        out["random"] = res_r
        del fns
        torch.cuda.empty_cache()
        # ---- topical split
        fns_t = {s: train_split_translator(ctx, man2["topical_arrive"], settings, probe, s, "topical", a.arm_kind) for s in seeds}
        res_t, perq_t = evaluate_split("topical", ctx, E, man2, tmap, qmap_b, settings, sha, fns_t, margins, n_boot, out)
        out["topical"] = res_t
        out["calibration"] = cal
        out["rules"] = rules(out, settings, perq_r, perq_t, n_boot)
        out["complete"] = True
        C.write_result(OUT / "t2_upgrade.json", out, settings, sha)
        C.log(TAG, f"rules: U1 {[ (k, v['meets']) for k, v in out['rules']['U1'].items()]} U2 {[(k, v['meets']) for k, v in out['rules']['U2'].items()]}")
    C.ledger({"step": "t2_process", "accounting": "step", "wall_h": round((time.monotonic() - t0) / 3600, 4)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
