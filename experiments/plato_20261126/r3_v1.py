"""Plato round 3, V1: text onto the frozen 19.3M image map (decision tests V1 and V2).

Held-out captions (round 1's P5-pre test split, 100,000 pairs; their images are rows of the map,
the translator never saw those pairs) are turned into places on the frozen map by:
  translate-place     Qwen3 caption -> round 2's T5 `cos` translator (retrained, three seeds) ->
                      the map's own placement (exact top-15 fine centroids + micro_source10)
  translate-retrieve  same vector; majority room of its 15 nearest map rows (full 19.3M gallery)
  ridge-place         round 1's linear arm (ridge-rescaled), placed the same way (baseline)
  siglip-retrieve     SigLIP 2 caption -> 15 nearest held-out images in SigLIP's joint space
                      (restricted gallery: the 100,000 held-out images), their room on the map;
                      translate-retrieve is run on the same restricted gallery beside it
  oracle              the caption's own image vector placed by the map (ceiling)
  controls            shuffled-pair translator (placed); a random held-out image's place
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.plato_20261126 import r3_common as R  # noqa: E402  (patches round-2 writers first)
from experiments.plato_20261126 import r2_t1_translators as T  # noqa: E402
from experiments.plato_20261126 import r3_trans as RT  # noqa: E402
from experiments.plato_20261126 import p5_pre_linear_ceiling as P5  # noqa: E402
from experiments.plato_20261126.r3_map19 import Map19, gallery_topk, summarize  # noqa: E402
from experiments.plato_20261126.plato_metrics import (  # noqa: E402
    apply_ridge_rescaled, faiss_exact_topk, fit_ridge_rescaled, l2_normalize, paired_bootstrap_diff_ci)

TAG = "r3_v1"
OUT = R.R3_ROOT / "v1"
EXPECTED = {
    "r3.v1.fine_level": "18",
    "r3.v1.room_levels": {"e150": "labels-emeans150.i32.npy", "l2": "labels-l2.i32.npy"},
    "r3.v1.six_room_n_neighbors": 5,
    "r3.v1.retrieve_k": 15,
    "r3.v1.room_of_position_alt_k": 15,
    "r3.v1.random_image_seed": 99173,
    "r3.v1.rule_v1_l2_six_min": 0.50,
    "r3.v1.rule_v1_e150_six_min": 0.80,
    "r3.v1.rule_v2_max_gap_pts": 5.0,
    "r3.v1.oracle_max_abs_pos_diff": 1e-3,
    "r2.t1.chosen_loss": "cos",
    "r2.t1.seeds": [42, 43, 44],
    "r2.t1.control_seed": 42,
    "r2.t1.shuffle_seed": 54321,
    "r2.t5.fit_n": 100000,
    "p5_pre.ridge_alphas": [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0],
    "p5_pre.n_boot": 1000,
    "p5_pre.max_queries_per_mod": 10000,
}
MEASURES = ["e150_room", "e150_six", "l2_room", "l2_six"]


def load_pairs(settings):
    cache = R.R1_ROOT / "cache"
    for f in ("monet250k_dino_pca768.f16.npy", "monet250k_captions_stripped_qwen3.f16.npy", "monet250k_pool20m_row_idx.i64.npy"):
        if not (cache / f).exists():
            raise FileNotFoundError(f"round 1 cache missing (no recompute): {cache / f}")
    dino = l2_normalize(np.load(cache / "monet250k_dino_pca768.f16.npy").astype(np.float32))
    cap = l2_normalize(np.load(cache / "monet250k_captions_stripped_qwen3.f16.npy").astype(np.float32))
    pool_rows = np.load(cache / "monet250k_pool20m_row_idx.i64.npy")
    assert np.array_equal(pool_rows, np.load(R.R1_ROOT / "p0" / "neomme250k_pool20m_idx.i64.npy"))
    sp = np.load(R.R1_ROOT / "p5_pre" / "monet250k_split.npz")
    tr, va, te = sp["train_idx"], sp["val_idx"], sp["test_idx"]
    assert len(tr) == int(settings["r2"]["t5"]["fit_n"])
    assert len(np.intersect1d(tr, te)) == 0 and len(np.intersect1d(tr, va)) == 0 and len(np.intersect1d(va, te)) == 0, "train/val/test overlap"
    assert len(np.intersect1d(pool_rows[tr], pool_rows[te])) == 0, "a held-out image row is also a training image row"
    return dino, cap, pool_rows, tr, va, te


def check_cache_matches_map(dino, pool_rows, idx, M: Map19) -> float:
    """The cached DINOv2 PCA-768 vectors must be the map's own row vectors (pca768.f16.npy)."""
    G = np.load(R.MAP19 / "pca768.f16.npy", mmap_mode="r")
    mpos = M.map_positions(pool_rows[idx])
    o = np.argsort(mpos)
    g = np.empty((len(idx), 768), np.float32)
    g[o] = np.asarray(G[mpos[o]], np.float32)
    d = float(np.abs(l2_normalize(g) - dino[idx]).max())
    if d > 2e-3:
        raise RuntimeError(f"HARD STOP: cached DINOv2 PCA-768 differs from the map's vectors (max abs {d})")
    return d


def train_set(Xtr, Ytr, Xva, Yva, settings, seeds, shuffled=False):
    cfg1 = settings["r2"]["t1"]
    alphas = tuple(settings["p5_pre"]["ridge_alphas"])
    if shuffled:
        Ytr = Ytr[np.random.default_rng(int(cfg1["shuffle_seed"])).permutation(len(Ytr))]
    probe = T.ValProbe(Yva, int(cfg1["val_k"]))
    ridge = fit_ridge_rescaled(Xtr, Ytr, Xva, Yva, alphas=alphas)
    models, metas, stalls = {}, {}, []
    for s in seeds:
        m, meta, st = RT.train_with_stall_rule(
            lambda ss: RT.train_translator_r3(Xtr, Ytr, Xva, probe, ridge, cfg1["chosen_loss"], ss, cfg1, "100000"), s)
        models[s], metas[s] = m, meta
        stalls += st
    del probe
    return ridge, models, metas, stalls


def main() -> int:
    torch.backends.cuda.matmul.allow_tf32 = False
    settings, sha = R.load_r3_settings()
    R.assert_constants(settings, EXPECTED, TAG)
    cfg = settings["r3"]["v1"]
    cfg1 = settings["r2"]["t1"]
    n_boot = int(settings["p5_pre"]["n_boot"])
    mq = int(settings["p5_pre"]["max_queries_per_mod"])
    seeds = [int(s) for s in cfg1["seeds"]]
    R.check_all(TAG)
    OUT.mkdir(parents=True, exist_ok=True)
    dino, cap, pool_rows, tr, va, te = load_pairs(settings)
    M = Map19(cfg["room_levels"], n_six=int(cfg["six_room_n_neighbors"]))
    cache_diff = check_cache_matches_map(dino, pool_rows, te, M)
    R.log(TAG, f"cached held-out image vectors equal the map's rows (max abs diff {cache_diff:.2e})")
    true_rows = M.map_positions(pool_rows[te])
    Xtr, Ytr, Xva, Yva, Xte, Ite = cap[tr], dino[tr], cap[va], dino[va], cap[te], dino[te]
    t5 = json.loads((R.R2_ROOT / "t5" / "t5_captions.json").read_text())
    out = {"n_heldout": int(len(te)), "n_fit": int(len(tr)), "cache_vs_map_max_abs": cache_diff, "arms": {}, "checks": {}}
    perq = {}
    docked = {}
    t0 = time.monotonic()
    with R.gpu_lease("r3-v1", "round 3 V1: caption translators, placement and gallery search on the 19.3M map", vram_gb=20):
        ridge, models, metas, stalls = train_set(Xtr, Ytr, Xva, Yva, settings, seeds)
        ridge_sh, models_sh, metas_sh, stalls_sh = train_set(Xtr, Ytr, Xva, Yva, settings, [int(cfg1["control_seed"])], shuffled=True)
        out["translator_meta"] = {str(s): {k: v for k, v in metas[s].items() if k != "history"} for s in seeds}
        out["control_meta"] = {k: v for k, v in metas_sh[int(cfg1["control_seed"])].items() if k != "history"}
        out["stalls"] = stalls + [dict(r, control=True) for r in stalls_sh]
        out["ridge_alpha"] = ridge["best_alpha"]
        for s in seeds:
            RT.save_translator(OUT / "ckpt" / f"cap2dino_cos_s{s}.pt", models[s], ridge, metas[s])
            docked[f"translate-s{s}"] = T.dock_np(models[s], Xte)
        RT.save_translator(OUT / "ckpt" / "cap2dino_cos_shuffled_s42.pt", models_sh[int(cfg1["control_seed"])], ridge_sh, metas_sh[int(cfg1["control_seed"])])
        docked["ctrl-shuffled"] = T.dock_np(models_sh[int(cfg1["control_seed"])], Xte)
        docked["ridge"] = l2_normalize(apply_ridge_rescaled(Xte, ridge).astype(np.float32))
        for s in seeds:
            R.save_npz(OUT / f"docked_test_s{s}.npz", v=docked[f"translate-s{s}"].astype(np.float16))
        # reproduction check: ambient opposite-modality share at N = 100K against round 2's T5 run
        chk = {}
        for s in seeds:
            amb = P5.evaluate_ambient_space(Ite, docked[f"translate-s{s}"], max_queries_per_mod=mq, n_boot=n_boot, use_gpu=True, seed=42, compute_mknn=False)
            chk[str(s)] = {"opp15_r3": amb["opp_mod_share_k15"]["overall"]["mean"],
                           "opp15_r2_t5": t5["arms"]["translator-cos"]["by_n"]["100000"]["per_seed"][str(s)]["opp_mod_share_k15"]["overall"]["mean"]}
            R.log(TAG, f"ambient check s{s}: {chk[str(s)]}")
        out["checks"]["ambient_opp15_vs_round2"] = chk
        del models, models_sh
        torch.cuda.empty_cache()
        R.write_result(OUT / "v1_results.json", out, settings, sha)

        # ---- placement (map's own rule)
        R.check_all(TAG)
        placed = {}
        for arm, X in [("oracle", Ite)] + [(a, v) for a, v in docked.items()]:
            tp = time.monotonic()
            pos, i15, s15 = M.place(X)
            placed[arm] = (pos, s15[:, 0].astype(np.float32))
            R.log(TAG, f"placed {arm} ({time.monotonic() - tp:.0f}s)")
        d_or = np.abs(placed["oracle"][0] - M.raw[true_rows]).max(1)
        out["checks"]["oracle_max_abs_pos_diff"] = float(d_or.max())
        out["checks"]["oracle_share_exact_row"] = None
        if float(d_or.max()) > float(cfg["oracle_max_abs_pos_diff"]):
            R.write_result(OUT / "v1_results.json", out, settings, sha)
            raise RuntimeError(f"HARD STOP: re-placing held-out images does not reproduce the map ({d_or.max():.3e})")
        # ---- full-gallery retrieval for the translator seeds (one pass over the 19.3M rows)
        Q = np.concatenate([docked[f"translate-s{s}"] for s in seeds])
        gs, gi = gallery_topk(Q, k=int(cfg["retrieve_k"]))
        gal = {f"translate-s{s}": (gs[j * len(te):(j + 1) * len(te)], gi[j * len(te):(j + 1) * len(te)]) for j, s in enumerate(seeds)}
        R.save_npz(OUT / "gallery_top15.npz", **{f"{k}__idx": v[1].astype(np.int32) for k, v in gal.items()},
                   **{f"{k}__sim": v[0].astype(np.float16) for k, v in gal.items()})
        # ---- restricted gallery (100K held-out images): translate-retrieve and siglip-retrieve
        cache = R.R1_ROOT / "cache"
        mm = np.load(cache / "monet250k_siglip2_stripped_train_means.npz")
        assert np.array_equal(mm["test_idx"], te), "SigLIP cache is not in test_idx order"
        sig_img = l2_normalize(np.load(cache / "monet250k_siglip2_stripped_test100k_img.f16.npy").astype(np.float32))
        sig_txt = l2_normalize(np.load(cache / "monet250k_siglip2_stripped_test100k_txt.f16.npy").astype(np.float32))
        rest = {}
        for s in seeds:
            _, ii = faiss_exact_topk(docked[f"translate-s{s}"], Ite, k=int(cfg["retrieve_k"]), use_gpu=True)
            rest[f"translate-s{s}"] = true_rows[ii]
        _, ii = faiss_exact_topk(sig_txt, sig_img, k=int(cfg["retrieve_k"]), use_gpu=True)
        rest["siglip"] = true_rows[ii]
        out["siglip_match_top1"] = float((ii[:, 0] == np.arange(len(te))).mean())
    R.log(TAG, f"GPU part done ({time.monotonic() - t0:.0f}s)")

    # ---- scoring
    R.check_all(TAG)
    kalt = int(cfg["room_of_position_alt_k"])
    land1 = {}
    for arm, (pos, _) in placed.items():
        nr = M.nearest_rows(pos, k=kalt)
        land1[arm] = (nr, pos)
    out["checks"]["oracle_share_exact_row"] = float((land1["oracle"][0][:, 0] == true_rows).mean())
    perm = np.random.default_rng(int(cfg["random_image_seed"])).permutation(len(te))
    arms_place = {"oracle": "oracle", "ridge-place": "ridge", "ctrl-shuffled-translator": "ctrl-shuffled"}
    for s in seeds:
        arms_place[f"translate-place-s{s}"] = f"translate-s{s}"
    for name, key in arms_place.items():
        nr, pos = land1[key]
        perq[name] = M.score(nr[:, :1], pos, true_rows)
        perq[name + "@15"] = M.score(nr, pos, true_rows, k_room=kalt)
    nr, pos = land1["oracle"]
    perq["ctrl-random-image"] = M.score(nr[perm][:, :1], pos[perm], true_rows)
    for s in seeds:
        si, gi_ = gal[f"translate-s{s}"]
        perq[f"translate-retrieve-s{s}"] = M.score(gi_, M.raw[gi_[:, 0]], true_rows, k_room=int(cfg["retrieve_k"]))
        rr = rest[f"translate-s{s}"]
        perq[f"translate-retrieve-restricted-s{s}"] = M.score(rr, M.raw[rr[:, 0]], true_rows, k_room=int(cfg["retrieve_k"]))
    rr = rest["siglip"]
    perq["siglip-retrieve-restricted"] = M.score(rr, M.raw[rr[:, 0]], true_rows, k_room=int(cfg["retrieve_k"]))
    for name, pq in perq.items():
        out["arms"][name] = summarize(pq, n_boot)
    # off-manifold: cosine to the nearest fine centroid, translated captions vs native images
    c_or = placed["oracle"][1]
    out["centroid_cos"] = {"oracle_images": {"median": float(np.median(c_or)), "p05": float(np.quantile(c_or, 0.05)), "p95": float(np.quantile(c_or, 0.95))}}
    for key in ["ridge", "ctrl-shuffled"] + [f"translate-s{s}" for s in seeds]:
        c = placed[key][1]
        out["centroid_cos"][key] = {"median": float(np.median(c)), "p05": float(np.quantile(c, 0.05)), "p95": float(np.quantile(c, 0.95)),
                                    "share_below_image_p05": float((c < np.quantile(c_or, 0.05)).mean()),
                                    "median_gap_image_minus_caption": float(np.median(c_or - c))}
    # ---- rules
    thr_l2, thr_e = float(cfg["rule_v1_l2_six_min"]) * 100, float(cfg["rule_v1_e150_six_min"]) * 100

    def v1_meets(arm):
        a = out["arms"][arm]
        return bool(a["l2_six"]["mean"] >= thr_l2 and a["e150_six"]["mean"] >= thr_e)

    per_seed = {str(s): {"l2_six": out["arms"][f"translate-place-s{s}"]["l2_six"]["mean"],
                         "e150_six": out["arms"][f"translate-place-s{s}"]["e150_six"]["mean"],
                         "meets": v1_meets(f"translate-place-s{s}")} for s in seeds}
    out["rule_v1"] = {"line_l2_six_pts": thr_l2, "line_e150_six_pts": thr_e, "per_seed": per_seed,
                      "met": bool(all(p["meets"] for p in per_seed.values())),
                      "controls": {c: v1_meets(c) for c in ("ctrl-shuffled-translator", "ctrl-random-image")},
                      "baseline_ridge_meets": v1_meets("ridge-place"), "oracle_meets": v1_meets("oracle"),
                      "reading": cfg["rule_v1_reading"]}
    gap = float(cfg["rule_v2_max_gap_pts"])
    v2 = {}
    for s in seeds:
        d = {}
        for m in MEASURES:
            a, b = perq[f"translate-place-s{s}"][m], perq[f"translate-retrieve-s{s}"][m]
            d[m] = {"place": float(100 * a.mean()), "retrieve": float(100 * b.mean()), "diff": float(100 * (a.mean() - b.mean())),
                    "ci": paired_bootstrap_diff_ci(100 * a.astype(np.float64), 100 * b.astype(np.float64), n_boot=n_boot, seed=11)}
        v2[str(s)] = {"measures": d, "meets": bool(all(v["diff"] >= -gap for v in d.values()))}
    ctrl_v2 = {}
    for c in ("ctrl-shuffled-translator", "ridge-place"):
        ctrl_v2[c] = bool(all(100 * (perq[c][m].mean() - perq[f"translate-retrieve-s{seeds[0]}"][m].mean()) >= -gap for m in MEASURES))
    out["rule_v2"] = {"max_gap_pts": gap, "per_seed": v2, "met": bool(all(v["meets"] for v in v2.values())),
                      "controls_meet_vs_retrieve_s42": ctrl_v2, "reading": cfg["rule_v2_reading"]}
    out["complete"] = True
    R.write_result(OUT / "v1_results.json", out, settings, sha)
    R.save_npz(OUT / "v1_perq.npz", **{f"{a}__{k}": v for a, d in perq.items() for k, v in d.items()})
    R.ledger({"step": "v1_process", "accounting": "step", "wall_h": round((time.monotonic() - t0) / 3600, 4)})
    R.log(TAG, f"rule V1 met {out['rule_v1']['met']} per seed {per_seed}; V2 met {out['rule_v2']['met']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
