"""Plato round 2, T5: images and captions through a trained translator (gate).

Qwen3 caption embeddings -> DINOv2 PCA-768 on round 1's 100K fit pairs (P5-pre split and caches,
read-only). Arms: ridge-rescaled (round 1's best linear arm, re-scored as a reproduction check),
the T1 translator with T1's frozen loss and with `nce` (three seeds each), and a translator on
shuffled pairs (control). Ambient opposite-modality share at 15 and 100 for image and caption
queries, median rank of the matched partner in both directions, at 10K and 100K held-out pairs.
Gate (round 1's, unchanged): joint 3D maps only if some arm exceeds 5.0% at k=15, N=100K.
"""
from __future__ import annotations

import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.plato_20261126 import r2_common as C  # noqa: E402
from experiments.plato_20261126 import r2_t1_translators as T  # noqa: E402
from experiments.plato_20261126.p5_pre_linear_ceiling import (  # noqa: E402
    _select_eval_query_indices,
    _summarize_ranks,
    compute_exact_cosine_ranks,
    evaluate_ambient_space,
)
from experiments.plato_20261126.plato_metrics import apply_ridge_rescaled, fit_ridge_rescaled, l2_normalize  # noqa: E402

TAG = "r2_t5"
OUT = C.R2_ROOT / "t5"
EXPECTED = {
    "r2.t5.fit_n": 100000,
    "r2.t5.eval_ns": [10000, 100000],
    "r2.t5.gate_opp_mod_share_k15_at_100k": 0.05,
    "r2.t5.extra_loss": "nce",
    "p5_pre.ridge_alphas": [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0],
    "p5_pre.max_queries_per_mod": 10000,
    "p5_pre.n_boot": 1000,
    "r2.t1.seeds": [42, 43, 44],
}


def main() -> int:
    torch.backends.cuda.matmul.allow_tf32 = False
    settings, sha = C.load_r2_settings()
    chosen = settings["r2"]["t1"]["chosen_loss"]
    C.assert_constants(settings, {**EXPECTED, "r2.t1.chosen_loss": chosen}, TAG)
    C.redirect_round1_leases()
    cfg1 = settings["r2"]["t1"]
    cfg = settings["r2"]["t5"]
    n_boot = int(settings["p5_pre"]["n_boot"])
    mq = int(settings["p5_pre"]["max_queries_per_mod"])
    cache = C.R1_ROOT / "cache"
    for f in ("monet250k_dino_pca768.f16.npy", "monet250k_captions_stripped_qwen3.f16.npy"):
        if not (cache / f).exists():
            raise FileNotFoundError(f"round 1 cache missing (no recompute in round 2): {cache / f}")
    dino = l2_normalize(np.load(cache / "monet250k_dino_pca768.f16.npy").astype(np.float32))
    cap = l2_normalize(np.load(cache / "monet250k_captions_stripped_qwen3.f16.npy").astype(np.float32))
    sp = np.load(C.R1_ROOT / "p5_pre" / "monet250k_split.npz")
    tr, va, te = sp["train_idx"], sp["val_idx"], sp["test_idx"]
    assert len(tr) == int(cfg["fit_n"])
    assert len(np.intersect1d(tr, te)) == 0 and len(np.intersect1d(tr, va)) == 0 and len(np.intersect1d(va, te)) == 0
    assert np.array_equal(sp["test_10k_idx"], te[:10000])
    Xtr, Ytr, Xva, Yva, Xte, Ite = cap[tr], dino[tr], cap[va], dino[va], cap[te], dino[te]
    OUT.mkdir(parents=True, exist_ok=True)
    out = {"chosen_loss": chosen, "arms": {}, "n_fit": int(len(tr))}
    t0 = time.monotonic()
    with C.gpu_lease("r2-t5-captions", "round 2 T5 caption->DINO translators + ambient scoring", vram_gb=16):
        probe = T.ValProbe(Yva, int(cfg1["val_k"]))
        ridge = fit_ridge_rescaled(Xtr, Ytr, Xva, Yva, alphas=tuple(settings["p5_pre"]["ridge_alphas"]))
        shuf = np.random.default_rng(int(cfg1["shuffle_seed"])).permutation(len(Ytr))
        ridge_sh = fit_ridge_rescaled(Xtr, Ytr[shuf], Xva, Yva, alphas=tuple(settings["p5_pre"]["ridge_alphas"]))
        docked = {"ridge-rescaled (round 1 linear arm, rescored)": {"seeds": {0: apply_ridge_rescaled(Xte, ridge)}, "meta": {"alpha": ridge["best_alpha"]}}}
        for loss in dict.fromkeys([chosen, cfg["extra_loss"]]):
            arm = f"translator-{loss}"
            docked[arm] = {"seeds": {}, "meta": []}
            for s in cfg1["seeds"]:
                cent = None
                m, meta = T.train_translator(Xtr, Ytr, Xva, probe, ridge, loss, s, cfg1, "100000", cent=cent)
                docked[arm]["seeds"][s] = T.dock_np(m, Xte)
                docked[arm]["meta"].append({k: v for k, v in meta.items() if k != "history"})
                del m
        m, meta = T.train_translator(Xtr, Ytr[shuf], Xva, probe, ridge_sh, chosen, int(cfg1["control_seed"]), cfg1, "100000")
        docked["ctrl-shuffled-translator"] = {"seeds": {int(cfg1["control_seed"]): T.dock_np(m, Xte)}, "meta": {k: v for k, v in meta.items() if k != "history"}}
        del m
        for arm, d in docked.items():
            res = {"meta": d["meta"], "by_n": {}}
            for n in cfg["eval_ns"]:
                per_seed = {}
                for s, That in d["seeds"].items():
                    C.check_wall(); C.check_kernel_journal()
                    amb = evaluate_ambient_space(Ite[:n], That[:n], max_queries_per_mod=mq, n_boot=n_boot, use_gpu=True, seed=42)
                    q = _select_eval_query_indices(n, mq, seed=42)
                    jr_t, t2i = compute_exact_cosine_ranks(That[:n], Ite[:n], q, use_gpu=True)
                    amb["matched_image_rank_joint_for_caption_queries"] = _summarize_ranks(jr_t, n_boot=n_boot, seed=52)
                    amb["matched_image_rank_t2i"] = _summarize_ranks(t2i, n_boot=n_boot, seed=53)
                    per_seed[str(s)] = amb
                    C.log(TAG, f"{arm} s{s} N={n}: opp15 {amb['opp_mod_share_k15']['overall']['mean']:.4f} "
                               f"(img {amb['opp_mod_share_k15']['image_queries']['mean']:.4f} cap {amb['opp_mod_share_k15']['text_queries']['mean']:.4f})")
                vals = [v["opp_mod_share_k15"]["overall"]["mean"] for v in per_seed.values()]
                res["by_n"][str(n)] = {"per_seed": per_seed, "opp15_seed_mean": float(np.mean(vals)),
                                       "opp15_seed_min": float(min(vals)), "opp15_seed_max": float(max(vals))}
            out["arms"][arm] = res
            C.write_result(OUT / "t5_captions.json", out, settings, sha)
    thr = float(cfg["gate_opp_mod_share_k15_at_100k"])
    eligible = [a for a in out["arms"] if not a.startswith("ctrl")]
    best = max(eligible, key=lambda a: out["arms"][a]["by_n"]["100000"]["opp15_seed_mean"])
    trig = [a for a in eligible if out["arms"][a]["by_n"]["100000"]["opp15_seed_mean"] > thr]
    ctrl = out["arms"]["ctrl-shuffled-translator"]["by_n"]["100000"]["opp15_seed_mean"]
    out["gate"] = {"threshold": thr, "reading": "seed-mean overall opposite-modality share at k=15, N=100K, strictly above the threshold (round 1's reading)",
                   "triggered_arms": trig, "triggered": bool(trig), "best_arm": best,
                   "best_value": out["arms"][best]["by_n"]["100000"]["opp15_seed_mean"],
                   "control_value": ctrl, "control_fails": bool(ctrl <= thr),
                   "baseline_ridge_fails": bool(out["arms"]["ridge-rescaled (round 1 linear arm, rescored)"]["by_n"]["100000"]["opp15_seed_mean"] <= thr)}
    out["maps_built"] = False
    if trig:
        out["maps_note"] = "gate triggered: joint 3D maps required by the plan were NOT built by this script; see page"
    out["complete"] = True
    C.write_result(OUT / "t5_captions.json", out, settings, sha)
    C.log(TAG, f"gate: {out['gate']}")
    C.ledger({"step": "t5_process", "accounting": "step", "wall_h": round((time.monotonic() - t0) / 3600, 4)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
