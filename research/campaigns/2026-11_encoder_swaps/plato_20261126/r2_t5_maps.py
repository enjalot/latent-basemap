"""Plato round 2, T5 follow-on required by the gate: joint 3D maps for the single best arm.

The T5 gate triggered, so (plan §T5) joint 3D maps are built for the single best arm at the two
held-out sizes, three seeds, with round 1's P5-pre map machinery (cuML 3D UMAP, the four map
metrics, the image-only DINOv2 baseline). Map seed s uses the translator trained with seed s
(retrained here with T5's frozen recipe; its ambient share is re-scored and printed beside T5's
as a consistency check, since the T5 run did not store the docked captions).
"""
from __future__ import annotations

import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.plato_20261126 import r2_common as C  # noqa: E402
from experiments.plato_20261126 import r2_t1_translators as T  # noqa: E402
from experiments.plato_20261126 import p5_pre_linear_ceiling as P5  # noqa: E402
from experiments.plato_20261126.plato_metrics import fit_ridge_rescaled, l2_normalize  # noqa: E402

TAG = "r2_t5_maps"
OUT = C.R2_ROOT / "t5"
EXPECTED = {"r2.t5.map_seeds": [42, 43, 44], "r2.t5.map_backend": "cuml", "r2.t5.map_n_neighbors": 15,
            "r2.t5.eval_ns": [10000, 100000], "p5_pre.n_boot": 1000, "p5_pre.max_queries_per_mod": 10000}


def main() -> int:
    torch.backends.cuda.matmul.allow_tf32 = False
    settings, sha = C.load_r2_settings()
    cfg = settings["r2"]["t5"]
    C.assert_constants(settings, {**EXPECTED, "r2.t5.map_arm": cfg["map_arm"]}, TAG)
    C.redirect_round1_leases()
    t5 = C.load_settings_by_sha  # noqa: F841
    import json
    t5res = json.loads((OUT / "t5_captions.json").read_text())
    assert t5res["gate"]["triggered"] and t5res["gate"]["best_arm"] == cfg["map_arm"], "gate/arm mismatch"
    loss = cfg["map_arm"].split("translator-")[1]
    cfg1 = settings["r2"]["t1"]
    n_boot = int(settings["p5_pre"]["n_boot"]); mq = int(settings["p5_pre"]["max_queries_per_mod"])
    cache = C.R1_ROOT / "cache"
    dino = l2_normalize(np.load(cache / "monet250k_dino_pca768.f16.npy").astype(np.float32))
    cap = l2_normalize(np.load(cache / "monet250k_captions_stripped_qwen3.f16.npy").astype(np.float32))
    sp = np.load(C.R1_ROOT / "p5_pre" / "monet250k_split.npz")
    tr, va, te = sp["train_idx"], sp["val_idx"], sp["test_idx"]
    Xtr, Ytr, Xva, Yva, Xte, Ite = cap[tr], dino[tr], cap[va], dino[va], cap[te], dino[te]
    work = OUT / "tmp_umap"
    C.assert_writable(work); work.mkdir(parents=True, exist_ok=True)
    out = {"arm": cfg["map_arm"], "pairing": "map seed s uses translator seed s", "scales": {}}
    t0 = time.monotonic()
    with C.gpu_lease("r2-t5-maps", "round 2 T5 joint 3D maps (cuML UMAP)", vram_gb=20):
        probe = T.ValProbe(Yva, int(cfg1["val_k"]))
        ridge = fit_ridge_rescaled(Xtr, Ytr, Xva, Yva, alphas=tuple(settings["p5_pre"]["ridge_alphas"]))
        docked = {}
        for s in cfg["map_seeds"]:
            m, meta = T.train_translator(Xtr, Ytr, Xva, probe, ridge, loss, s, cfg1, "100000")
            docked[s] = (T.dock_np(m, Xte), {k: v for k, v in meta.items() if k != "history"})
            del m
        for n in cfg["eval_ns"]:
            C.check_wall(); C.check_kernel_journal()
            img_q = P5._select_eval_query_indices(n, mq, seed=42)
            dsub = Ite[:n]
            raw, _ = P5._call_faiss_topk(dsub[img_q], dsub, k=16, use_gpu=True)
            truth = P5._drop_self_from_topk(raw, img_q, k=15)
            base = []
            for s in cfg["map_seeds"]:
                cb = P5.build_3d_umap_coords(dsub, seed=s, n_neighbors=int(cfg["map_n_neighbors"]), backend="cuml", work_dir=work)
                b = P5.compute_within_image_b15(cb, truth, img_q)
                base.append({"seed": s, **P5._safe_bootstrap_mean_ci(b, n_resamples=n_boot, seed=s)})
            base_mean = float(np.mean([x["mean"] for x in base]))
            seeds_res, amb_check = [], {}
            for s in cfg["map_seeds"]:
                That, meta = docked[s]
                amb = P5.evaluate_ambient_space(dsub, That[:n], max_queries_per_mod=mq, n_boot=n_boot, use_gpu=True, seed=42, compute_mknn=False)
                amb_check[str(s)] = {"opp15_retrained": amb["opp_mod_share_k15"]["overall"]["mean"],
                                     "opp15_t5_run": t5res["arms"][cfg["map_arm"]]["by_n"][str(n)]["per_seed"][str(s)]["opp_mod_share_k15"]["overall"]["mean"],
                                     "translator_meta": meta}
                joint = np.ascontiguousarray(np.vstack([dsub, That[:n]]), np.float32)
                coords = P5.build_3d_umap_coords(joint, seed=s, n_neighbors=int(cfg["map_n_neighbors"]), backend="cuml", work_dir=work)
                sr = P5.evaluate_3d_joint_map_seed(coords, n_pairs=n, true_dino_top15=truth, img_q=img_q,
                                                   dino_only_b15_mean=base_mean, n_boot=n_boot, seed=s)
                seeds_res.append(sr)
                C.log(TAG, f"N={n} seed {s}: map opp15 {sr['opp_mod_share_k15']['overall']['mean']:.4f} "
                           f"(img {sr['opp_mod_share_k15']['image_queries']['mean']:.4f} cap {sr['opp_mod_share_k15']['text_queries']['mean']:.4f}) "
                           f"sep AUC {sr['modality_linear_sep_auc']['mean_auc']:.3f} B15 retention {sr['within_image_b15']['retention_ratio']}")
            out["scales"][str(n)] = {"dino_only_3d_baseline": {"mean_b15": base_mean, "per_seed": base},
                                     "map_3d": P5.aggregate_3d_map_seeds(seeds_res), "ambient_consistency": amb_check}
            C.write_result(OUT / "t5_maps.json", out, settings, sha)
    out["complete"] = True
    C.write_result(OUT / "t5_maps.json", out, settings, sha)
    C.ledger({"step": "t5_maps_process", "accounting": "step", "wall_h": round((time.monotonic() - t0) / 3600, 4)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
