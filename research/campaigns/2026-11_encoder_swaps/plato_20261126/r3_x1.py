"""Plato round 3, X1: a translator trained to convergence (measurement).

Round 2's full-pool translators all stopped at the step/epoch cap. Here the cap is raised eightfold
(max_steps and the full-pool epoch cap), early stopping unchanged, one seed, for qwen3_to_jina and
siglip2_to_dino; scored with round 2's Stage 1 code (exact search, 4,096 queries) and compared
with round 2's three capped seeds (their per-query arrays, read-only) and whitened Procrustes.
"""
from __future__ import annotations

import copy
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.plato_20261126 import r3_common as R  # noqa: E402
from experiments.plato_20261126 import r2_common as C2  # noqa: E402
from experiments.plato_20261126 import r2_t1_translators as T  # noqa: E402
from experiments.plato_20261126 import r3_trans as RT  # noqa: E402
from experiments.plato_20261126.plato_metrics import paired_bootstrap_diff_ci  # noqa: E402

TAG = "r3_x1"
OUT = R.R3_ROOT / "x1"
EXPECTED = {"r3.x1.pairs": ["qwen3_to_jina", "siglip2_to_dino"], "r3.x1.cap_factor": 8, "r3.x1.max_steps": 96000,
            "r3.x1.max_epochs_full": 64, "r3.x1.seed": 42, "r2.t1.max_steps": 12000, "r2.t1.max_epochs": {"25000": 200, "100000": 60, "full": 8},
            "r2.t1.chosen_loss": "cos", "stats.query_n_boot": 1000}


def main() -> int:
    torch.backends.cuda.matmul.allow_tf32 = False
    settings, sha = R.load_r3_settings()
    R.assert_constants(settings, EXPECTED, TAG)
    cfg1 = settings["r2"]["t1"]; cfg = settings["r3"]["x1"]
    assert cfg["max_steps"] == cfg["cap_factor"] * cfg1["max_steps"] and cfg["max_epochs_full"] == cfg["cap_factor"] * cfg1["max_epochs"]["full"]
    long_cfg = copy.deepcopy(cfg1)
    long_cfg["max_steps"] = int(cfg["max_steps"]); long_cfg["max_epochs"]["full"] = int(cfg["max_epochs_full"])
    n_boot = int(settings["stats"]["query_n_boot"])
    R.check_all(TAG)
    OUT.mkdir(parents=True, exist_ok=True)
    pairs = {p[0]: p for p in cfg1["pairs"]}
    r2b = json.loads((C2.R2_ROOT / "t1" / "t1_budgets.json").read_text())
    out = {"pairs": {}}
    t0 = time.monotonic()
    with R.gpu_lease("r3-x1", "round 3 X1: full-pool translators with the cap raised eightfold", vram_gb=20):
        for kind in ("fw", "m2"):
            todo = [n for n in cfg["pairs"] if pairs[n][3] == kind]
            if not todo:
                continue
            mans = {kind: C2.build_or_load_t1_manifest(kind, settings)}
            encs = tuple(sorted({e for n in todo for e in pairs[n][1:3]}))
            E = C2.load_fw_encoders(settings, encs) if kind == "fw" else C2.load_m2_encoders(settings)
            for name in todo:
                R.check_all(TAG)
                _, src, tgt, _ = pairs[name]
                ctx = T.build_ctx(settings, name, src, tgt, kind, E, mans)
                X, Y = T.train_pairs(ctx, "full", False, settings)
                M = T.moments(X, Y)
                ridge = T.ridge_from_moments(M, ctx.Xs["val"], ctx.Ys["val"], list(cfg1["ridge_alphas"]))
                del M
                probe = T.ValProbe(ctx.Ys["val"], int(cfg1["val_k"]))
                s = int(cfg["seed"])
                m, meta, st = RT.train_with_stall_rule(
                    lambda ss: T.train_translator(X, Y, ctx.Xs["val"], probe, ridge, cfg1["chosen_loss"], ss, long_cfg, "full"), s)
                RT.save_translator(OUT / "ckpt" / f"{name}_full_x8_s{s}.pt", m, ridge, meta)
                pq = T.score_dock(ctx, T.dock_np(m, ctx.Xs["query"]), T.dock_np(m, ctx.Xg))
                R.save_npz(OUT / f"perq_{name}_x8_s{s}.npz", **pq)
                summ = T.summarize(pq, ctx, n_boot)
                ref = {}
                for arm in ["whitened-procrustes"] + [f"translator-cos-s{q}" for q in cfg1["seeds"]]:
                    z = np.load(C2.R2_ROOT / "t1" / "perq" / f"{name}__full__{arm}.npz")
                    ref[arm] = {k: z[k] for k in z.files if k != "meta"}
                diffs = {}
                for key in ("A15", "A100", "A400", "B15", "B400"):
                    diffs[key] = {"vs_r2_capped_s42": paired_bootstrap_diff_ci(100 * pq[key].astype(np.float64), 100 * ref[f"translator-cos-s{s}"][key].astype(np.float64), n_boot=n_boot, seed=5),
                                  "vs_whitened": paired_bootstrap_diff_ci(100 * pq[key].astype(np.float64), 100 * ref["whitened-procrustes"][key].astype(np.float64), n_boot=n_boot, seed=6)}
                r2_seeds = {str(q): {k: float(100 * ref[f"translator-cos-s{q}"][k].mean()) for k in ("A15", "A100", "A400", "B15", "B400", "D400")} for q in cfg1["seeds"]}
                r2_meta = [mm for mm in r2b["pairs"][name]["budgets"]["full"]["translator"].get("meta", [])] if isinstance(r2b["pairs"][name]["budgets"]["full"]["translator"].get("meta"), list) else r2b["pairs"][name]["budgets"]["full"]["translator"].get("meta")
                out["pairs"][name] = {"long": {"meta": {k: v for k, v in meta.items() if k != "history"}, "history": meta["history"], "stalls": st,
                                               "summary": summ, "means": {k: float(100 * pq[k].mean()) for k in ("A15", "A100", "A400", "B15", "B400", "D400")}},
                                      "r2_capped_seeds": r2_seeds, "r2_capped_meta": r2_meta,
                                      "whitened": {k: float(100 * ref["whitened-procrustes"][k].mean()) for k in ("A15", "A100", "A400", "B15", "B400", "D400")},
                                      "diffs": diffs, "n_pairs": int(len(X))}
                R.log(TAG, f"{name}: steps {meta['steps']} best {meta['best_step']} ({meta['stopped']}) val {meta['val0']:.4f}->{meta['val_best']:.4f}; "
                           f"A400 {100 * pq['A400'].mean():.2f} vs r2 s{s} {r2_seeds[str(s)]['A400']:.2f}; B400 {100 * pq['B400'].mean():.2f}")
                R.write_result(OUT / "x1_results.json", out, settings, sha)
                del m, X, Y, probe, ctx
                torch.cuda.empty_cache()
            del E
    out["complete"] = True
    R.write_result(OUT / "x1_results.json", out, settings, sha)
    R.ledger({"step": "x1_process", "accounting": "step", "wall_h": round((time.monotonic() - t0) / 3600, 4)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
