"""Plato round 3, U4: appending through a translator for the pairs round 2 skipped (rule U1, unchanged).

Random half of the reference pool arrives only through the arriving encoder (round 2's manifest
rule and seed, reproduced here and checked equal to round 2's manifest for the same pool). The
full-pool translator is refitted on the pairs-pool rows that do not arrive (three seeds, round
2's recipe); docked arriving rows are appended to the frozen target map by the map's placement.
Controls: ridge-rescaled refitted on the same rows (the translator's start; baseline) and a
translator trained on shuffled pairs (seed 42). No surgery arms (plan).
"""
from __future__ import annotations

import argparse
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
from experiments.plato_20261126.r2_t2_upgrade import map_scores, place, summ  # noqa: E402
from experiments.plato_20261126.plato_metrics import apply_ridge_rescaled  # noqa: E402

TAG = "r3_u4"
OUT = R.R3_ROOT / "u4"
EXPECTED = {
    "r2.t2.random_arrive_frac": 0.5,
    "r2.t2.manifest_seed": 2026112630,
    "r2.t2.rule_u1_min_ratio": 0.85,
    "r2.t2.rule_u1_max_native_drop_pts": 1.0,
    "r2.t2.ks": [15, 100, 400],
    "r2.t1.seeds": [42, 43, 44],
    "r2.t1.chosen_loss": "cos",
    "r2.t1.shuffle_seed": 54321,
    "stats.query_n_boot": 1000,
}
R2_MANIFEST_FOR_KIND = {"fw": "nomic_to_jina", "m2": "clip_to_dino"}


def random_half(n_ref: int, settings) -> np.ndarray:
    cfg = settings["r2"]["t2"]
    rng = np.random.default_rng(int(cfg["manifest_seed"]))
    arr = np.zeros(n_ref, bool)
    arr[rng.choice(n_ref, size=int(round(cfg["random_arrive_frac"] * n_ref)), replace=False)] = True
    return arr


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="*", default=None)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    settings, sha = R.load_r3_settings()
    R.assert_constants(settings, EXPECTED, TAG)
    cfg1, cfg2, cfg = settings["r2"]["t1"], settings["r2"]["t2"], settings["r3"]["u4"]
    ks = [int(k) for k in cfg2["ks"]]
    n_boot = int(settings["stats"]["query_n_boot"])
    seeds = [int(s) for s in cfg1["seeds"]]
    R.check_all(TAG)
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "u4_results.json"
    out = json.loads(p.read_text()) if p.exists() else {}
    for kk in ("settings_sha256", "settings_used", "timestamp_utc", "complete"):
        out.pop(kk, None)
    pairs = [x for x in cfg["pairs"] if a.pairs is None or x[0] in a.pairs]
    t0 = time.monotonic()
    with R.gpu_lease("r3-u4", "round 3 U4: full-pool translators refit, append to frozen maps", vram_gb=20):
        for kind in ("fw", "m2"):
            todo = [x for x in pairs if x[3] == kind and not (x[0] in out and out[x[0]].get("done"))]
            if not todo:
                continue
            man_path = C2.R2_ROOT / "manifests" / f"t1_{kind}.npz"
            assert man_path.exists(), "round 2's T1 manifest must exist (read-only)"
            mans = {kind: C2.build_or_load_t1_manifest(kind, settings)}
            E = C2.load_fw_encoders(settings, ("jina", "qwen3")) if kind == "fw" else C2.load_m2_encoders(settings)
            for name, src, tgt, _ in todo:
                R.check_all(TAG)
                tp = time.monotonic()
                ctx = T.build_ctx(settings, name, src, tgt, kind, E, mans)
                n_ref = len(ctx.Ys["ref"])
                arr = random_half(n_ref, settings)
                r2m = np.load(C2.R2_ROOT / "t2" / R2_MANIFEST_FOR_KIND[kind] / f"manifest_{R2_MANIFEST_FOR_KIND[kind]}.npz")
                same = bool(np.array_equal(r2m["random_arrive"], arr))
                if not same:
                    raise RuntimeError(f"HARD STOP: reproduced random half differs from round 2's manifest ({kind})")
                arr_idx, nat_idx = np.flatnonzero(arr), np.flatnonzero(~arr)
                po = ctx.man["pairs_order"]
                pos = np.sort(po[~arr[po]])
                assert not arr[pos].any() and len(np.intersect1d(pos, ctx.man["gallery_only"])) == 0, "translator would see arriving/gallery rows"
                X, Y = ctx.Xs["ref"][pos], ctx.Ys["ref"][pos]
                M = T.moments(X, Y)
                ridge = T.ridge_from_moments(M, ctx.Xs["val"], ctx.Ys["val"], list(cfg1["ridge_alphas"]))
                del M
                probe = T.ValProbe(ctx.Ys["val"], int(cfg1["val_k"]))
                tmap = ctx.tmap
                Cf, Wf = np.ascontiguousarray(tmap["c_fine"], np.float32), np.asarray(tmap["w_fine"], np.float64)
                qmap = {f: np.load(R.R1_ROOT / cfg["native_rebuild_maps"][src] / f"{f}.f32.npy") for f in ("pos_ref", "pos_q")}
                res = {"src": src, "tgt": tgt, "n_ref": int(n_ref), "n_arriving": int(len(arr_idx)), "n_pairs_refit": int(len(pos)),
                       "manifest_equals_round2": same, "ridge_alpha": ridge["best_alpha"], "arms": {}}
                nat_full = map_scores(tmap["pos_q"], tmap["pos_ref"], ctx.nn_t, ks)
                rb = map_scores(qmap["pos_q"], qmap["pos_ref"], ctx.nn_s, ks)
                res["native_map_full"] = summ(nat_full, n_boot)
                res["native_rebuild"] = summ(rb, n_boot)

                def append_arm(arm, fn, meta):
                    D_arr = fn(ctx.Xs["ref"][arr_idx]); D_q = fn(ctx.Xs["query"])
                    pos_arr, _ = place(D_arr, Cf, Wf); pos_q_arr, _ = place(D_q, Cf, Wf)
                    ref_pos = np.empty((n_ref, 3), np.float32)
                    ref_pos[nat_idx] = tmap["pos_ref"][nat_idx]; ref_pos[arr_idx] = pos_arr
                    pq = {"native_q_A": map_scores(tmap["pos_q"], ref_pos, ctx.nn_t, ks),
                          "arriving_q_B": map_scores(pos_q_arr, ref_pos, ctx.nn_s, ks)}
                    r15 = pq["arriving_q_B"]["k15"].mean() / nat_full["k15"].mean()
                    r100 = pq["arriving_q_B"]["k100"].mean() / nat_full["k100"].mean()
                    d15 = 100 * (pq["native_q_A"]["k15"].mean() - nat_full["k15"].mean())
                    d100 = 100 * (pq["native_q_A"]["k100"].mean() - nat_full["k100"].mean())
                    meets = bool(r15 >= cfg2["rule_u1_min_ratio"] and r100 >= cfg2["rule_u1_min_ratio"]
                                 and d15 >= -cfg2["rule_u1_max_native_drop_pts"] and d100 >= -cfg2["rule_u1_max_native_drop_pts"])
                    res["arms"][arm] = {"meta": meta, "scores": {g: summ(v, n_boot) for g, v in pq.items()},
                                        "ratio15": float(r15), "ratio100": float(r100), "native_change15_pts": float(d15),
                                        "native_change100_pts": float(d100),
                                        "ratio15_vs_rebuild": float(pq["arriving_q_B"]["k15"].mean() / rb["k15"].mean()),
                                        "meets_u1": meets}
                    R.log(TAG, f"{name} {arm}: ratio15 {r15:.3f} ratio100 {r100:.3f} native {d15:+.2f}/{d100:+.2f} meets {meets}")
                    out[name] = res
                    R.write_result(p, out, settings, sha)

                append_arm("ridge-rescaled (baseline)", lambda Z: apply_ridge_rescaled(Z, ridge), {"alpha": ridge["best_alpha"]})
                stalls = []
                for s in seeds:
                    m, meta, st = RT.train_with_stall_rule(
                        lambda ss: RT.train_translator_r3(X, Y, ctx.Xs["val"], probe, ridge, cfg1["chosen_loss"], ss, cfg1, "full"), s)
                    stalls += st
                    append_arm(f"translator-s{s}", lambda Z, m=m: T.dock_np(m, Z), {k: v for k, v in meta.items() if k != "history"})
                    RT.save_translator(OUT / "ckpt" / f"{name}_s{s}.pt", m, ridge, meta)
                    del m
                Ysh = Y[np.random.default_rng(int(cfg1["shuffle_seed"])).permutation(len(Y))]
                Msh = T.moments(X, Ysh)
                ridge_sh = T.ridge_from_moments(Msh, ctx.Xs["val"], ctx.Ys["val"], list(cfg1["ridge_alphas"]))
                m, meta = RT.train_translator_r3(X, Ysh, ctx.Xs["val"], probe, ridge_sh, cfg1["chosen_loss"], 42, cfg1, "full")
                append_arm("ctrl-shuffled-translator", lambda Z, m=m: T.dock_np(m, Z), {k: v for k, v in meta.items() if k != "history"})
                del m, X, Y, Ysh, probe
                res["stalls"] = stalls
                tr = [res["arms"][f"translator-s{s}"]["meets_u1"] for s in seeds]
                res["rule_u1"] = {"met": bool(all(tr)), "per_seed": tr, "baseline_ridge_meets": res["arms"]["ridge-rescaled (baseline)"]["meets_u1"],
                                  "control_shuffled_meets": res["arms"]["ctrl-shuffled-translator"]["meets_u1"],
                                  "reading": "every translator seed must meet both ratio lines and both native lines (worst seed decides)"}
                res["done"] = True
                res["wall_s"] = round(time.monotonic() - tp, 1)
                out[name] = res
                R.write_result(p, out, settings, sha)
                torch.cuda.empty_cache()
            del E
    out["complete"] = all(x[0] in out and out[x[0]].get("done") for x in cfg["pairs"])
    R.write_result(p, out, settings, sha)
    R.ledger({"step": "u4_process", "accounting": "step", "wall_h": round((time.monotonic() - t0) / 3600, 4)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
