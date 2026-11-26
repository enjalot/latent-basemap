"""Generate every table and every number on the round-2 pages from result JSON files.

  python r2_tables.py --page PATH --section NAME   # replaces the block between
                                                   # <!-- BEGIN R2_TABLES NAME --> and <!-- END R2_TABLES NAME -->
Each result JSON is verified against the round-2 freeze it ran under (hash + settings_used);
a mismatch is a hard stop.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.plato_20261126 import r2_common as C  # noqa: E402
from experiments.plato_20261126.plato_settings import verify_result_settings  # noqa: E402

R2 = C.R2_ROOT


def load(rel: str) -> dict[str, Any]:
    d = json.loads((R2 / rel).read_text())
    sha = d["settings_sha256"]
    verify_result_settings(d, C.load_settings_by_sha(sha), sha, context=rel)
    return d


def f2(x, nd=2):
    return "—" if x is None else f"{x:.{nd}f}"


def pts(ci: dict, scale=100.0) -> str:
    return f"{scale * ci['mean']:.2f} [{scale * ci['ci_low']:.2f}, {scale * ci['ci_high']:.2f}]"


def yn(b) -> str:
    return "`MET`" if b else "`MISSED`"


PAIR_ORDER = ["qwen3_to_jina", "nomic_to_jina", "jina_to_qwen3", "clip_to_siglip2", "siglip2_to_clip", "siglip2_to_dino", "clip_to_dino"]


# ------------------------------------------------------------------------------------------ T1
def t1_loss() -> str:
    d = load("t1/t1_loss_choice.json")
    out = [f"Settings hash: `{d['settings_sha256'][:12]}…`. Validation metric `val_nn15`: docked validation rows searched among the target's native validation vectors (16,384), share of the target's own 15 nearest found (self and partner excluded). Gain = best checkpoint minus step 0 (step 0 is the ridge solution).", "",
           "| Pair | Loss | Seeds | Step-0 val (%) | Seed-mean gain (pts) | Seed range (pts) | Best steps |", "| --- | --- | ---: | ---: | ---: | --- | --- |"]
    for p, blk in d["pairs"].items():
        for loss, runs in blk["runs"].items():
            g = [100 * r["val_gain"] for r in runs]
            tau = f" (τ={blk['centroid_tau_chosen']})" if loss == "centroid" else ""
            out.append(f"| `{p}` | `{loss}`{tau} | {len(runs)} | {100 * runs[0]['val0']:.2f} | {np.mean(g):+.2f} | {min(g):+.2f} to {max(g):+.2f} | {', '.join(str(r['best_step']) for r in runs)} |")
    out += ["", "Centroid temperature scan (seed 42):", "", "| Pair | τ | val gain (pts) |", "| --- | ---: | ---: |"]
    for p, blk in d["pairs"].items():
        for t, m in blk["centroid_tau_scan"].items():
            out.append(f"| `{p}` | {t} | {100 * m['val_gain']:+.2f} |")
    out += ["", "Mean seed-mean gain over the two pairs: " + ", ".join(f"`{k}` {100 * v:+.2f}" for k, v in d["mean_val_gain_over_pairs"].items())
            + f". **Chosen and frozen: `{d['chosen_loss']}`.**"]
    return "\n".join(out)


def _t1_rules_rows(d):
    rows = []
    for p in PAIR_ORDER:
        if p not in d["pairs"]:
            continue
        r = d["pairs"][p]["rules"]
        rows.append((p, r))
    return rows


def t1_rules() -> str:
    d = load("t1/t1_budgets.json")
    out = ["**Rule T1** (at 100K pairs: translator finds >= 3.0 more points of the target's 400 nearest than `whitened-procrustes`, paired query-bootstrap CI clear of zero, and loses no more than 1.0 point on the arriving encoder's own 400; conservative reading: the worst of three seeds must also meet both lines).", "",
           "| Pair | Translator gain A400 (pts) [CI] | Seed gains | Own-400 change (pts) | Seed own-400 changes | T1 | Ridge (step 0) gain | Ridge meets | Shuffled-translator meets | Random-rotation meets |",
           "| --- | --- | --- | --- | --- | :---: | --- | :---: | :---: | :---: |"]
    for p, r in _t1_rules_rows(d):
        t = r["T1"]["translator"]
        rb = r["T1"]["baseline_ridge_rescaled (translator step 0)"]
        out.append(f"| `{p}` | {t['gain_A400_pts']['diff_mean']:+.2f} [{t['gain_A400_pts']['ci_low']:+.2f}, {t['gain_A400_pts']['ci_high']:+.2f}] | "
                   f"{', '.join(f'{x:+.2f}' for x in t['seed_gain_A400_pts'])} | {t['change_B400_pts']['diff_mean']:+.2f} | "
                   f"{', '.join(f'{x:+.2f}' for x in t['seed_change_B400_pts'])} | {yn(t['meets'])} | {rb['gain_A400_pts']['diff_mean']:+.2f} | "
                   f"`{rb['meets']}` | `{r['T1']['ctrl-shuffled-translator']['meets']}` | `{r['T1']['ctrl-random-rot']['meets']}` |")
    out += ["", "**Rule T2** (translator at the full pairs pool gains >= 3.0 points at A400 over the translator at 100K, CI clear of zero; conservative: worst seed too).", "",
            "| Pair | Pairs pool | Translator full - 100K (pts) [CI] | Seed gains | T2 | Ridge full - 100K | Whitened full - 100K | Shuffled-translator full - 100K | Shuffled meets |",
            "| --- | ---: | --- | --- | :---: | ---: | ---: | ---: | :---: |"]
    for p, r in _t1_rules_rows(d):
        t = r["T2"]["translator"]
        g = t["gain_full_vs_100k_A400_pts"]
        out.append(f"| `{p}` | {d['pairs'][p]['n_pairs_pool']:,} | {g['diff_mean']:+.2f} [{g['ci_low']:+.2f}, {g['ci_high']:+.2f}] | "
                   f"{', '.join(f'{x:+.2f}' for x in t['seed_gain_pts'])} | {yn(t['meets'])} | "
                   f"{r['T2']['ridge-rescaled']['gain_full_vs_100k_A400_pts']['diff_mean']:+.2f} | {r['T2']['whitened-procrustes']['gain_full_vs_100k_A400_pts']['diff_mean']:+.2f} | "
                   f"{r['T2']['ctrl-shuffled-translator']['gain_full_vs_100k_A400_pts']['diff_mean']:+.2f} | `{r['T2']['ctrl-shuffled-translator']['meets']}` |")
    return "\n".join(out)


def t1_stage1() -> str:
    d = load("t1/t1_budgets.json")
    out = ["Exact search, 4,096 queries, 1,000-resample query bootstrap (translator rows: per-query mean over three seeds; seed range of the mean in the last column). `A` = share of the target's true k nearest found by the docked query among the target-native pool; `B` = share of the arriving encoder's own k nearest found there; `D400` = distortion (docked query vs docked gallery-only rows, arriving truth among those rows). Centroid gap = median over gallery-only rows of (native cos to nearest frozen fine centroid minus docked cos).", "",
           "| Pair | Pairs | Arm | A15 | A100 | A400 | B15 | B400 | D400 | Centroid gap (median) | Docked below native p50 - 0.033 | Seed range A400 |",
           "| --- | --- | --- | --- | --- | --- | --- | --- | --- | ---: | ---: | --- |"]
    for p in PAIR_ORDER:
        if p not in d["pairs"]:
            continue
        for b, br in d["pairs"][p]["budgets"].items():
            for arm in ("ctrl-random-rot", "ctrl-shuffled-translator", "whitened-procrustes", "ridge-rescaled", "translator"):
                if arm not in br:
                    continue
                s = br[arm]["summary"]
                sr = ""
                if arm == "translator":
                    v = br[arm]["seed_means"]["A400"]
                    sr = f"{100 * min(v):.2f} to {100 * max(v):.2f}"
                cc = s["centroid_cos"]
                out.append(f"| `{p}` | {b} | `{arm}` | {pts(s['A15'])} | {pts(s['A100'])} | {pts(s['A400'])} | {pts(s['B15'])} | {pts(s['B400'])} | {pts(s['D400'])} | "
                           f"{cc['gap_median']:.4f} | {100 * cc['docked_below_native_p50_minus_0.033']:.1f}% | {sr} |")
    return "\n".join(out)


def t1_train() -> str:
    d = load("t1/t1_budgets.json")
    out = ["| Pair | Pairs | Seed | Steps | Best step | Stopped | val step 0 (%) | val best (%) | Ridge alpha |", "| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |"]
    for p in PAIR_ORDER:
        if p not in d["pairs"]:
            continue
        for b, br in d["pairs"][p]["budgets"].items():
            for m in br["translator"]["train_meta"]:
                out.append(f"| `{p}` | {b} ({m['n_pairs']:,}) | {m['seed']} | {m['steps']} | {m['best_step']} | {m['stopped']} | {100 * m['val0']:.2f} | {100 * m['val_best']:.2f} | {m['ridge_alpha']} |")
    return "\n".join(out)


def t1_map() -> str:
    d = load("t1/t1_map.json")
    out = ["Map score = share of the true k nearest (target truth `A`, arriving truth `B`) among the k nearest in the frozen 3D map. Translator rows: mean of three seeds (seed range in brackets). Round-1 rows are copied from `p1_stage2.json`; for pairs round 1 did not place, round 1's recipes were run here and are labelled so.", "",
           "| Pair | Method | A15 | A100 | A400 | B15 | B400 |", "| --- | --- | --- | --- | --- | --- | --- |"]

    def cell(x):
        if "ci_low" in x and "seed_min" not in x:
            return pts(x)
        if "seed_min" in x:
            return f"{100 * x['mean']:.2f} ({100 * x['seed_min']:.2f}–{100 * x['seed_max']:.2f})"
        return f"{100 * x['mean']:.2f}"
    for p in PAIR_ORDER:
        if p not in d["pairs"]:
            continue
        for meth, sc in d["pairs"][p].items():
            out.append(f"| `{p}` | {meth} | " + " | ".join(cell(sc[t][k]) for t, k in (("A_truth", "k15"), ("A_truth", "k100"), ("A_truth", "k400"), ("B_truth", "k15"), ("B_truth", "k400"))) + " |")
    return "\n".join(out)


def t1_summary() -> str:
    d = load("t1/t1_budgets.json")
    miss, met = [], []
    cfg = C.load_settings_by_sha(d["settings_sha256"])["r2"]["t1"]
    thr1, thrB = float(cfg["rule_t1_min_gain_pts"]), float(cfg["rule_t1_max_own400_loss_pts"])
    for p, r in _t1_rules_rows(d):
        t = r["T1"]["translator"]
        fails = []
        if t["gain_A400_pts"]["diff_mean"] < thr1:
            fails.append("gain under the line")
        if t["gain_A400_pts"]["ci_low"] <= 0:
            fails.append("CI not clear of zero")
        if min(t["seed_gain_A400_pts"]) < thr1:
            fails.append("worst seed gain under the line")
        if t["change_B400_pts"]["diff_mean"] < -thrB or min(t["seed_change_B400_pts"]) < -thrB:
            fails.append("own-400 loss beyond the line")
        line = (f"`{p}`: translator {t['gain_A400_pts']['diff_mean']:+.2f} pts A400 over whitened Procrustes at 100K "
                f"[{t['gain_A400_pts']['ci_low']:+.2f}, {t['gain_A400_pts']['ci_high']:+.2f}], worst seed {min(t['seed_gain_A400_pts']):+.2f}, own-400 change {t['change_B400_pts']['diff_mean']:+.2f}"
                + (f" (fails: {', '.join(fails)})" if fails else ""))
        (met if t["meets"] else miss).append(line)
    full_runs = [(p, m) for p in d["pairs"] for b, br in d["pairs"][p]["budgets"].items() if b == "full" for m in br["translator"]["train_meta"]]
    capped = sorted({p for p, m in full_runs if m["stopped"] == "max_steps"})
    n_cap = sum(m["stopped"] == "max_steps" for _, m in full_runs)
    t2m, t2x = [], []
    for p, r in _t1_rules_rows(d):
        g = r["T2"]["translator"]["gain_full_vs_100k_A400_pts"]
        line = f"`{p}`: full pool minus 100K {g['diff_mean']:+.2f} pts [{g['ci_low']:+.2f}, {g['ci_high']:+.2f}]"
        (t2m if r["T2"]["translator"]["meets"] else t2x).append(line)
    ctrl_ok = all(not r["T1"]["ctrl-shuffled-translator"]["meets"] and not r["T1"]["ctrl-random-rot"]["meets"] for _, r in _t1_rules_rows(d))
    ctrl2 = all(not r["T2"]["ctrl-shuffled-translator"]["meets"] for _, r in _t1_rules_rows(d))
    base_fail = [p for p, r in _t1_rules_rows(d) if not r["T1"]["baseline_ridge_rescaled (translator step 0)"]["meets"]]
    out = ["**Decision tests (generated). Misses first.**", "",
           f"- **Rule T1 missed** on {len(miss)} of {len(miss) + len(met)} pairs" + (": " + "; ".join(miss) if miss else "") + ".",
           f"- **Rule T2 missed** on {len(t2x)} of {len(t2x) + len(t2m)} pairs" + (": " + "; ".join(t2x) if t2x else "") + ".",
           f"- Rule T1 met on {len(met)} pairs" + (": " + "; ".join(met) if met else "") + ".",
           f"- Rule T2 met on {len(t2m)} pairs" + (": " + "; ".join(t2m) if t2m else "") + ".",
           f"- Controls fail T1 on every pair (shuffled-pair translator, random rotation): `{ctrl_ok}`; shuffled translator fails T2 on every pair: `{ctrl2}`.",
           f"- The baseline the translator starts from (ridge at the same pairs) fails T1 on {len(base_fail)} of {len(_t1_rules_rows(d))} pairs, so the rule can fail on the baseline.",
           f"- Loss frozen for all later runs: `{d['chosen_loss']}`.",
           f"- **Training cap bound at the full pool:** {n_cap} of {len(full_runs)} full-pool translator runs stopped at the frozen step/epoch cap, not by patience, on {len(capped)} pairs "
           f"({', '.join(f'`{p}`' for p in capped)}); full-pool scores are those of capped training, so T2 is measured against a cap that bound.",
           f"- **Runs that never improved on their ridge start** (best checkpoint = step 0, kept by design): "
           + (", ".join(f"`{p}` {b} seed {m['seed']}" for p in d["pairs"] for b, br in d["pairs"][p]["budgets"].items() for m in br["translator"]["train_meta"] if m["best_step"] == 0) or "none") + "."]
    return "\n".join(out)


# ------------------------------------------------------------------------------------------ T3/T4
def t3_tables() -> str:
    d = load("t3/t3_rooms.json")
    cfg_thr = (0.10, 0.20)
    out = ["Regret of a candidate for encoder E = 1 - (its excess share of E's true 15 nearest) / (excess of E's own seed-42 rooms); excess = share minus the row mass the room (in-room) or six-room window holds. `own-E-s43` is E's own rooms at another seed (a seed-noise reference). `ctrl-random-same-sizes` = joint-0.5 labels shuffled across rows. AMI ratio = AMI(candidate, own-E) / AMI(own-E s42, own-E s43), a measurement.", ""]
    for pid, blk in d["pairs"].items():
        ea, eb = blk["enc_a"], blk["enc_b"]
        out += [f"#### `{pid}` (N = {blk['N']:,})", "",
                f"| K | Candidate | {ea} six regret [CI] | {ea} in regret | {eb} six regret [CI] | {eb} in regret | A1 thresholds both | AMI ratio {ea} / {eb} | Largest room share | Size CV |",
                "| ---: | --- | --- | ---: | --- | ---: | :---: | --- | ---: | ---: |"]
        for K, kb in blk["per_K"].items():
            for cn, c in kb["candidates"].items():
                ok = all(c[e]["regret_six"] <= cfg_thr[0] and c[e]["regret_in"] <= cfg_thr[1] for e in (ea, eb))
                am = " / ".join(f2(c[e]["ami"]["ratio_to_seed_ceiling"], 3) if "ami" in c[e] else "—" for e in (ea, eb))
                out.append(f"| {K} | `{cn}` | {c[ea]['regret_six']:.3f} [{c[ea]['regret_six_ci'][0]:.3f}, {c[ea]['regret_six_ci'][1]:.3f}] | {c[ea]['regret_in']:.3f} | "
                           f"{c[eb]['regret_six']:.3f} [{c[eb]['regret_six_ci'][0]:.3f}, {c[eb]['regret_six_ci'][1]:.3f}] | {c[eb]['regret_in']:.3f} | `{ok}` | {am} | "
                           f"{100 * c['sizes']['largest_share']:.2f}% | {c['sizes']['cv']:.2f} |")
        out.append("")
    if "triangle" in d:
        tri = d["triangle"]
        encs = tri["encoders"]
        out += ["#### MONET triangle, one joint partition (equal weights)", "",
                "| K | Candidate | " + " | ".join(f"{e} six / in regret" for e in encs) + " | A1 thresholds all three | Largest room share |",
                "| ---: | --- | " + " | ".join("---" for _ in encs) + " | :---: | ---: |"]
        for K, kb in tri["per_K"].items():
            for cn, c in kb["candidates"].items():
                ok = all(c[e]["regret_six"] <= cfg_thr[0] and c[e]["regret_in"] <= cfg_thr[1] for e in encs)
                out.append(f"| {K} | `{cn}` | " + " | ".join(f"{c[e]['regret_six']:.3f} / {c[e]['regret_in']:.3f}" for e in encs) + f" | `{ok}` | {100 * c['sizes']['largest_share']:.2f}% |")
    return "\n".join(out)


def t3_summary() -> str:
    d = load("t3/t3_rooms.json")
    miss, met = [], []
    for pid, blk in d["pairs"].items():
        dec = blk["decision_A1"]
        ea, eb = blk["enc_a"], blk["enc_b"]
        best = {}
        for K, kb in blk["per_K"].items():
            c = kb["candidates"]
            w = min((cn for cn in c if cn.startswith("joint")), key=lambda cn: max(c[cn][ea]["regret_six"], c[cn][eb]["regret_six"]))
            best[K] = (w, c[w][ea]["regret_six"], c[w][ea]["regret_in"], c[w][eb]["regret_six"], c[w][eb]["regret_in"])
        detail = "; ".join(f"K={K}: {w} six {a6:.3f}/{b6:.3f}, in {ai:.3f}/{bi:.3f}" for K, (w, a6, ai, b6, bi) in best.items())
        ctrl_fail = all(not v["other_candidates_meet"].get("ctrl-random-same-sizes", False) for v in dec["per_K"].values())
        clear = []
        for K, v in dec["per_K"].items():
            c = blk["per_K"][K]["candidates"]
            for w in v["passing_w"]:
                cn = f"joint-w{w}"
                ok = all(c[cn][e]["regret_six_ci"][1] <= 0.10 and c[cn][e]["regret_in_ci"][1] <= 0.20 for e in (ea, eb))
                clear.append(f"K={K} w={w}: {'upper CI bounds under both lines' if ok else 'an upper CI bound crosses a line'}")
        own_pass = [f"K={K}: {cn}" for K, v in dec["per_K"].items() for cn, ok in v["other_candidates_meet"].items() if ok and cn.startswith("own-") and not cn.endswith("-s43")]
        line = (f"`{pid}` ({ea}/{eb}): largest K = {dec['largest_K']}; lowest-max-regret joint per K: {detail}; random control fails at every K: `{ctrl_fail}`; "
                f"passing settings: {'; '.join(clear) if clear else 'none'}; one encoder's OWN rooms already meet both lines (control does not fail) at: {', '.join(own_pass) if own_pass else 'no K'}")
        (met if dec["largest_K"] is not None else miss).append(line)
    out = ["**Decision test A1 (generated). Misses first.**", ""]
    out += [f"- **A1 missed (no K):** {m}." for m in miss]
    out += [f"- A1 met: {m}." for m in met]
    # own-B scored for A (round 1's cross case)
    cross = []
    for pid, blk in d["pairs"].items():
        ea, eb = blk["enc_a"], blk["enc_b"]
        for K, kb in blk["per_K"].items():
            c = kb["candidates"]
            cross.append(f"`{pid}` K={K}: own-{eb} for {ea} six {c[f'own-{eb}'][ea]['regret_six']:.3f}, own-{ea} for {eb} six {c[f'own-{ea}'][eb]['regret_six']:.3f}")
    out += ["", "Control and baseline readings: " + "; ".join(cross[:4]) + " (full list in the table)."]
    if (R2 / "t3" / "t3_confirm19m.json").exists():
        c = load("t3/t3_confirm19m.json")
        jc = c["candidates"][f"joint-w{c['w']}"]
        out.append(f"- 19.3M confirmation (K={c['K']}, w={c['w']}; {c['why']}): DINO six/in regret {jc['dino']['regret_six']:.3f}/{jc['dino']['regret_in']:.3f}, CLIP {jc['clip']['regret_six']:.3f}/{jc['clip']['regret_in']:.3f}; A1 thresholds met: `{c['a1_thresholds_met']}`; own partitions that also meet both lines at 19.3M: "
                   + (", ".join(cn for cn in c["candidates"] if cn.startswith("own-") and all(c["candidates"][cn][e]["regret_six"] <= 0.10 and c["candidates"][cn][e]["regret_in"] <= 0.20 for e in ("dino", "clip"))) or "none") + ".")
    return "\n".join(out)


def t3_confirm() -> str:
    c = load("t3/t3_confirm19m.json")
    out = [f"N = {c['N']:,}, K = {c['K']}, w = {c['w']} ({c['why']}); e-means path {c['emeans_path']}.", "",
           "| Candidate | DINO six regret [CI] | DINO in regret | CLIP six regret [CI] | CLIP in regret | Largest room share |", "| --- | --- | ---: | --- | ---: | ---: |"]
    for cn, x in c["candidates"].items():
        out.append(f"| `{cn}` | {x['dino']['regret_six']:.3f} [{x['dino']['regret_six_ci'][0]:.3f}, {x['dino']['regret_six_ci'][1]:.3f}] | {x['dino']['regret_in']:.3f} | "
                   f"{x['clip']['regret_six']:.3f} [{x['clip']['regret_six_ci'][0]:.3f}, {x['clip']['regret_six_ci'][1]:.3f}] | {x['clip']['regret_in']:.3f} | {100 * x['sizes']['largest_share']:.2f}% |")
    return "\n".join(out)


def t4_tables() -> str:
    d = load("t4/t4_rooms.json")
    out = ["Round 1's rule, unchanged: AMI ratio (cross / mean same-encoder seed AMI) >= 0.70 and normalised excess six-room containment >= 0.75. Controls: B's labels shuffled across rows; B's 15-NN lists shuffled across queries.", "",
           "| K | Mean room size (rows) | AMI cross | AMI same (seed ceiling) Jina / Qwen3 | AMI ratio | Excess containment [CI] | Passes | Control ratio / excess | Control passes | AMI method |",
           "| ---: | ---: | ---: | --- | ---: | --- | :---: | --- | :---: | --- |"]
    for r in d["rooms"]:
        c6 = r["containment_6_B_in_A"]
        out.append(f"| {r['K']:,} | {r['mean_room_size']:.1f} | {r['ami_cross']:.3f} | {r['ami_same_A']:.3f} / {r['ami_same_B']:.3f} | {r['ami_ratio']:.3f} | "
                   f"{c6['excess_contain_6']:.3f} [{c6['excess_contain_6_ci'][0]:.3f}, {c6['excess_contain_6_ci'][1]:.3f}] | `{r['passes_macro_atlas']}` | "
                   f"{r['controls']['ctrl_shuffled_labels_ami_ratio']:.3f} / {r['controls']['ctrl_shuffled_nn_excess_contain_6']:.3f} | `{r['controls']['ctrl_passes_rule']}` | {', '.join(r['ami_emi_methods'])} |")
    dm = d["decision_macro_atlas"]
    out += ["", f"Passing K in this extension: {dm['passing_Ks']}; largest passing K: {dm['K_star']}. Blockwise six-room window check against round 1's dense function at K = 8,192: max abs difference {d['blockwise_containment_check_K8192']['max_abs_diff_vs_round1_function']:.1e}."]
    return "\n".join(out)


# ------------------------------------------------------------------------------------------ T2
def t2_tables(pair: str) -> str:
    d = load(f"t2/{pair}/t2_upgrade.json")
    out = [f"Pair `{d['pair']}`, arm kind `{d['arm_kind']}`, loss `{d['chosen_loss']}`. Map scores in points (query bootstrap CIs); native queries against the target's truth, arriving queries against the arriving encoder's truth.", ""]
    cal = d["calibration"]
    out += ["**Margin calibration (random split, docked-familiar rows):**", "",
            "| Margin | Pass-1 recruited share | Full-recipe share on new centroids |", "| ---: | ---: | ---: |"]
    for m in cal["grid"]:
        fr = cal["full_recipe_new_share"].get(str(m))
        out.append(f"| {m} | {100 * cal['pass1_recruit_share'][str(m)]:.2f}% | {'—' if fr is None else f'{100 * fr:.2f}%'} |")
    out += ["", f"Frozen docked margin: {cal['margin_docked']}.", ""]
    for split in ("random", "topical"):
        s = d[split]
        out += [f"#### {split} split: {s['n_arriving_rows']:,} arriving rows, {s['n_native_rows']:,} native; pre-upgrade map {s['K_fine_pre']:,} fine / {s['K_coarse_pre']:,} coarse centroids; "
                f"{s['n_cross_cohort_queries']} cross-cohort queries; {s['n_queries_in_withheld_rooms']} queries in withheld rooms", "",
                "| Arm | Native q A15 | Native q A100 | Arriving q B15 | Arriving q B100 | Arriving q B400 | Cross-cohort B15 | Withheld-room arriving B15 | Docked on existing centroids | New fine / coarse | Arrivals on new | Familiar probes on new |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | ---: | --- | ---: | ---: |"]
        nm = s["native_map_full"]["native_q_A"]
        out.append(f"| native map (frozen, no arrivals) | {pts(nm['k15'], 1)} | {pts(nm['k100'], 1)} | — | — | — | — | — | — | — | — | — |")
        nr = s["native_rebuild"]
        out.append(f"| native-rebuild (arriving encoder's own map) | — | — | {pts(nr['arriving_q_B']['k15'], 1)} | {pts(nr['arriving_q_B']['k100'], 1)} | {pts(nr['arriving_q_B']['k400'], 1)} | — | "
                   f"{pts(nr['arriving_q_B_withheld']['k15'], 1) if 'arriving_q_B_withheld' in nr else '—'} | — | — | — | — |")
        for an, a in s["arms"].items():
            sc = a["scores"]
            wh = pts(sc["arriving_q_B_withheld"]["k15"], 1) if "arriving_q_B_withheld" in sc else "—"
            out.append(f"| `{an}` | {pts(sc['native_q_A']['k15'], 1)} | {pts(sc['native_q_A']['k100'], 1)} | {pts(sc['arriving_q_B']['k15'], 1)} | {pts(sc['arriving_q_B']['k100'], 1)} | "
                       f"{pts(sc['arriving_q_B']['k400'], 1)} | {pts(sc['cross_q_B']['k15'], 1)} | {wh} | {100 * a['existing_centroid_share']:.2f}% | {a['new_fine']} / {a['new_coarse']} | "
                       f"{100 * a['arrivals_on_new']:.2f}% | {100 * a['familiar_on_new']:.2f}% |")
        out.append("")
    return "\n".join(out)


def t2_summary(pair: str) -> str:
    d = load(f"t2/{pair}/t2_upgrade.json")
    r = d["rules"]
    out = [f"**Decision tests U1, U2 for `{pair}` (generated). Misses first.**", ""]
    lines = []
    for arm, u in r["U1"].items():
        per = u["per_seed"]
        lines.append((u["meets"], f"U1 `{arm}` (random half): arriving/native-map ratio at 15 " + ", ".join(f"{p['ratio15_vs_native_map']:.3f}" for p in per)
                      + "; at 100 " + ", ".join(f"{p['ratio100_vs_native_map']:.3f}" for p in per) + "; native change at 15 "
                      + ", ".join(f"{p['native_change15_pts']:+.2f}" for p in per) + " pts; at 100 " + ", ".join(f"{p['native_change100_pts']:+.2f}" for p in per)
                      + f" pts (per seed); ratio vs native-rebuild at 15 " + ", ".join(f"{p['ratio15_vs_native_rebuild']:.3f}" for p in per)))
    for arm, u in r["U2"].items():
        g = u["gain_withheld_arriving_B15_pts"]
        lines.append((u["meets"], f"U2 `{arm}` (topical): withheld-room arriving B15 vs append {g['diff_mean']:+.2f} pts [{g['ci_low']:+.2f}, {g['ci_high']:+.2f}]; false minting {100 * u['false_minting']:.2f}%; native A15 change {u['native_change_A15_pts']['diff_mean']:+.2f} pts"))
    for ok, l in sorted(lines, key=lambda x: x[0]):
        out.append(f"- **{'MET' if ok else 'MISSED'}** — {l}.")
    out.append(f"- U1 denominator: {r['u1_denominator']}. U2 reading: {r['u2_reading']}. `append` is the U2 baseline (its own row has gain zero by construction, so it cannot pass).")
    return "\n".join(out)


# ------------------------------------------------------------------------------------------ T5
def t5_tables() -> str:
    d = load("t5/t5_captions.json")
    out = ["Ambient cosine space, joint pool of N DINOv2 PCA-768 images + N docked Qwen3 captions (round 1's split and caches). Opposite-modality share = fraction of a query's k nearest of the other modality. Translator rows: seed mean (seed range). Ranks are 0-based medians, seed 42 (single seed for ridge and control).", "",
           "| N | Arm | Opp k15 overall | image q / caption q (k15) | Opp k100 overall | Median rank caption for image q (joint / among captions) | Median rank image for caption q (joint / among images) |",
           "| ---: | --- | --- | --- | --- | --- | --- |"]
    for arm, a in d["arms"].items():
        for n, b in a["by_n"].items():
            ps = list(b["per_seed"].values())
            ov = [p["opp_mod_share_k15"]["overall"]["mean"] for p in ps]
            im = np.mean([p["opp_mod_share_k15"]["image_queries"]["mean"] for p in ps])
            tx = np.mean([p["opp_mod_share_k15"]["text_queries"]["mean"] for p in ps])
            o100 = np.mean([p["opp_mod_share_k100"]["overall"]["mean"] for p in ps])
            p0 = ps[0]
            out.append(f"| {int(n):,} | `{arm}` | {100 * np.mean(ov):.2f} ({100 * min(ov):.2f}–{100 * max(ov):.2f}) | {100 * im:.2f} / {100 * tx:.2f} | {100 * o100:.2f} | "
                       f"{p0['matched_caption_rank_joint']['median']:.1f} / {p0['matched_caption_rank_i2t']['median']:.1f} | "
                       f"{p0['matched_image_rank_joint_for_caption_queries']['median']:.1f} / {p0['matched_image_rank_t2i']['median']:.1f} |")
    g = d["gate"]
    out += ["", f"**Gate (round 1's, unchanged; {g['reading']}):** triggered `{g['triggered']}`; best arm `{g['best_arm']}` at {100 * g['best_value']:.2f}%; shuffled control {100 * g['control_value']:.2f}% (fails: `{g['control_fails']}`); ridge baseline fails: `{g['baseline_ridge_fails']}`."]
    return "\n".join(out)


def resources() -> str:
    used_gpu = C.gpu_used_h()
    cpu = 0.0
    peak = 0.0
    for line in C.R2_LEDGER.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("accounting") == "cpu_unit":
                cpu += float(r.get("cpu_core_h", 0))
            if r.get("accounting") == "lease":
                peak = max(peak, float(r.get("peak_vram_gb", 0)))
    disk = C.dir_size_gib(R2)
    import shutil
    d2 = shutil.disk_usage("/data2").free / 1024 ** 3
    d1 = shutil.disk_usage("/data").free / 1024 ** 3
    wall = (json.loads((R2 / "resources_wall.json").read_text())["wall_h"]) if (R2 / "resources_wall.json").exists() else None
    rows = [("GPU stage-hours (lease wall time)", f"{used_gpu:.3f} h", "6.0 h"), ("CPU core-hours (systemd units, 'Consumed ... CPU time'; interactive helper commands not counted)", f"{cpu:.3f} h", "40 h"),
            ("Peak VRAM, in-process torch (subprocess workers not counted)", f"{peak:.2f} GiB", "26 GiB"),
            ("Round-2 directory", f"{disk:.3f} GiB", "25 GiB"), ("/data2 free", f"{d2:.0f} GiB", ">= 150 GiB"), ("/data free", f"{d1:.0f} GiB", ">= 100 GiB")]
    if wall is not None:
        rows.append(("Wall clock", f"{wall:.2f} h", "8 h"))
    return "\n".join(["| Resource | Used | Limit |", "| --- | ---: | ---: |"] + [f"| {a} | {b} | {c} |" for a, b, c in rows])


def report_decisions() -> str:
    """Cross-step decision table for r2-report.md, misses first."""
    rows = []  # (met: bool|None, rule, outcome, numbers, controls)
    d1 = load("t1/t1_budgets.json")
    for p, r in _t1_rules_rows(d1):
        t = r["T1"]["translator"]
        ctrl = not r["T1"]["ctrl-shuffled-translator"]["meets"] and not r["T1"]["ctrl-random-rot"]["meets"]
        rows.append((t["meets"], f"T1 `{p}`", "MET" if t["meets"] else "MISSED",
                     f"gain A400 {t['gain_A400_pts']['diff_mean']:+.2f} [{t['gain_A400_pts']['ci_low']:+.2f}, {t['gain_A400_pts']['ci_high']:+.2f}], worst seed {min(t['seed_gain_A400_pts']):+.2f}; own-400 {t['change_B400_pts']['diff_mean']:+.2f}",
                     f"`{ctrl}`; baseline (ridge) fails: `{not r['T1']['baseline_ridge_rescaled (translator step 0)']['meets']}`"))
    for p, r in _t1_rules_rows(d1):
        t = r["T2"]["translator"]; g = t["gain_full_vs_100k_A400_pts"]
        rows.append((t["meets"], f"T2 `{p}`", "MET" if t["meets"] else "MISSED",
                     f"full - 100K {g['diff_mean']:+.2f} [{g['ci_low']:+.2f}, {g['ci_high']:+.2f}]; ridge {r['T2']['ridge-rescaled']['gain_full_vs_100k_A400_pts']['diff_mean']:+.2f}",
                     f"`{not r['T2']['ctrl-shuffled-translator']['meets']}`"))
    for pair in ("nomic_to_jina", "clip_to_dino"):
        if not (R2 / "t2" / pair / "t2_upgrade.json").exists():
            rows.append((None, f"U1/U2 `{pair}`", "NOT RUN", "—", "—"))
            continue
        d2 = load(f"t2/{pair}/t2_upgrade.json")
        if not d2.get("complete"):
            rows.append((None, f"U1/U2 `{pair}`", "INCOMPLETE", "—", "—"))
            continue
        u1 = d2["rules"]["U1"].get("append")
        if u1:
            per = u1["per_seed"]
            rows.append((u1["meets"], f"U1 `{pair}` (append, random half)", "MET" if u1["meets"] else "MISSED",
                         "ratio15 " + "/".join(f"{x['ratio15_vs_native_map']:.3f}" for x in per) + "; ratio100 " + "/".join(f"{x['ratio100_vs_native_map']:.3f}" for x in per)
                         + "; native change15 " + "/".join(f"{x['native_change15_pts']:+.2f}" for x in per), "baseline is the rule's own arm"))
        u2 = d2["rules"]["U2"].get("surgery-docked")
        if u2:
            g = u2["gain_withheld_arriving_B15_pts"]
            r4 = d2["rules"]["U2"].get("surgery-r4")
            stalled = [k for k, a in d2["topical"]["arms"].items() if a["arm"] == "surgery-docked" and a["translator_meta"].get("best_step") == 0]
            ext = ""
            if (R2 / "t2" / pair / "t2_seedext.json").exists():
                dx = load(f"t2/{pair}/t2_seedext.json")
                ext = "; addendum seeds: " + ", ".join(f"{k} {v['gain_withheld_arriving_B15_pts']['diff_mean']:+.2f} (meets `{v['meets']}`)" for k, v in dx["U2_by_seed"].items() if k.startswith("surgery-docked"))
            rows.append((u2["meets"], f"U2 `{pair}` (surgery-docked, topical)", "MISSED" if not u2["meets"] else "MET",
                         f"gain {g['diff_mean']:+.2f} [{g['ci_low']:+.2f}, {g['ci_high']:+.2f}]; false minting {100 * u2['false_minting']:.2f}%; native {u2['native_change_A15_pts']['diff_mean']:+.2f}"
                         + ("; first-seed translator never left its ridge start" if stalled else "") + ext,
                         f"surgery-r4 meets: `{r4['meets'] if r4 else None}`; append is the baseline"))
        else:
            rows.append((False, f"U2 `{pair}` (surgery-docked, topical)", "NOT TESTABLE", "no grid margin met the calibration line" , "—"))
    d3 = load("t3/t3_rooms.json")
    for pid, blk in d3["pairs"].items():
        dec = blk["decision_A1"]
        own_any = sorted({K for K, v in dec["per_K"].items() for cn, ok in v["other_candidates_meet"].items() if ok and cn.startswith("own-") and not cn.endswith("-s43")}, key=int)
        rnd = all(not v["other_candidates_meet"].get("ctrl-random-same-sizes", False) for v in dec["per_K"].values())
        rows.append((dec["largest_K"] is not None, f"A1 `{pid}`", f"largest K = {dec['largest_K']}" if dec["largest_K"] is not None else "MISSED (no K)",
                     "passing K: " + ", ".join(K for K, v in dec["per_K"].items() if v["meets"]),
                     f"random fails: `{rnd}`; own-B control fails at every K: `{not own_any}`" + (f" (own rooms meet the lines at K = {', '.join(own_any)})" if own_any else "")))
    if (R2 / "t4" / "t4_rooms.json").exists():
        d4 = load("t4/t4_rooms.json")
        dm = d4["decision_macro_atlas"]
        rows.append((None, "T4 Jina↔Qwen3 extension (measurement)", f"passing K: {dm['passing_Ks']}",
                     "; ".join(f"K={r['K']}: AMI ratio {r['ami_ratio']:.3f}, excess {r['containment_6_B_in_A']['excess_contain_6']:.3f}" for r in d4["rooms"]),
                     f"`{all(not r['controls']['ctrl_passes_rule'] for r in d4['rooms'])}`"))
    if (R2 / "t5" / "t5_captions.json").exists():
        d5 = load("t5/t5_captions.json")
        g = d5["gate"]
        rows.append((g["triggered"], "T5 gate (5% opp-modality at k=15, N=100K)", "TRIGGERED" if g["triggered"] else "NOT triggered (maps skipped)",
                     f"best `{g['best_arm']}` {100 * g['best_value']:.2f}%", f"`{g['control_fails']}`; ridge baseline fails: `{g['baseline_ridge_fails']}`"))
    order = sorted(rows, key=lambda r: (r[0] is not False, r[0] is None))
    out = ["| Rule | Outcome | Key numbers | Controls fail |", "| --- | --- | --- | --- |"]
    out += [f"| {r[1]} | {r[2]} | {r[3]} | {r[4]} |" for r in order]
    return "\n".join(out)


def t2_seedext() -> str:
    out = ["Run after the frozen result, because the text pair's first-seed topical translator stalled at its ridge start. Surgery arms for the other two translator seeds, each against `append` with the same seed (topical split, withheld-room arriving queries, k = 15). The frozen U2 decision remains the first seed's.", "",
           "| Pair | Arm, seed | Translator val gain (pts) | Gain vs append (pts) [CI] | False minting | Native change (pts) | U2 lines met |", "| --- | --- | ---: | --- | ---: | ---: | :---: |"]
    for pair in ("nomic_to_jina", "clip_to_dino"):
        f = R2 / "t2" / pair / "t2_seedext.json"
        if not f.exists():
            out.append(f"| `{pair}` | not run | — | — | — | — | — |")
            continue
        d = load(f"t2/{pair}/t2_seedext.json")
        for k, u in d.get("U2_by_seed", {}).items():
            g = u["gain_withheld_arriving_B15_pts"]
            tm = d["topical"]["arms"][k]["translator_meta"]
            out.append(f"| `{pair}` | `{k}` | {100 * tm.get('val_gain', float('nan')):+.2f} | {g['diff_mean']:+.2f} [{g['ci_low']:+.2f}, {g['ci_high']:+.2f}] | {100 * u['false_minting']:.2f}% | {u['native_change_A15_pts']['diff_mean']:+.2f} | `{u['meets']}` |")
    return "\n".join(out)


def t5_maps() -> str:
    f = R2 / "t5" / "t5_maps.json"
    if not f.exists():
        return "Not run."
    d = load("t5/t5_maps.json")
    out = [f"Arm `{d['arm']}`; {d['pairing']}. 3D Euclidean neighbors in a cuML UMAP of the joint pool (round 1's map settings). Within-image B15 = share of an image's true 15 DINOv2 neighbors among its 15 nearest images in the joint map; retention = that over the image-only DINOv2 map's B15. Seed mean (std).", "",
           "| N | Opp k15 overall | image q / caption q (k15, seed mean) | Opp k100 | Modality separability AUC | Within-image B15 | Image-only B15 | Retention | Median rank caption for image q (joint / among captions) | Ambient opp15, retrained vs T5 run (per seed) |",
           "| ---: | --- | --- | ---: | --- | ---: | ---: | --- | --- | --- |"]
    for n, sc in d["scales"].items():
        m = sc["map_3d"]
        im = np.mean([r["opp_mod_share_k15"]["image_queries"]["mean"] for r in m["per_seed"]])
        tx = np.mean([r["opp_mod_share_k15"]["text_queries"]["mean"] for r in m["per_seed"]])
        ret = m.get("within_image_b15_retention_ratio", {})
        chk = "; ".join(f"s{k}: {100 * v['opp15_retrained']:.2f} vs {100 * v['opp15_t5_run']:.2f}" for k, v in sc["ambient_consistency"].items())
        out.append(f"| {int(n):,} | {100 * m['opp_mod_share_k15_overall']['mean']:.2f} ({100 * m['opp_mod_share_k15_overall']['std']:.2f}) | {100 * im:.2f} / {100 * tx:.2f} | "
                   f"{100 * m['opp_mod_share_k100_overall']['mean']:.2f} | {m['modality_linear_sep_auc']['mean']:.3f} ({m['modality_linear_sep_auc']['std']:.3f}) | "
                   f"{100 * m['within_image_b15']['mean']:.2f} | {100 * sc['dino_only_3d_baseline']['mean_b15']:.2f} | {ret.get('mean', float('nan')):.3f} | "
                   f"{m['median_matched_caption_rank_joint']['mean']:.1f} / {m['median_matched_caption_rank_i2t']['mean']:.1f} | {chk} |")
    return "\n".join(out)


SECTIONS = {"T1_LOSS": t1_loss, "T1_RULES": t1_rules, "T1_STAGE1": t1_stage1, "T1_TRAIN": t1_train, "T1_MAP": t1_map, "T1_SUMMARY": t1_summary,
            "T3_TABLES": t3_tables, "T3_SUMMARY": t3_summary, "T3_CONFIRM": t3_confirm, "T4_TABLES": t4_tables,
            "T2_TABLES_nomic_to_jina": lambda: t2_tables("nomic_to_jina"), "T2_SUMMARY_nomic_to_jina": lambda: t2_summary("nomic_to_jina"),
            "T2_TABLES_clip_to_dino": lambda: t2_tables("clip_to_dino"), "T2_SUMMARY_clip_to_dino": lambda: t2_summary("clip_to_dino"), "T5_TABLES": t5_tables, "RESOURCES": resources, "REPORT_DECISIONS": report_decisions, "T2_SEEDEXT": t2_seedext, "T5_MAPS": t5_maps}


def inject(page: Path) -> None:
    text = page.read_text()
    for name in re.findall(r"<!-- BEGIN R2_TABLES (\w+) -->", text):
        body = SECTIONS[name]()
        text = re.sub(rf"(<!-- BEGIN R2_TABLES {name} -->\n).*?(<!-- END R2_TABLES {name} -->)",
                      lambda m: m.group(1) + body + "\n" + m.group(2), text, flags=re.S)
    page.write_text(text)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pages", nargs="*")
    ap.add_argument("--print", dest="pr")
    a = ap.parse_args()
    if a.pr:
        print(SECTIONS[a.pr]())
    for p in a.pages:
        inject(Path(p))
        print(f"updated {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
