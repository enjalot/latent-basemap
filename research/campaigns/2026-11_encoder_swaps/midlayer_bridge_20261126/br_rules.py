"""Decision rules B1, B2, B3a, B3b (plan body + amendments A2, A3), as pure functions of per-query
score arrays. Used unchanged by the scoring scripts, by br_tables.py and by the unit tests
(controls must fail each rule; the baseline must be able to fail it).

Units: inputs are per-query fractions in [0, 1]; thresholds are in points (x100) as in the plan.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from experiments.midlayer_bridge_20261126.br_core import boot_ci, boot_diff


def _pts(x: float) -> float:
    return 100.0 * float(x)


# ------------------------------------------------------------------ B1
def b1_layer_clauses(cand: dict[str, Any], final: dict[str, Any], baselines: list[np.ndarray], th: dict[str, Any],
                     n_boot: int, seed: int) -> dict[str, Any]:
    """One pair, one internal layer variant, one split seed.
    cand / final: {"dirs": {dir: {"A400": per-query, "A400_r256": per-query}}, "guard_ratio": {model: ratio}}
    baselines: per-query A400 arrays of every final-pooled baseline direction on the same test rows."""
    best_base = max(baselines, key=lambda a: float(np.mean(a)))
    c1_final, c1_base, c2 = {}, {}, {}
    for d, v in cand["dirs"].items():
        df = boot_diff(v["A400"], final["dirs"][d]["A400"], n_boot, seed)
        db = boot_diff(v["A400"], best_base, n_boot, seed + 1)
        c1_final[d] = {"gain_pts": _pts(df["mean"]), "lo_pts": _pts(df["lo"]), "hi_pts": _pts(df["hi"]),
                       "ok": bool(_pts(df["mean"]) >= th["min_gain_vs_final_pts"] and df["lo"] > 0)}
        c1_base[d] = {"gain_pts": _pts(db["mean"]), "lo_pts": _pts(db["lo"]), "hi_pts": _pts(db["hi"]),
                      "best_baseline_A400_pts": _pts(np.mean(best_base)), "ok": bool(db["mean"] > 0 and db["lo"] > 0)}
        loss = _pts(np.mean(v["A400_r256"]) - np.mean(v["A400"]))
        c2[d] = {"delta_pts": loss, "ok": bool(loss >= -th["max_rank256_loss_pts"])}
    guard = {m: {"ratio": float(r), "ok": bool(r >= th["guard_ratio_min"])} for m, r in cand["guard_ratio"].items()}
    out = {
        "alignment": {"vs_final": c1_final, "vs_baseline": c1_base,
                      "ok": all(x["ok"] for x in c1_final.values()) and all(x["ok"] for x in c1_base.values())},
        "rank256": {"dirs": c2, "ok": all(x["ok"] for x in c2.values())},
        "guard": {"models": guard, "ok": all(x["ok"] for x in guard.values())},
    }
    out["ok"] = bool(out["alignment"]["ok"] and out["rank256"]["ok"] and out["guard"]["ok"])
    return out


def b1_pair(per_variant_seed: dict[str, dict[str, dict[str, Any]]]) -> dict[str, Any]:
    """per_variant_seed[variant][seed] = output of b1_layer_clauses. A variant passes if every seed
    passes (worst seed decides); the pair passes if any variant passes. Clause-level outcomes are
    kept per variant: a clause holds for a variant only if it holds on every seed."""
    var = {}
    for v, by_seed in per_variant_seed.items():
        var[v] = {c: all(by_seed[s][c]["ok"] for s in by_seed) for c in ("alignment", "rank256", "guard")}
        var[v]["ok"] = all(var[v].values())
    passing = [v for v, r in var.items() if r["ok"]]
    return {"variants": var, "passing_variants": passing, "ok": bool(passing),
            "any_alignment": any(r["alignment"] for r in var.values()),
            "any_rank256": any(r["rank256"] for r in var.values()),
            "any_guard": any(r["guard"] for r in var.values())}


def b1_rule(pairs: dict[str, dict[str, Any]], min_pairs: int) -> dict[str, Any]:
    n = sum(1 for p in pairs.values() if p["ok"])
    return {"pairs_passing": n, "min_pairs": min_pairs, "met": bool(n >= min_pairs)}


# ------------------------------------------------------------------ B2
def b2_seed(sel: dict[str, Any], final: dict[str, Any], guards: dict[str, tuple[float, float]], th: dict[str, Any],
            n_boot: int, seed: int) -> dict[str, Any]:
    """sel / final: {"dirs": {dir: {"A400": per-query}}}; guards: name -> (selected value, final value)."""
    dirs = {}
    for d, v in sel["dirs"].items():
        df = boot_diff(v["A400"], final["dirs"][d]["A400"], n_boot, seed)
        dirs[d] = {"gain_pts": _pts(df["mean"]), "lo_pts": _pts(df["lo"]), "hi_pts": _pts(df["hi"]),
                   "ok": bool(_pts(df["mean"]) >= th["min_gain_pts"] and df["lo"] > 0)}
    g = {}
    for name, (sv, fv) in guards.items():
        ratio = float(sv / fv) if fv > 0 else float("nan")
        g[name] = {"selected": float(sv), "final": float(fv), "ratio": ratio, "ok": bool(fv > 0 and ratio >= th["guard_ratio_min"])}
    out = {"alignment": {"dirs": dirs, "ok": all(x["ok"] for x in dirs.values())},
           "guard": {"refs": g, "ok": all(x["ok"] for x in g.values())}}
    out["ok"] = bool(out["alignment"]["ok"] and out["guard"]["ok"])
    return out


def b2_rule(per_pair_seed: dict[str, dict[str, dict[str, Any]]]) -> dict[str, Any]:
    pairs = {p: {"ok": all(r["ok"] for r in by.values()), "alignment": all(r["alignment"]["ok"] for r in by.values()),
                 "guard": all(r["guard"]["ok"] for r in by.values())} for p, by in per_pair_seed.items()}
    return {"pairs": pairs, "met": any(v["ok"] for v in pairs.values())}


# ------------------------------------------------------------------ B3
def b3_seed(arm: dict[str, np.ndarray], base: dict[str, np.ndarray], min_opp_gain_pts: float, min_r10_ratio: float,
            n_boot: int, seed: int) -> dict[str, Any]:
    """arm / base: {"opp": per-query opposite-modality share@15 (2n queries, same order),
    "r10": per-pair symmetric recall@10}. Same pool and split for both."""
    d = boot_diff(arm["opp"], base["opp"], n_boot, seed)
    r_arm, r_base = float(np.mean(arm["r10"])), float(np.mean(base["r10"]))
    c1 = {"gain_pts": _pts(d["mean"]), "lo_pts": _pts(d["lo"]), "hi_pts": _pts(d["hi"]),
          "ok": bool(_pts(d["mean"]) >= min_opp_gain_pts and d["lo"] > 0)}
    c2 = {"arm_r10_pts": _pts(r_arm), "base_r10_pts": _pts(r_base), "ratio": (r_arm / r_base) if r_base > 0 else float("inf"),
          "ok": bool(r_arm >= min_r10_ratio * r_base)}
    return {"opp": c1, "recall": c2, "ok": bool(c1["ok"] and c2["ok"])}


def b3_rule(per_seed: dict[str, dict[str, Any]]) -> dict[str, Any]:
    return {"met": all(r["ok"] for r in per_seed.values()), "opp_all_seeds": all(r["opp"]["ok"] for r in per_seed.values()),
            "recall_all_seeds": all(r["recall"]["ok"] for r in per_seed.values())}


def b3_selection_score(opp: float, r10: float, base_opp: float, base_r10: float, min_opp_gain_pts: float, r10_ratio: float) -> float:
    """Validation selection: how well an arm meets both clauses at once (>= 1 means both met)."""
    a = (_pts(opp - base_opp)) / min_opp_gain_pts
    b = r10 / (r10_ratio * base_r10) if base_r10 > 0 else float("inf")
    return float(min(a, b))
