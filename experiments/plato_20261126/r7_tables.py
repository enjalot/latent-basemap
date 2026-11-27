"""Generate every table and every number on the round-7 pages from result JSON files.

  python r7_tables.py --page PATH --section NAME [--section NAME ...]
replaces the block between <!-- BEGIN R7_TABLES NAME --> and <!-- END R7_TABLES NAME -->.
Round-7 result files are verified against the round-7 freeze they ran under (hash + settings_used);
round-5 files against round 5's; the cross-round table calls rounds 1-6's own generators, which read
(and, for rounds 1-5, verify) their result files; round 6's file is verified here.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.plato_20261126 import r7_common as R  # noqa: E402
from experiments.plato_20261126.plato_settings import verify_result_settings  # noqa: E402

R7 = R.R7_ROOT
R5 = R.R5_ROOT
R6 = Path("/data2/latent-basemap-research/plato-20261126-r6")
SEEDS = ["42", "43", "44"]
CHUNK = {"fw1m": 500, "fwall": 500, "fw120": 120, "fw120_1m": 120, "m2": None}
R5_ORDER = ["jina_onto_qwen3", "jina_onto_nomic", "qwen3_onto_jina", "nomic_onto_jina", "qwen3_onto_jina_all",
            "bge_onto_minilm", "minilm_onto_bge", "nomic_onto_minilm", "jina_onto_minilm", "minilm_onto_nomic", "minilm_onto_jina"]
R5_DATA = {"jina_onto_qwen3": "fw1m", "jina_onto_nomic": "fw1m", "qwen3_onto_jina": "fw1m", "nomic_onto_jina": "fw1m", "qwen3_onto_jina_all": "fwall",
           "bge_onto_minilm": "fw120", "minilm_onto_bge": "fw120", "nomic_onto_minilm": "fw120", "jina_onto_minilm": "fw120",
           "minilm_onto_nomic": "fw120", "minilm_onto_jina": "fw120"}
CLAUSE = {"ratio15": "quality at 15", "ratio100": "quality at 100", "room_kept": "rows kept in their 150-room room", "move": "median move"}
FLAG_NAME = {"small_centroid": "small old centroid", "near_border": "near a room border", "nn_changed": "nearest new centroid not the old one", "top_rooms": "in the 10% worst rooms"}


def load7(rel: str) -> dict[str, Any]:
    d = json.loads((R7 / rel).read_text())
    sha = d["settings_sha256"]
    verify_result_settings(d, R.load_settings_by_sha(sha), sha, context=rel)
    return d


def load5(rel: str) -> dict[str, Any]:
    from experiments.plato_20261126 import r5_tables as T5
    return T5.load(rel)


def tf(b) -> str:
    return f"`{bool(b)}`"


def ok(b) -> str:
    return "pass" if b else "MISS"


def settings7() -> dict:
    return R.load_r7_settings(log_it=False)[0]


def lines() -> dict:
    s = settings7()["r7"]
    return {"ratio": s["rule_min_ratio"], "kept": s["rule_min_room_kept_150"], "move": s["rule_max_median_move_radii"]}


def nat_den(res: dict) -> dict:
    return {k: max(res["arms"][f"native-s{s}"]["B_truth"][k]["mean"] for s in SEEDS) for k in ("k15", "k100", "k400")}


def line_of(arm: dict, nat: dict) -> dict:
    L = lines()
    r = {k: arm["B_truth"][k]["mean"] / nat[k] for k in ("k15", "k100", "k400")}
    st, st2 = arm["stability"]["150"], arm["stability"]["2000"]
    q = r["k15"] >= L["ratio"] and r["k100"] >= L["ratio"]
    s = st["room_kept"] >= L["kept"] and st["move_median_radii"] < L["move"]
    return {"r15": r["k15"], "r100": r["k100"], "r400": r["k400"], "kept150": st["room_kept"], "kept2000": st2["room_kept"],
            "med150": st["move_median_radii"], "med2000": st2["move_median_radii"], "p90": st["move_p90_radii"],
            "nn5_150": st["nn5_rooms_kept"], "nn5_2000": st2["nn5_rooms_kept"], "meets": bool(q and s), "quality": bool(q)}


# ------------------------------------------------------------------------------------------ M1
def _m1_rows() -> list[dict]:
    """One row per configuration (round 5's and round 7's), worst over the three A seeds."""
    rows = []
    r5 = load5("r1/r1_results.json")
    for n in R5_ORDER:
        res = r5[n]; nat = nat_den(res)
        per = {s: line_of(res["arms"][f"keep-fine@A{s}"], nat) for s in SEEDS}
        kept = [res["per_seed"][s]["keep_fine_info"]["centroids_kept"] for s in SEEDS]
        rows.append({"pair": n, "A": res["A"], "B": res["B"], "data": R5_DATA[n], "n_ref": res["n_ref"], "rpc": res["n_ref"] / min(kept), "per": per, "src": "round 5"})
    m1 = load7("m1/m1_results.json")
    for name, A, B, kind in settings7()["r7"]["m1"]["configs"]:
        res = m1[f"{name}@{kind}"]; nat = nat_den(res)
        per = {s: line_of(res["arms"][f"keep-fine@A{s}"], nat) for s in SEEDS}
        kept = [res["per_seed"][s]["centroids_kept"] for s in SEEDS]
        rows.append({"pair": name, "A": A, "B": B, "data": kind, "n_ref": res["n_ref"], "rpc": res["n_ref"] / min(kept), "per": per, "src": "round 7 M1"})
    for r in rows:
        p = r["per"]
        r["w"] = {"r15": min(v["r15"] for v in p.values()), "r100": min(v["r100"] for v in p.values()), "kept150": min(v["kept150"] for v in p.values()),
                  "kept_spread": max(v["kept150"] for v in p.values()) - min(v["kept150"] for v in p.values()),
                  "kept2000": min(v["kept2000"] for v in p.values()), "med": max(v["med150"] for v in p.values()), "p90": max(v["p90"] for v in p.values()),
                  "meets": all(v["meets"] for v in p.values())}
    return rows


def m1_compare() -> str:
    L = lines()
    out = [f"`keep-fine`, worst of three frozen-map seeds (A = map encoder, B = arriving encoder). Lines (round 3's rule, for reference only; M1 has no rule): ratio ≥ {L['ratio']:.2f}, rows kept ≥ {L['kept']:.2f}, median move < {L['move']:.0f} radius. "
           "Rows per centroid = reference rows over the fewest kept fine centroids of the three seeds. Seed spread = max − min of rows kept over the three seeds.", "",
           "| Pair (A ← B) | Chunk tokens | Reference rows | Rows per centroid | ratio 15 / 100 | Rows kept (150) | seed spread | Rows kept (2,000) | Median move | p90 move (150) | Round 3 lines | Source |",
           "| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | :---: | --- |"]
    for r in _m1_rows():
        w = r["w"]
        out.append(f"| `{r['pair']}` ({r['A']} ← {r['B']}) | {CHUNK[r['data']]} | {r['n_ref']:,} | {r['rpc']:.1f} | {w['r15']:.3f} / {w['r100']:.3f} | {w['kept150']:.3f} | {w['kept_spread']:.3f} | {w['kept2000']:.3f} | {w['med']:.2f} | {w['p90']:.2f} | {ok(w['meets'])} | {r['src']} |")
    return "\n".join(out)


def _row(rows, pair, data):
    return next(r for r in rows if r["pair"] == pair and r["data"] == data)


def m1_contrasts() -> str:
    rows = _m1_rows()
    C = []
    for p in ("jina_onto_nomic", "nomic_onto_jina"):
        C.append(("chunk length (500 → 120 tokens)", "encoders (Jina, Nomic), 1M rows, same centroid count", p, _row(rows, p, "fw1m"), _row(rows, p, "fw120_1m")))
    for p in ("jina_onto_nomic", "nomic_onto_jina", "minilm_onto_bge", "bge_onto_minilm"):
        C.append(("rows (1M → 2M, same centroid count)", "120-token chunks, encoders", p, _row(rows, p, "fw120_1m"), _row(rows, p, "fw120")))
    for a, b in (("jina_onto_nomic", "minilm_onto_bge"), ("nomic_onto_jina", "bge_onto_minilm")):
        C.append(("encoders (Jina/Nomic → MiniLM/bge-small)", "120-token chunks, 1M rows", f"{a} vs {b}", _row(rows, a, "fw120_1m"), _row(rows, b, "fw120_1m")))
    out = ["Each line changes one factor and holds the other two; worst-seed rows kept in the 150-room room before → after, the change, and the larger of the two seed spreads.", "",
           "| Factor changed | Held fixed | Pair | Rows kept before | Rows kept after | Change | Largest seed spread | p90 move before → after |", "| --- | --- | --- | ---: | ---: | ---: | ---: | --- |"]
    for f, h, p, x, y in C:
        out.append(f"| {f} | {h} | `{p}` | {x['w']['kept150']:.3f} | {y['w']['kept150']:.3f} | {y['w']['kept150'] - x['w']['kept150']:+.3f} | {max(x['w']['kept_spread'], y['w']['kept_spread']):.3f} | {x['w']['p90']:.2f} → {y['w']['p90']:.2f} |")
    return "\n".join(out)


def m1_summary() -> str:
    rows = _m1_rows()
    ch = [y["w"]["kept150"] - x["w"]["kept150"] for p in ("jina_onto_nomic", "nomic_onto_jina") for x, y in [(_row(rows, p, "fw1m"), _row(rows, p, "fw120_1m"))]]
    rw = [y["w"]["kept150"] - x["w"]["kept150"] for p in ("jina_onto_nomic", "nomic_onto_jina", "minilm_onto_bge", "bge_onto_minilm") for x, y in [(_row(rows, p, "fw120_1m"), _row(rows, p, "fw120"))]]
    en = [y["w"]["kept150"] - x["w"]["kept150"] for a, b in (("jina_onto_nomic", "minilm_onto_bge"), ("nomic_onto_jina", "bge_onto_minilm")) for x, y in [(_row(rows, a, "fw120_1m"), _row(rows, b, "fw120_1m"))]]
    spread = max(r["w"]["kept_spread"] for r in rows)
    m7 = [r for r in rows if r["src"] == "round 7 M1"]
    out = ["**Measurement M1 (generated; no rule).** Change in worst-seed rows kept (150 rooms) when one factor changes and the other two are held:",
           f"- chunk length 500 → 120 tokens (Jina and Nomic, 1M rows): {', '.join(f'{v:+.3f}' for v in ch)};",
           f"- rows 1M → 2M at the same centroid count (120-token chunks): {', '.join(f'{v:+.3f}' for v in rw)};",
           f"- encoders Jina/Nomic → MiniLM/bge-small (120-token chunks, 1M rows): {', '.join(f'{v:+.3f}' for v in en)};",
           f"- largest seed spread of rows kept over every configuration: {spread:.3f}.",
           "- Round 3's lines on M1's configurations (worst seed; for reference, M1 has no rule): " + "; ".join(f"`{r['pair']}`@{r['data']} {ok(r['w']['meets'])}" for r in m7) + "."]
    return "\n".join(out)


def m1_tables() -> str:
    m1 = load7("m1/m1_results.json")
    out = [f"Settings hash `{m1['settings_sha256'][:12]}…`. Map score = share of the true k nearest among the k nearest in 3D over the 4,096 query rows (B = arriving encoder's truth, A = map encoder's truth); ratio = B score over the best of three native-B maps. "
           "Stability against map A at that seed (rooms: mass-weighted 3D k-means of A's fine-centroid positions): room kept, median and p90 move in room radii, share of each room's five nearest rooms kept."]
    for name, A, B, kind in settings7()["r7"]["m1"]["configs"]:
        res = m1[f"{name}@{kind}"]; nat = nat_den(res)
        info = "; ".join(f"A{s}: {res['per_seed'][s]['centroids_kept']:,} of {res['per_seed'][s]['k_fine']:,} centroids with members, median members {res['per_seed'][s]['members_median']:.0f}" for s in SEEDS)
        out += ["", f"#### `{name}` on {kind} (A = `{A}`, B = `{B}`; {res['n_ref']:,} reference rows, {CHUNK[kind]}-token chunks; {info})", "",
                "| Arm | B15 | B100 | B400 | ratio 15 / 100 / 400 | A15 | A100 | Room kept (150 / 2,000) | Median move, radii (150 / 2,000) | p90 move (150) | 5-NN rooms kept (150 / 2,000) |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for arm, a in res["arms"].items():
            b, aa = a["B_truth"], a["A_truth"]
            cells = f"| `{arm}` | {b['k15']['mean']:.2f} | {b['k100']['mean']:.2f} | {b['k400']['mean']:.2f} | {b['k15']['mean'] / nat['k15']:.3f} / {b['k100']['mean'] / nat['k100']:.3f} / {b['k400']['mean'] / nat['k400']:.3f} | {aa['k15']['mean']:.2f} | {aa['k100']['mean']:.2f} |"
            if "stability" in a:
                s1, s2 = a["stability"]["150"], a["stability"]["2000"]
                cells += f" {s1['room_kept']:.3f} / {s2['room_kept']:.3f} | {s1['move_median_radii']:.2f} / {s2['move_median_radii']:.2f} | {s1['move_p90_radii']:.2f} | {s1['nn5_rooms_kept']:.3f} / {s2['nn5_rooms_kept']:.3f} |"
            else:
                cells += " — (own frame) | — | — | — |"
            out.append(cells)
    return "\n".join(out)


def _desc_rows():
    m1 = load7("m1/m1_results.json")
    c = settings7()["r7"]["m1"]
    rows = []
    for n in list(c["describe_pairs"]) + list(c["describe_reference_pairs"]):
        d = m1["describe_r5"][n]
        tag = "round 5, missed" if n in c["describe_pairs"] else "round 5, reference (passed)"
        rows.append((n, R5_DATA.get(n, d["data"]), tag, d["per_seed"]))
    for name, A, B, kind in c["configs"]:
        rows.append((name, kind, "round 7 M1", m1[f"{name}@{kind}"]["describe"]))
    return rows


def _mean(per, f):
    v = [f(p) for p in per.values()]
    return float(np.mean(v)), float(max(v) - min(v))


def m1_describe() -> str:
    c = settings7()["r7"]["m1"]
    out = [f"Rows that change room at 150 rooms under `keep-fine`, mean over the three map seeds (± = max − min over seeds). Flags fixed in the freeze before the run: "
           f"small old centroid = member count at or below the row-weighted {c['flag_quantile']:.2f} quantile; near a border = distance to the room's edge, in room radii, at or below its {c['flag_quantile']:.2f} quantile; "
           f"nearest new centroid not the old one = the row's top-1 transferred centroid in the new encoder differs from its old fine centroid; worst rooms = the {c['top_room_frac']:.0%} of rooms with the highest share of rows leaving. "
           "Each flag cell: share of the rows that change room carrying the flag / share of all rows carrying it (a flag explains room changes only if the first is well above the second).", "",
           f"| Pair | Rows | Set | Rows changing room | Far (> 1 radius) among changers | small old centroid | near a border | nearest new centroid not the old one | in the {c['top_room_frac']:.0%} worst rooms | any of the first three | none of the four |",
           "| --- | --- | --- | ---: | ---: | --- | --- | --- | --- | ---: | ---: |"]
    for n, data, tag, per in _desc_rows():
        chg, chs = _mean(per, lambda p: p["changed_share"])
        far, _ = _mean(per, lambda p: p["far_among_changed"])
        cells = []
        for f in ("small_centroid", "near_border", "nn_changed", "top_rooms"):
            a, sa = _mean(per, lambda p: p["flags"][f]["share_of_changed"])
            b, _ = _mean(per, lambda p: p["flags"][f]["share_all"])
            cells.append(f"{a:.3f} ± {sa:.3f} / {b:.3f}")
        any3, _ = _mean(per, lambda p: p["any_of_first_three_share_of_changed"])
        none4, _ = _mean(per, lambda p: p["none_of_four_share_of_changed"])
        out.append(f"| `{n}` | {data} | {tag} | {chg:.3f} ± {chs:.3f} | {far:.3f} | " + " | ".join(cells) + f" | {any3:.3f} | {none4:.3f} |")
    out += ["", "Change rate among flagged vs unflagged rows (mean over seeds), and the overlap of the two strongest flags among rows changing room:", "",
            "| Pair | Rows | small: flagged / unflagged | border: flagged / unflagged | nearest-changed: flagged / unflagged | worst rooms: flagged / unflagged | nearest-changed and border | nearest-changed only | border only |",
            "| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: |"]
    for n, data, tag, per in _desc_rows():
        cells = []
        for f in ("small_centroid", "near_border", "nn_changed", "top_rooms"):
            a, _ = _mean(per, lambda p: p["flags"][f]["change_rate_flagged"])
            b, _ = _mean(per, lambda p: p["flags"][f]["change_rate_unflagged"])
            cells.append(f"{a:.3f} / {b:.3f}")
        both, _ = _mean(per, lambda p: p["nn_changed_and_border_share_of_changed"])
        nno, _ = _mean(per, lambda p: p["nn_changed_not_border_share_of_changed"])
        bo, _ = _mean(per, lambda p: p["border_not_nn_changed_share_of_changed"])
        out.append(f"| `{n}` | {data} | " + " | ".join(cells) + f" | {both:.3f} | {nno:.3f} | {bo:.3f} |")
    return "\n".join(out)


# ------------------------------------------------------------------------------------------ M2
def m2_select() -> str:
    d = load7("m2/select_results.json"); s = d["select"]; c = d["settings_used"]["r7"]["m2"]
    res = d["qwen3_onto_jina"]
    out = [f"Settings hash `{d['settings_sha256'][:12]}…`. Qwen3 onto the Jina 500-token map (1M rows), the only configuration looked at before freezing m. "
           f"Criterion: smallest m with |ratio(local) − ratio(keep-fine)| ≤ {c['select_tol']:.2f} at 15 and at 100 on every map seed. "
           f"**Chosen m = {s['m_chosen']}** (criterion met: {tf(s['criterion_met'])}; smallest qualifying m, absolute reading: {s['m_abs_reading'] if s['m_abs_reading'] is not None else 'none in the grid'}; one-sided reading: {s['m_one_sided_reading'] if s['m_one_sided_reading'] is not None else 'none in the grid'}; with none qualifying, the pre-registered fallback is the largest m of the grid).", "",
           "| m | A seed | ratio 15 / 100 / 400 (local) | ratio 15 / 100 (keep-fine) | Δ15 / Δ100 | Rows kept 150 / 2,000 (local) | Rows kept 150 (keep-fine) | Median / p90 move (local) | Rows confined | Within 0.01 |",
           "| ---: | --- | --- | --- | --- | --- | ---: | --- | ---: | :---: |"]
    for m in c["m_grid"]:
        for sd in SEEDS:
            p = s["curve"][str(m)]["per_seed"][sd]; lo, kf = p["local"], p["keep_fine"]
            conf = res["arms"][f"local-m{m}@A{sd}"]["confine"]["confined_share"]
            out.append(f"| {m} | {sd} | {lo['ratio15']:.3f} / {lo['ratio100']:.3f} / {lo['ratio400']:.3f} | {kf['ratio15']:.3f} / {kf['ratio100']:.3f} | {p['d15']:+.3f} / {p['d100']:+.3f} | {lo['room_kept150']:.3f} / {lo['room_kept2000']:.3f} | {kf['room_kept150']:.3f} | {lo['move_median']:.2f} / {lo['move_p90']:.2f} | {conf:.3f} | {ok(p['abs_ok'])} |")
    sc = res.get("selfcheck")
    if sc:
        out += ["", f"Self-check of the confined search: with m = every centroid it returns the unconfined lists for {sc['identical_lists_share']:.3f} of {sc['rows']} rows (max cosine difference {sc['max_abs_sim_diff']:.1e})."]
    return "\n".join(out)


TEXT_ORDER = ["jina_onto_qwen3", "jina_onto_nomic", "qwen3_onto_jina", "nomic_onto_jina", "qwen3_onto_jina_all", "qwen3_onto_jina_then_nomic",
              "bge_onto_minilm", "minilm_onto_bge", "nomic_onto_minilm", "jina_onto_minilm", "minilm_onto_nomic", "minilm_onto_jina",
              "m1:jina_onto_nomic@fw120", "m1:nomic_onto_jina@fw120", "m1:jina_onto_nomic@fw120_1m", "m1:nomic_onto_jina@fw120_1m",
              "m1:minilm_onto_bge@fw120_1m", "m1:bge_onto_minilm@fw120_1m"]
VIS_ORDER = ["clip_onto_siglip2", "siglip2_onto_dino", "clip_onto_dino"]


def _group(k):
    c = settings7()["r7"]["m2"]
    if k in c["rule_500_configs"]:
        return "500-token (rule)"
    if k in c["rule_120_pairs"]:
        return "120-token, round 5 (rule)"
    if k.startswith("m1:"):
        return "M1 (quality-drop clause only)"
    return "vision (measurement)"


def m2_summary() -> str:
    d = load7("m2/m2_results.json"); rr = d["rules"]["per_config"]; sm = d["rules"]["summary"]; c = d["settings_used"]["r7"]["m2"]
    out = [f"**Decision test M2 (generated): {'MET' if sm['met'] else 'MISSED'}** with m = {sm['m']}. Rule: `keep-fine-local` meets round 3's rule on every map seed of every 500-token configuration "
           f"({'all meet' if sm['all_500_meet'] else 'missed: ' + ', '.join(f'`{k}`' for k in sm['missed_500'])}) and of at least {c['rule_120_min_pairs']} of round 5's six 120-token pairs "
           f"({sm['n120_meet']} of {sm['n120_tested']} meet{'; missed: ' + ', '.join(f'`{k}`' for k in sm['missed_120']) if sm['missed_120'] else ''}), "
           f"and its quality is no more than {c['rule_max_quality_drop']:.2f} below `keep-fine`'s at 15 and 100 on any text configuration and seed "
           f"({'holds everywhere' if sm['quality_drop_ok_all_text'] else 'fails on ' + ', '.join(f'`{k}`' for k in sm['quality_drop_failed'])}).",
           f"Without the two-swap chain (included conservatively): {'MET' if sm['met_without_chain'] else 'MISSED'}.",
           f"Controls: the shuffled-assignment control fails quality on every configuration: {tf(sm['controls_fail_quality_all'])}. Baseline: `keep-fine` itself meets the 120-token clause on {sm['baseline_keep_fine_120_meet']} of {sm['n120_tested']} pairs and every 500-token configuration: {tf(sm['baseline_keep_fine_500_all_meet'])}; the rule can fail on the baseline: {tf(not sm['baseline_meets_rule'])}.", ""]
    keys = [k for k in TEXT_ORDER + VIS_ORDER if k in rr]
    full = lambda k: rr[k]["meets"] and rr[k]["quality_drop_ok"]
    keys.sort(key=lambda k: (full(k), rr[k]["meets"], TEXT_ORDER.index(k) if k in TEXT_ORDER else 99))
    out.append("Per configuration: **MET** only if round 3's lines are met on every map seed and the quality-drop clause holds; the lines alone are printed as 'lines'.")
    for k in keys:
        r = rr[k]; w = r["worst"]
        out.append(f"- **{'MET' if full(k) else 'MISSED'}** (lines {ok(r['meets'])}, drop clause {ok(r['quality_drop_ok'])}) `{k}` [{_group(k)}] worst seed: quality ratio15 {w['ratio15']:.3f}, ratio100 {w['ratio100']:.3f} (vs keep-fine {w['d15']:+.3f} / {w['d100']:+.3f}; drop clause {ok(r['quality_drop_ok'])}); rows kept {w['room_kept150']:.3f} (keep-fine {r['keep_fine_worst']['room_kept150']:.3f}); median move {w['move_median']:.2f}"
                   + (f"; failed: {', '.join(CLAUSE[x] for x in r['missed_clauses'])}" if r["missed_clauses"] else "") + f". Control fails quality {tf(r['control_fails_quality'])}.")
    return "\n".join(out)


def m2_quality() -> str:
    d = load7("m2/m2_results.json"); rr = d["rules"]["per_config"]
    out = ["Quality first: worst over map seeds of the arriving encoder's ratio to its best native map, for `keep-fine-local` (frozen m) and `keep-fine`; Δ = local − keep-fine, worst seed. "
           "Arrivals check: queries scored only against the existing rows whose placement lists confinement changed (exact truth among those rows vs 3D neighbours among them), as a ratio to the best native map on the same rows; worst seed.", "",
           "| Configuration | Group | ratio 15 local / keep-fine | ratio 100 local / keep-fine | ratio 400 local | Δ15 / Δ100 | Drop clause | Rows confined (max over seeds) | Arrivals vs confined rows, ratio 15 / 100: local | keep-fine |",
           "| --- | --- | --- | --- | ---: | --- | :---: | ---: | --- | --- |"]
    for k in [k for k in TEXT_ORDER + VIS_ORDER if k in rr]:
        r = rr[k]; w = r["worst"]; kw = r["keep_fine_worst"]
        cl, ck = r["confined_ratio_local_min"], r["confined_ratio_kf_min"]
        out.append(f"| `{k}` | {_group(k)} | {w['ratio15']:.3f} / {kw['ratio15']:.3f} | {w['ratio100']:.3f} / {kw['ratio100']:.3f} | {w['ratio400']:.3f} | {w['d15']:+.3f} / {w['d100']:+.3f} | {ok(r['quality_drop_ok'])} | {r['confined_share_max']:.3f} | "
                   + (f"{cl['k15']:.3f} / {cl['k100']:.3f} | {ck['k15']:.3f} / {ck['k100']:.3f} |" if cl else "— | — |"))
    return "\n".join(out)


def m2_stability() -> str:
    d = load7("m2/m2_results.json"); rr = d["rules"]["per_config"]
    out = ["Stability against map A, worst seed (lowest rows kept, largest moves): `keep-fine-local` beside `keep-fine`. Rows kept rises partly by construction (rows may only move among nearby centroids).", "",
           "| Configuration | Rows kept 150 local / keep-fine | Rows kept 2,000 local | Median move local / keep-fine | p90 move local / keep-fine | 5-NN rooms kept 150 / 2,000 local | Round 3 rule local / keep-fine |",
           "| --- | --- | ---: | --- | --- | --- | --- |"]
    for k in [k for k in TEXT_ORDER + VIS_ORDER if k in rr]:
        r = rr[k]; w = r["worst"]; kw = r["keep_fine_worst"]
        out.append(f"| `{k}` | {w['room_kept150']:.3f} / {kw['room_kept150']:.3f} | {w['room_kept2000']:.3f} | {w['move_median']:.2f} / {kw['move_median']:.2f} | {w['move_p90']:.2f} / {kw['move_p90']:.2f} | {w['nn5_150']:.3f} / {w['nn5_2000']:.3f} | {ok(r['meets'])} / {ok(r['keep_fine_meets'])} |")
    return "\n".join(out)


def m2_controls() -> str:
    d = load7("m2/m2_results.json"); rr = d["rules"]["per_config"]
    out = ["Control `ctrl-local-shuffled` (confinement around a random row's old centroid; first map seed). It must fail the quality clause.", "",
           "| Configuration | ratio 15 / 100 | Rows kept 150 | Median move | Fails quality | Fails the rule |", "| --- | --- | ---: | ---: | :---: | :---: |"]
    for k in [k for k in TEXT_ORDER + VIS_ORDER if k in rr]:
        c = rr[k]["control"]
        out.append(f"| `{k}` | {c['ratio15']:.3f} / {c['ratio100']:.3f} | {c['room_kept150']:.3f} | {c['move_median']:.2f} | {tf(rr[k]['control_fails_quality'])} | {tf(rr[k]['control_fails'])} |")
    return "\n".join(out)


def m2_tables() -> str:
    d = load7("m2/m2_results.json"); rr = d["rules"]["per_config"]
    out = [f"Settings hash `{d['settings_sha256'][:12]}…`. Per map seed. Ratio = B score over the best of three native-B maps (for the chain: Nomic's)."]
    for k in [k for k in TEXT_ORDER + VIS_ORDER if k in rr]:
        res = d[k]; nat = nat_den(res)
        out += ["", f"#### `{k}` (A = `{res['A']}`, B = `{res['B']}`{', then C = `' + res['C'] + '`' if res.get('C') else ''}; {res['data']}; keep-fine positions: {res['kf_source']})", "",
                "| Arm | B15 | B100 | B400 | ratio 15 / 100 / 400 | Room kept (150 / 2,000) | Median move (150 / 2,000) | p90 move (150) | 5-NN rooms kept (150 / 2,000) | Rows confined |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | ---: |"]
        for arm, a in res["arms"].items():
            b = a["B_truth"]
            cells = f"| `{arm}` | {b['k15']['mean']:.2f} | {b['k100']['mean']:.2f} | {b['k400']['mean']:.2f} | {b['k15']['mean'] / nat['k15']:.3f} / {b['k100']['mean'] / nat['k100']:.3f} / {b['k400']['mean'] / nat['k400']:.3f} |"
            if "stability" in a:
                s1, s2 = a["stability"]["150"], a["stability"]["2000"]
                cells += f" {s1['room_kept']:.3f} / {s2['room_kept']:.3f} | {s1['move_median_radii']:.2f} / {s2['move_median_radii']:.2f} | {s1['move_p90_radii']:.2f} | {s1['nn5_rooms_kept']:.3f} / {s2['nn5_rooms_kept']:.3f} |"
            else:
                cells += " — (own frame) | — | — | — |"
            cells += f" {a['confine']['confined_share']:.3f} |" if "confine" in a else " — |"
            out.append(cells)
        if "selfcheck" in res:
            sc = res["selfcheck"]
            out.append(f"\nSelf-check (m = every centroid reproduces the unconfined lists): {sc['identical_lists_share']:.3f} of {sc['rows']} rows.")
        diffs = [res["per_seed"][s]["info"].get("kf_query_pos_max_abs_diff_vs_saved") for s in res["per_seed"]]
        if any(v is not None for v in diffs):
            out.append(f"Query positions recomputed here vs the saved keep-fine coordinates: max abs difference {max(v for v in diffs if v is not None):.2e}.")
    return "\n".join(out)


def m2_reproduction() -> str:
    """keep-fine as rescored here from saved coordinates vs the round-5 / round-3 stored numbers."""
    d = load7("m2/m2_results.json"); r5 = load5("r1/r1_results.json")
    out = ["`keep-fine` rescored here (from round 5's saved coordinates, or recomputed) against the numbers stored by round 5 (B15 / B100 / rows kept 150). Max absolute difference over configurations and seeds:", ""]
    diffs = []
    for k in R5_ORDER:
        if k not in d:
            continue
        for s in SEEDS:
            a = d[k]["arms"][f"keep-fine@A{s}"]; b = r5[k]["arms"][f"keep-fine@A{s}"]
            diffs.append(max(abs(a["B_truth"]["k15"]["mean"] - b["B_truth"]["k15"]["mean"]), abs(a["B_truth"]["k100"]["mean"] - b["B_truth"]["k100"]["mean"]),
                             100 * abs(a["stability"]["150"]["room_kept"] - b["stability"]["150"]["room_kept"])))
    out.append(f"- round 5 configurations a–d: {max(diffs):.4f} points over {len(diffs)} (configuration, seed) cells." if diffs else "- none")
    ch = "qwen3_onto_jina_then_nomic"
    if ch in d and ch in r5:
        dd = []
        for s in SEEDS:
            a = d[ch]["arms"][f"keep-fine-twice@A{s}"]; b = r5[ch]["chain"]["arms"][f"twice@A{s}"]
            dd.append(max(abs(a["B_truth"]["k15"]["mean"] - b["C_truth"]["k15"]["mean"]), 100 * abs(a["stability"]["150"]["room_kept"] - b["stability_vs_A"]["150"]["room_kept"])))
        out.append(f"- two swaps in a row (recomputed here): {max(dd):.4f} points.")
    u3 = json.loads((R.R3_ROOT / "u3" / "u3_results.json").read_text())
    for k in VIS_ORDER:
        if k in d and k in u3:
            a = d[k]["arms"]["keep-fine@A42"]; b = u3[k]["arms"]["transfer"]
            out.append(f"- `{k}` (recomputed here, map seed 42 = round 3's map): {max(abs(a['B_truth']['k15']['mean'] - b['B_truth']['k15']['mean']), 100 * abs(a['stability']['150']['room_kept'] - b['stability']['150']['room_kept'])):.4f} points vs round 3's `transfer`.")
    return "\n".join(out)


# ------------------------------------------------------------------------------------------ report
def r7_rows() -> list[tuple[bool | None, str, str, str]]:
    rows = []
    p = R7 / "m2" / "m2_results.json"
    if p.exists():
        d = load7("m2/m2_results.json"); sm = d["rules"]["summary"]; rr = d["rules"]["per_config"]
        rows.append((sm["met"], f"M2 (keep-fine-local, m = {sm['m']}, is the recipe)",
                     f"500-token all meet {tf(sm['all_500_meet'])}; 120-token {sm['n120_meet']} of {sm['n120_tested']} (line {settings7()['r7']['m2']['rule_120_min_pairs']}); quality within {settings7()['r7']['m2']['rule_max_quality_drop']:.2f} of keep-fine everywhere {tf(sm['quality_drop_ok_all_text'])}",
                     f"shuffled control fails quality {tf(sm['controls_fail_quality_all'])}; keep-fine baseline meets the rule {tf(sm['baseline_meets_rule'])}"))
        c = settings7()["r7"]["m2"]
        for k in c["rule_500_configs"] + c["rule_120_pairs"]:
            if k in rr:
                r = rr[k]; w = r["worst"]
                rows.append((bool(r["meets"] and r["quality_drop_ok"]), f"M2 `{k}` (lines {ok(r['meets'])}, drop clause {ok(r['quality_drop_ok'])})", f"ratio15 {w['ratio15']:.3f}, ratio100 {w['ratio100']:.3f} (Δ vs keep-fine {w['d15']:+.3f} / {w['d100']:+.3f}), room kept {w['room_kept150']:.3f}, median move {w['move_median']:.2f}",
                             f"control fails quality {tf(r['control_fails_quality'])}; keep-fine meets {tf(r['keep_fine_meets'])}"))
    rows.sort(key=lambda t: (t[0] is not False, t[0] is True))
    return rows


def report_decisions() -> str:
    out = ["| Rule | Outcome | Key numbers (worst seed) | Controls / baseline |", "| --- | --- | --- | --- |"]
    out += [f"| {n} | {'MET' if m else 'MISSED'} | {k} | {c} |" for m, n, k, c in r7_rows()]
    out.append("| M1 (what costs stability; measurement) | measurement | see the M1 summary | — |")
    return "\n".join(out)


def _parse_md_rows(md: str) -> list[list[str]]:
    rows = []
    for line in md.splitlines():
        if not line.startswith("|") or set(line.replace("|", "").strip()) <= set("-: "):
            continue
        rows.append([c.strip() for c in line.strip().strip("|").split("|")])
    return rows[1:]


def _r6_res() -> dict:
    from experiments.plato_20261126 import r6_common as R6C
    os.environ["TMPDIR"] = str(R.TMPDIR)
    R.repatch_imported()
    d = json.loads((R6 / "h1" / "h1_results.json").read_text())
    s6, sha6 = R6C.load_r6_settings(log_it=False)
    if d["settings_sha256"] != sha6:
        raise RuntimeError("round-6 results do not match round 6's freeze")
    verify_result_settings(d, s6, sha6, context="r6 h1_results.json")
    return d


def all_rounds() -> str:
    """Every decision rule of rounds 1-7: rounds 1-4 by round 4's generator (which calls rounds 1-3's),
    round 5 by round 5's, round 6 by round 6's, round 7 here, each from its own result files."""
    from experiments.plato_20261126 import r4_tables as T4
    from experiments.plato_20261126 import r5_tables as T5
    from experiments.plato_20261126 import r6_tables as T6
    os.environ["TMPDIR"] = str(R.TMPDIR)
    R.repatch_imported()
    out = ["| Round | Rule | Outcome | Key numbers | Controls / baseline |", "| --- | --- | --- | --- | --- |"]
    out += T4.all_rounds().splitlines()[2:]
    for r in _parse_md_rows(T5.report_decisions()):
        out.append(f"| 5 | {r[0]} | {r[1]} | {r[2]} | {r[3]} |")
    for r in _parse_md_rows(T6.block_report_decisions(_r6_res())):
        out.append(f"| 6 | {r[0]} | {r[1]} | {r[2]} | {r[3]} |")
    for m, n, k, c in r7_rows():
        out.append(f"| 7 | {n} | {'MET' if m else 'MISSED'} | {k} | {c} |")
    return "\n".join(out)


def _rounds_rows():
    return [tuple(x.strip() for x in line.strip().strip("|").split("|"))[:5] for line in all_rounds().splitlines()[2:]]


def _is_met(outcome: str):
    from experiments.plato_20261126 import r4_tables as T4
    return T4._is_met(outcome)


def synth_fails() -> str:
    rows = _rounds_rows()
    out = [f"- Round {rd}, {rule}: {o}; {k}." for rd, rule, o, k, c in rows if _is_met(o) is False]
    other = [(rd, rule, o) for rd, rule, o, k, c in rows if _is_met(o) is None]
    if other:
        out.append("- Neither met nor missed (gates and measurements): " + "; ".join(f"round {rd} {rule} ({o})" for rd, rule, o in other) + ".")
    return "\n".join(out)


def synth_holds() -> str:
    return "\n".join(f"- Round {rd}, {rule}: {o}; {k}. Controls: {c}." for rd, rule, o, k, c in _rounds_rows() if _is_met(o))


def synth_counts() -> str:
    rows = _rounds_rows()
    by = {}
    for rd, rule, o, k, c in rows:
        m = _is_met(o)
        b = by.setdefault(rd, [0, 0, 0])
        b[0 if m is False else (1 if m else 2)] += 1
    out = ["| Round | Rule lines missed | met | neither (gates, measurements) |", "| --- | ---: | ---: | ---: |"]
    out += [f"| {rd} | {v[0]} | {v[1]} | {v[2]} |" for rd, v in sorted(by.items())]
    return "\n".join(out)


def resources() -> str:
    r = json.loads((R7 / "resources.json").read_text())
    L = r["limits"]
    rows = [("GPU stage-hours (lease wall time)", f"{r['gpu_stage_h']:.3f} h", f"{L['gpu_h']} h"),
            ("Waiting for the lease (not GPU time)", f"{r['lease_wait_h']:.3f} h", "—"),
            ("CPU core-hours (systemd units, journal 'Consumed ... CPU time'; interactive helpers not counted)", f"{r['cpu_core_h']:.3f} h", f"{L['cpu_core_h']} h"),
            ("Peak VRAM, in-process torch (subprocess workers not counted)", f"{r['peak_vram_gib']:.2f} GiB", f"{L['vram_gib']} GiB"),
            ("Round-7 directory", f"{r['r7_dir_gib']:.3f} GiB", f"{L['disk_gib']} GiB"),
            ("/data2 free", f"{r['data2_free_gib']:.0f} GiB", f">= {L['data2_min_free_gib']:.0f} GiB"),
            ("/data free", f"{r['data_free_gib']:.0f} GiB", f">= {L['data_min_free_gib']:.0f} GiB"),
            ("Wall clock (from the round-7 start)", f"{r['wall_h']:.2f} h", f"{L['wall_h']} h"),
            ("Kernel alert lines (nvidia_uvm / soft lockup / general protection)", f"{len(r['kernel_alert_lines'])}", "0")]
    out = [f"Measured {r['measured_utc']}.", "", "| Resource | Used | Limit |", "| --- | ---: | ---: |"] + [f"| {a} | {b} | {c} |" for a, b, c in rows]
    out += ["", "CPU by unit: " + ", ".join(f"`{k}` {v:.3f} h" for k, v in r["cpu_core_h_by_unit"].items()) + "."]
    return "\n".join(out)


def recipes() -> str:
    from experiments.plato_20261126 import r4_tables as T4
    from experiments.plato_20261126 import r5_tables as T5
    os.environ["TMPDIR"] = str(R.TMPDIR)
    R.repatch_imported()
    r5 = load5("r1/r1_results.json"); rr5 = r5["rules"]
    d = load7("m2/m2_results.json"); sm = d["rules"]["summary"]; rr = d["rules"]["per_config"]
    rows = _m1_rows()
    s500 = [k for k in settings7()["r7"]["m2"]["rule_500_configs"]]
    s120 = [k for k in settings7()["r7"]["m2"]["rule_120_pairs"]]
    kf500 = [r for r in rows if r["data"] in ("fw1m", "fwall")]
    kf120 = [r for r in rows if r["data"] in ("fw120", "fw120_1m")]
    w = lambda ks, f, lo=True: (min if lo else max)(rr[k]["worst"][f] for k in ks)
    L = lines()
    out = []
    # (b)
    if sm["met"]:
        head = f"**(b) Replacing a text encoder under an existing map: confined swap `keep-fine-local` with m = {sm['m']} (rule M2 met).**"
    else:
        head = f"**(b) Replacing a text encoder under an existing map: unchanged from round 5, a result on the 500-token text pairs, not a general recipe (rule R1 missed in round 5; the confined variant, rule M2, missed in round 7).**"
    out.append(head)
    steps = ["1. Re-embed every row with the new encoder.",
             "2. Keep each fine centroid's members (nearest old centroid by the old vector) and 3D position; set its vector to the normalised mean of its members' new vectors; drop empty centroids. No training.",
             (f"3. Place each existing row by the map's rule (15 centroids, micro_source10), choosing its 15 centroids among the {sm['m']} centroids nearest on the map to its old centroid; place new rows unconfined." if sm["met"]
              else "3. Place every row by the map's own rule (15 nearest transferred centroids, micro_source10)."),
             "4. Do not refit the centroids or keep only coarser levels (rounds 3 and 4)."]
    out += steps
    out.append(f"Measured, `keep-fine` (round 5, worst seed): 500-token text pairs ratio15 ≥ {min(r['w']['r15'] for r in kf500):.3f}, ratio100 ≥ {min(r['w']['r100'] for r in kf500):.3f}, rows kept {min(r['w']['kept150'] for r in kf500):.3f}–{max(r['w']['kept150'] for r in kf500):.3f} (line {L['kept']:.2f}); "
               f"120-token configurations (rounds 5 and 7) rows kept {min(r['w']['kept150'] for r in kf120):.3f}–{max(r['w']['kept150'] for r in kf120):.3f}, p90 move up to {max(r['w']['p90'] for r in kf120):.2f} radii.")
    out.append(f"Measured, `keep-fine-local` m = {sm['m']} (round 7, worst seed): 500-token configurations ratio15 ≥ {w(s500, 'ratio15'):.3f}, ratio100 ≥ {w(s500, 'ratio100'):.3f}, rows kept {w(s500, 'room_kept150'):.3f}–{w(s500, 'room_kept150', False):.3f}, Δ vs keep-fine ≥ {min(w(s500, 'd15'), w(s500, 'd100')):+.3f}; "
               f"round 5's 120-token pairs {sm['n120_meet']} of {sm['n120_tested']} meet, ratio15 ≥ {w(s120, 'ratio15'):.3f}, rows kept {w(s120, 'room_kept150'):.3f}–{w(s120, 'room_kept150', False):.3f}, p90 move ≤ {w(s120, 'move_p90', False):.2f} radii, Δ vs keep-fine ≥ {min(w(s120, 'd15'), w(s120, 'd100')):+.3f}.")
    out.append("")
    # (c)
    vis = [k for k in VIS_ORDER if k in rr]
    out.append("**(c) Replacing a vision encoder under an existing map: no recipe.** " + "; ".join(
        f"`{k}` confined: ratio15 {rr[k]['worst']['ratio15']:.3f}, ratio100 {rr[k]['worst']['ratio100']:.3f}, rows kept {rr[k]['worst']['room_kept150']:.3f} ({ok(rr[k]['meets'])} on round 3's lines; keep-fine {ok(rr[k]['keep_fine_meets'])})" for k in vis) + ".")
    out.append("")
    # (a)
    out.append("**(a) Letting a second text encoder query an existing map without re-embedding the map's rows: no recipe** (unchanged since round 4; no later round tested it).")
    out.append("")
    # (d)
    h = _r6_res(); h1, h2, mc = h["rule_h1"], h["rule_h2"], h["mixed_cost"]
    k1 = load5("k1/k1_results.json")
    tp = min(k1["arms"][f"translate-place-s{s}|full"]["e150_six"]["mean"] for s in SEEDS)
    tpl = min(k1["arms"][f"translate-place-s{s}|full"]["l2_six"]["mean"] for s in SEEDS)
    q2 = T4.load("q2/q2_results.json")["rule_q2"]
    w1 = min(v["e150_top3"] for v in q2["per_seed"].values()); w2 = min(v["l2_top3"] for v in q2["per_seed"].values())
    KL = settings7()["r5"]["k1"]["lines"]
    out += ["**(d) Putting typed text on an image map (DINOv2 PCA-768 map, Qwen3 text): a route that falls short of its lines (round 3 V1, round 4 Q2, round 5 K1, round 6 H1 missed).**",
            "1. Train round 2's translator (ridge start, residual MLP, cosine loss) from text vectors to image vectors on the text people wrote for the map's images where it exists, mixed with machine captions (round 6 `mixed-trained`; H2 met).",
            "2. Place the translated vector by the map's own rule (round 3 V2 met); offer a short list of three rooms by the 50 nearest map rows' votes.",
            f"Measured: machine captions land in the right room or its five nearest {tp:.2f}% at 150 rooms and {tpl:.2f}% at 2,049 (worst seed; V1 lines {KL['v1_e150_six']:.0f} / {KL['v1_l2_six']:.0f}); top-three list {w1:.2f}% / {w2:.2f}% (Q2 lines {KL['q2_e150_top3']:.0f} / {KL['q2_l2_top3']:.0f}). "
            f"Human-written text (alt-text, prompts): `mixed-trained` worst seed {h1['best_worst_seed']:.2f}% at 150 rooms (H1 line {h1['line_pct']:.0f}), against {h1['arms']['florence-plain']['worst']:.2f}% for the caption-trained translator; "
            f"gain {h2['candidates']['mixed-trained']['diff_pts']:+.2f} points [{h2['candidates']['mixed-trained']['ci']['ci_low']:+.2f}, {h2['candidates']['mixed-trained']['ci']['ci_high']:+.2f}]; cost on machine captions {mc['seed_mean_diff_pts']:+.2f} points (seed mean). Nearest-caption lookup does not replace the translator (K1 missed)."]
    return "\n".join(out)


def never_tested() -> str:
    """The largest row count any swap or placement test used, from the result files."""
    r5 = load5("r1/r1_results.json"); d = load7("m2/m2_results.json")
    m1 = load7("m1/m1_results.json")
    nmax = max([r5[k]["n_ref"] for k in R5_ORDER] + [v["n_ref"] for v in m1.values() if isinstance(v, dict) and "n_ref" in v])
    return f"Largest reference set in any encoder-swap test (rounds 3 to 7): {nmax:,} rows."


def log_basemap() -> str:
    d = load7("m2/m2_results.json"); sm = d["rules"]["summary"]; s = load7("m2/select_results.json")["select"]
    rows = _m1_rows()
    ch = [y["w"]["kept150"] - x["w"]["kept150"] for p in ("jina_onto_nomic", "nomic_onto_jina") for x, y in [(_row(rows, p, "fw1m"), _row(rows, p, "fw120_1m"))]]
    rw = [y["w"]["kept150"] - x["w"]["kept150"] for p in ("jina_onto_nomic", "nomic_onto_jina", "minilm_onto_bge", "bge_onto_minilm") for x, y in [(_row(rows, p, "fw120_1m"), _row(rows, p, "fw120"))]]
    en = [y["w"]["kept150"] - x["w"]["kept150"] for a, b in (("jina_onto_nomic", "minilm_onto_bge"), ("nomic_onto_jina", "bge_onto_minilm")) for x, y in [(_row(rows, a, "fw120_1m"), _row(rows, b, "fw120_1m"))]]
    return "\n".join([
        f"- **M2 {'MET' if sm['met'] else 'MISSED'}** (m = {sm['m']}, chosen on Qwen3 onto Jina by the frozen criterion, met {tf(s['criterion_met'])}): 500-token configurations all meet {tf(sm['all_500_meet'])}; 120-token pairs {sm['n120_meet']} of {sm['n120_tested']} (line {settings7()['r7']['m2']['rule_120_min_pairs']}); quality within {settings7()['r7']['m2']['rule_max_quality_drop']:.2f} of keep-fine everywhere {tf(sm['quality_drop_ok_all_text'])}; shuffled control fails quality {tf(sm['controls_fail_quality_all'])}.",
        f"- M1 (measurement): rows kept changes by {', '.join(f'{v:+.3f}' for v in ch)} for 500 → 120-token chunks (Jina/Nomic, 1M rows), {', '.join(f'{v:+.3f}' for v in rw)} for 1M → 2M rows, {', '.join(f'{v:+.3f}' for v in en)} for Jina/Nomic → MiniLM/bge-small."])


def check_cpu() -> str:
    c = load7("m2/check_cpu.json")
    return "\n".join([f"Separately written CPU check (`r7_check_cpu.py`: numpy matmuls for membership, centroid means and both top-15 searches, cKDTree for the 3D map score; shares only the map's placement routine and the room cut) on `qwen3_onto_jina`, Jina map seed 42, m = {c['m']}:", "",
        "| Number | CPU check | Stored by `r7_m2.py` |", "| --- | ---: | ---: |",
        f"| B15, keep-fine-local | {c['B15_local']:.3f} | {c['stored']['B15_local']:.3f} |",
        f"| B15, keep-fine | {c['B15_keep_fine']:.3f} | {c['stored']['B15_keep_fine']:.3f} |",
        f"| rows kept (150), keep-fine-local | {c['room_kept150_local']:.4f} | {c['stored']['room_kept150_local']:.4f} |",
        f"| rows confined | {c['confined_share']:.4f} | {c['stored']['confined_share']:.4f} |",
        "", f"Largest difference: {c['max_abs_diff_pts']:.3f} points. CPU ratio15: keep-fine-local {c['ratio15_local']:.3f}, keep-fine {c['ratio15_keep_fine']:.3f} (best native B15 {c['native_best_B15']:.3f})."])


SECTIONS = {"M1_SUMMARY": m1_summary, "M1_COMPARE": m1_compare, "M1_CONTRASTS": m1_contrasts, "M1_TABLES": m1_tables, "M1_DESCRIBE": m1_describe,
            "M2_SELECT": m2_select, "M2_SUMMARY": m2_summary, "M2_QUALITY": m2_quality, "M2_STABILITY": m2_stability, "M2_CONTROLS": m2_controls,
            "M2_TABLES": m2_tables, "M2_REPRO": m2_reproduction, "REPORT_DECISIONS": report_decisions, "ALL_ROUNDS": all_rounds,
            "SYNTH_FAILS": synth_fails, "SYNTH_HOLDS": synth_holds, "SYNTH_COUNTS": synth_counts, "RECIPES": recipes, "RESOURCES": resources,
            "NEVER_TESTED": never_tested, "CHECK_CPU": check_cpu, "LOG_BASEMAP": log_basemap}


def replace_block(page: Path, name: str, body: str) -> None:
    txt = page.read_text()
    b, e = f"<!-- BEGIN R7_TABLES {name} -->", f"<!-- END R7_TABLES {name} -->"
    pat = re.compile(re.escape(b) + r".*?" + re.escape(e), re.S)
    if not pat.search(txt):
        raise SystemExit(f"markers for {name} not found in {page}")
    page.write_text(pat.sub(lambda _m: f"{b}\n{body}\n{e}", txt))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--page", required=True)
    ap.add_argument("--section", action="append", required=True)
    a = ap.parse_args()
    for s in a.section:
        replace_block(Path(a.page), s, SECTIONS[s]())
        print(f"filled {s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
