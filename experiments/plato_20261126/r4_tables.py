"""Generate every table and every number on the round-4 pages from result JSON files.

  python r4_tables.py --page PATH --section NAME [--section NAME ...]
replaces the block between <!-- BEGIN R4_TABLES NAME --> and <!-- END R4_TABLES NAME -->.
Each round-4 result JSON is verified against the round-4 freeze it ran under (hash + settings_used);
the cross-round table calls rounds 1-3's own generators, which read and verify their result files.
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
from experiments.plato_20261126 import r4_common as R  # noqa: E402
from experiments.plato_20261126.plato_settings import verify_result_settings  # noqa: E402

R4 = R.R4_ROOT
SEEDS = ["42", "43", "44"]
L1_ORDER = ["qwen3_onto_jina", "nomic_onto_jina", "clip_onto_siglip2", "siglip2_onto_dino", "clip_onto_dino"]
LEVELS = ["keep-fine", "keep-coarse", "keep-rooms"]


def load(rel: str) -> dict[str, Any]:
    d = json.loads((R4 / rel).read_text())
    sha = d["settings_sha256"]
    verify_result_settings(d, R.load_settings_by_sha(sha), sha, context=rel)
    return d


def ci(c: dict) -> str:
    return f"{c['mean']:.2f} [{c['ci_low']:.2f}, {c['ci_high']:.2f}]"


def tf(b) -> str:
    return f"`{bool(b)}`"


# ------------------------------------------------------------------------------------------ L1
def _worst(per: dict, key: str, low=True):
    vals = [v[key] for v in per.values()]
    return min(vals) if low else max(vals)


def l1_level_cells(lv: dict) -> str:
    per = lv["per_seed"]
    return (f"ratio15 {_worst(per, 'ratio15'):.3f}, ratio100 {_worst(per, 'ratio100'):.3f}, room kept {_worst(per, 'room_kept150'):.3f}, "
            f"median move {_worst(per, 'move_median', low=False):.2f}")


def l1_summary() -> str:
    d = load("l1/l1_results.json")
    rr = d["rules"]
    lines = ["**Decision test L1 per pair (generated). Misses first.** Worst seed per level (lowest ratio and room-kept share, largest median move). "
             "Strict reading: every clause as measured. Plan's reading for `keep-rooms`: quality clause only (membership kept by construction).", ""]
    rows = []
    for p in [p for p in L1_ORDER if p in rr]:
        r = rr[p]
        fin = r["finest_passing"]
        kr = r["levels"].get("keep-rooms")
        plan_fin = fin
        if fin is None and kr is not None and kr["quality_all_seeds"]:
            plan_fin = "keep-rooms"
        parts = [f"`{g}` {'meets' if r['levels'][g]['meets'] else 'misses'} ({l1_level_cells(r['levels'][g])})" for g in LEVELS if g in r["levels"]]
        rows.append((fin is not None, f"- **{'finest passing: `' + fin + '`' if fin else 'NO LEVEL PASSES'}** `{p}` (plan's reading for keep-rooms: "
                     f"{'`' + plan_fin + '`' if plan_fin else 'none'}): " + "; ".join(parts) + "."))
    rows.sort(key=lambda t: t[0])
    lines += [t[1] for t in rows]
    ctrl = {p: {g: rr[p]["levels"][g]["control_fails"] for g in LEVELS if g in rr[p]["levels"]} for p in rr}
    cq = {p: {g: rr[p]["levels"][g]["control_fails_quality"] for g in LEVELS if g in rr[p]["levels"]} for p in rr}
    lines.append("- Controls (kept membership shuffled) fail the rule at every level on every pair: "
                 + tf(all(all(v.values()) for v in ctrl.values())) + "; fail the quality clause: "
                 + "; ".join(f"{p}: " + ", ".join(f"{g} {tf(v)}" for g, v in cq[p].items()) for p in L1_ORDER if p in cq) + ".")
    lines.append("- `native-aligned` (the far end) fails the rule on every pair: " + tf(all(rr[p]["native_aligned_fails"] for p in rr))
                 + "; the untouched old map (`A-map`) fails it on every pair: " + tf(all(rr[p]["a_map_fails"] for p in rr)) + ".")
    return "\n".join(lines)


def l1_tables() -> str:
    d = load("l1/l1_results.json")
    rr = d["rules"]
    out = [f"Settings hash `{d['settings_sha256'][:12]}…`. Round 3's U3 scores: map score = share of the true k nearest among the k nearest in 3D (4,096 queries); "
           "`B` = arriving encoder's truth, `A` = old encoder's truth; ratio = B score over the best of three native-B maps. Stability against map A (rooms: mass-weighted 3D k-means "
           "of A's fine-centroid positions): room kept, median and p90 move in room radii, share of each room's five nearest rooms kept. Border: B15 for queries whose 15 true "
           "B-neighbours all lie in one 150-room room (`in`) and for the rest (`span`). `-globalq` rows: keep-rooms with query rows placed among all rooms' centroids (sensitivity; "
           "reference rows unchanged, so no stability columns).", ""]
    for p in [p for p in L1_ORDER if p in d and isinstance(d[p], dict) and "arms" in d[p]]:
        res = d[p]; A = res["arms"]; nat = rr[p]["native_denominator"]; b = res["border"]
        kc = res.get("keep_coarse_info", {})
        out += [f"#### `{p}` (A = `{res['A']}`, B = `{res['B']}`; {res['n_ref']:,} rows; A has {res['k_coarse']:,} coarse ({kc.get('coarse_kept', 0):,} with members) and "
                f"{res['k_fine']:,} fine centroids; queries inside one room {b['n_inside']:,}, spanning {b['n_spanning']:,})", "",
                "| Arm | B15 | B100 | B400 | ratio 15 / 100 / 400 | A15 | A100 | Room kept (150 / 2,000) | Median move (150 / 2,000) | p90 move (150) | 5-NN rooms kept (150 / 2,000) | Border B15 in / span |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for arm, v in A.items():
            bt = v["B_truth"]; at = v["A_truth"]
            rat = " / ".join(f"{bt[k]['mean'] / nat[k]:.3f}" for k in ("k15", "k100", "k400"))
            st = v.get("stability")
            if st and not arm.startswith("native-s"):
                s1, s2 = st["150"], st["2000"]
                stab = (f"{s1['room_kept']:.3f} / {s2['room_kept']:.3f} | {s1['move_median_radii']:.2f} / {s2['move_median_radii']:.2f} | {s1['move_p90_radii']:.2f} | "
                        f"{s1['nn5_rooms_kept']:.3f} / {s2['nn5_rooms_kept']:.3f}")
            else:
                stab = "— | — | — | —"
            bd = v["border_B15"]
            out.append(f"| `{arm}` | {bt['k15']['mean']:.2f} | {bt['k100']['mean']:.2f} | {bt['k400']['mean']:.2f} | {rat} | {at['k15']['mean']:.2f} | {at['k100']['mean']:.2f} | {stab} | "
                       f"{bd['inside']:.2f} / {bd['spanning']:.2f} |")
        infos = [A[a]["keep_rooms_info"] for a in A if a.startswith("keep-rooms-s") and "keep_rooms_info" in A[a]]
        if infos:
            i0 = infos[0]
            out.append("")
            out.append(f"keep-rooms layout: {i0['rooms']} rooms fitted, {i0['empty_rooms']} empty; rooms at the coarse floor {i0['rooms_coarse_floor']}, capped by row count "
                       f"{i0['rooms_capped_by_rows']}; coarse centroids in total {i0['k_coarse_total']:,}, fine {i0['k_fine_total']:,} (first seed).")
        out.append("")
    # rule table per level
    out += ["**Rule L1 by level** (worst seed; `Q` quality clause, `S` stability clause; keep-rooms' S is not informative per the plan):", "",
            "| Pair | Level | ratio15 | ratio100 | room kept 150 | median move | Q all seeds | S all seeds | Meets (strict) | Control meets |",
            "| --- | --- | --- | --- | --- | --- | :---: | :---: | :---: | :---: |"]
    for p in [p for p in L1_ORDER if p in rr]:
        for g in LEVELS:
            if g not in rr[p]["levels"]:
                continue
            lv = rr[p]["levels"][g]; per = lv["per_seed"]
            out.append(f"| `{p}` | `{g}` | {_worst(per, 'ratio15'):.3f} | {_worst(per, 'ratio100'):.3f} | {_worst(per, 'room_kept150'):.3f} | {_worst(per, 'move_median', False):.2f} | "
                       f"{tf(all(x['quality'] for x in per.values()))} | {tf(all(x['stability'] for x in per.values()))} | {tf(lv['meets'])} | {tf(lv['control']['meets'])} |")
    # border price
    out += ["", "**Price of freezing rooms** (B15 for queries inside one room vs spanning rooms; seed range for keep-rooms):", "",
            "| Pair | best native in / span | keep-fine in / span | keep-rooms in / span (seed range) | keep-rooms span − native span |", "| --- | --- | --- | --- | --- |"]
    for p in [p for p in L1_ORDER if p in d and isinstance(d[p], dict) and "arms" in d[p]]:
        A = d[p]["arms"]
        nb = max((A[f"native-s{s}"] for s in SEEDS), key=lambda v: v["B_truth"]["k15"]["mean"])["border_B15"]
        kf = A["keep-fine"]["border_B15"]
        kr = [A[f"keep-rooms-s{s}"]["border_B15"] for s in SEEDS if f"keep-rooms-s{s}" in A]
        if not kr:
            continue
        ins = [x["inside"] for x in kr]; sp = [x["spanning"] for x in kr]
        out.append(f"| `{p}` | {nb['inside']:.2f} / {nb['spanning']:.2f} | {kf['inside']:.2f} / {kf['spanning']:.2f} | {min(ins):.2f}–{max(ins):.2f} / {min(sp):.2f}–{max(sp):.2f} | "
                   f"{min(sp) - nb['spanning']:+.2f} to {max(sp) - nb['spanning']:+.2f} |")
    # reproduction vs round 3
    try:
        r3 = json.loads((R.R3_ROOT / "u3" / "u3_results.json").read_text())
        chk = []
        for p in [p for p in L1_ORDER if p in d and p in r3 and "arms" in d[p]]:
            a, b = d[p]["arms"]["keep-fine"], r3[p]["arms"]["transfer"]
            chk.append(f"`{p}` keep-fine B15 {a['B_truth']['k15']['mean']:.2f} vs round 3 transfer {b['B_truth']['k15']['mean']:.2f}, room kept "
                       f"{a['stability']['150']['room_kept']:.3f} vs {b['stability']['150']['room_kept']:.3f}")
        out += ["", "**Reproduction check** against round 3's `u3_results.json`: " + "; ".join(chk) + "."]
    except FileNotFoundError:
        pass
    return "\n".join(out)


# ------------------------------------------------------------------------------------------ Q1
def q1_tables() -> str:
    d = load("q1/q1_results.json")
    sc = d["scan"]
    out = [f"Settings hash `{d['settings_sha256'][:12]}…`. Files scanned under `gsv:/data2/monet` (plus extra paths given): {sc['n_files']:,} "
           f"(by extension: " + ", ".join(f"`{k or '(none)'}` {v:,}" for k, v in sorted(sc["by_ext"].items(), key=lambda x: -x[1])) + ").", "",
           f"Columns of the captioned-pairs table: " + ", ".join(f"`{c}`" for c in d["pairs_parquet_columns"]) + ".", "",
           "Distinct parquet schemas found:", "", "| Columns | Files | Example |", "| --- | ---: | --- |"]
    for k, v in sc["parquet_schemas"].items():
        out.append(f"| `{k}` | {v['n_files']:,} | `{v['example'].replace('/data2/', 'gsv:/data2/')}` |")
    def grp(items, key):
        g = {}
        for f in items:
            k = (str(Path(f["path"]).parent).replace("/data2/", "gsv:/data2/"),) + key(f)
            g[k] = g.get(k, 0) + 1
        return g
    tl = [f for f in sc["text_like"] if f["kind"] != "json key"]
    out += ["", "Table/array fields whose name looks like text (regex on names), grouped by directory:", "", "| Directory | Kind | Fields | Files |", "| --- | --- | --- | ---: |"]
    for (dr, kind, flds), n in grp(tl, lambda f: (f["kind"], ", ".join(f.get("fields", [])))).items():
        out.append(f"| `{dr}` | {kind} | `{flds}` | {n:,} |")
    out += ["", "Per-row text fields and who wrote them (grouped by directory):", "", "| Directory | Field | Written by | Files |", "| --- | --- | --- | ---: |"]
    for (dr, fld, who), n in grp(d["per_row_text_fields"], lambda f: (f["field"], f["written_by"])).items():
        out.append(f"| `{dr}` | `{fld}` | {who} | {n:,} |")
    for pth, v in d["cluster_label_join"].items():
        out.append(f"- `{pth.replace('/data2/', 'gsv:/data2/')}` cluster labels joined to held-out images by perceptual hash: {v['n_heldout']:,} rows ("
                   + ", ".join(f"{k} {n:,}" for k, n in v["by_source"].items()) + (f"; {v['words']['min']}–{v['words']['max']} words, median {v['words']['median']:.0f}" if v["words"] else "") + ").")
    out += ["", f"JSON files with a text-like key name (manifest/config keys, not per-image text): {len(d['json_key_hits']):,}.",
            "", "Columns listed in the captioned-pairs file's pandas metadata but absent from the file (the source dataset's columns, not copied to this machine): "
            + ", ".join(f"`{c}`" for c in d["pairs_metadata_columns_absent_from_file"]) + "."]
    u = d["urls"]
    out += ["", f"Held-out rows with a source URL at all (not alt-text; counted, not used): {u['n_with_url']:,} of {sum(v['n'] for v in u['by_source'].values()):,}.", "",
            "| Source | Held-out rows | With URL |", "| --- | ---: | ---: |"]
    for s, v in sorted(u["by_source"].items(), key=lambda x: -x[1]["n"]):
        out.append(f"| `{s}` | {v['n']:,} | {v['with_url']:,} |")
    out += ["", f"Held-out rows with text not written by the captioner, found on disk: **{d['n_heldout_with_noncaptioner_text']:,}** "
            f"(step 2 needs {d['settings_used']['r4']['q1']['min_rows_for_step2']:,}); step run: {d['step']}."]
    return "\n".join(out)


def q1_fallback() -> str:
    d = load("q1/q1_results.json")["fallback"]
    out = [f"{d['n_names']:,} room names (Haiku, round 3 V2); words per name min {d['name_words']['min']}, median {d['name_words']['median']:.0f}, max {d['name_words']['max']}. "
           "Shares in %, three seeds as mean (range). `world` = the named world room; `six` = it or its five nearest; e150/l2 = the map room holding most of the named room's rows, six-room set.", ""]
    ms = ["world_room", "world_six", "e150_six", "l2_six"]

    def cell(v):
        return f"{np.mean(v):.1f} ({min(v):.1f}–{max(v):.1f})"
    for g, title in (("by_length", "By name length (words)"), ("by_size", "By room size (member rows, quartiles)")):
        out += [f"**{title}**", "", "| Group | Names | Translator | " + " | ".join(ms) + " |", "| --- | ---: | --- | " + " | ".join("---" for _ in ms) + " |"]
        for label, rec in d[g].items():
            if rec["n"] == 0:
                out.append(f"| {label} | 0 | — | " + " | ".join("—" for _ in ms) + " |")
                continue
            for t in ("base", "aug"):
                out.append(f"| {label} | {rec['n']:,} | {'plain (V1)' if t == 'base' else 'augmented (V2)'} | " + " | ".join(cell(rec[t][m]) for m in ms) + " |")
        out.append("")
    out.append("All names: " + "; ".join(f"{'plain' if t == 'base' else 'augmented'} " + ", ".join(f"{m} {cell(v)}" for m, v in d["all"][t].items()) for t in ("base", "aug")) + ".")
    out.append("Shuffled-names controls: " + "; ".join(f"`{c}` " + ", ".join(f"{m} {v:.1f}" for m, v in x.items()) for c, x in d["control"].items()) + ".")
    out.append("Mean map share of the named world room by size quartile (its chance rate for `world_room`, %): " + ", ".join(f"{k} {v:.3f}" for k, v in d["mass_share_by_size_world_room_pct"].items()) + ".")
    return "\n".join(out)


# ------------------------------------------------------------------------------------------ Q2
def q2_summary() -> str:
    d = load("q2/q2_results.json")
    r = d["rule_q2"]; c = d["settings_used"]["r4"]["q2"]
    per = r["per_seed"]
    lo1, lo2 = 100 * c["rule_q2_top3_e150_min"], 100 * c["rule_q2_top3_l2_min"]
    s = [f"**Decision test Q2 (generated): {'MET' if r['met'] else 'MISSED'}.** Top-three rooms by the 50-nearest-row votes (pre-registered primary method), full held-out captions, "
         f"lines {lo1:.0f}% at 150 rooms and {lo2:.0f}% at 2,049 rooms, every seed, both translators."]
    for t in ("plain", "aug"):
        s.append(f"- {'plain (V1)' if t == 'plain' else 'augmented (V2)'}: " + "; ".join(f"s{x}: {per[f'{t}-s{x}']['e150_top3']:.2f}% / {per[f'{t}-s{x}']['l2_top3']:.2f}% "
                                                                                           f"({'meets' if per[f'{t}-s{x}']['meets'] else 'misses'})" for x in SEEDS) + ".")
    s.append(f"- Controls: shuffled-pair translator {r['control_shuffled']['e150_top3']:.2f}% / {r['control_shuffled']['l2_top3']:.2f}% (fails: {tf(r['control_shuffled_fails'])}); "
             f"three largest rooms {r['control_mass']['e150_top3']:.2f}% / {r['control_mass']['l2_top3']:.2f}% (fails: {tf(r['control_mass_fails'])}). "
             f"Baseline ridge {r['baseline_ridge']['e150_top3']:.2f}% / {r['baseline_ridge']['l2_top3']:.2f}% (meets: {tf(r['baseline_ridge']['meets'])}).")
    sd = r["secondary_dist"]
    s.append("- Secondary method (distance to room centres), not the decision: " + "; ".join(f"{k} {v['e150_top3']:.2f}% / {v['l2_top3']:.2f}%" for k, v in sd.items()) + ".")
    return "\n".join(s)


def q2_tables() -> str:
    d = load("q2/q2_results.json")
    A = d["arms"]
    out = [f"Settings hash `{d['settings_sha256'][:12]}…`. {d['n_heldout']:,} held-out captions (target: the image's room), {d['n_names']:,} room names (target: the map room holding most of "
           "the named room's rows). Hit rate in % (caption bootstrap CI for single arms). Rooms: 150 (`e150`) and 2,049 (`l2`). Methods: `votes` = summed cosine of the 50 nearest map rows; "
           "`dist` = landing point to room centres; `union` = both lists (longer than n; mean length over the first 2,000 queries in brackets).", ""]
    for lv, name in (("e150", "150 rooms"), ("l2", "2,049 rooms")):
        out += [f"**{name}**", "", "| Arm | Text | votes top1 | votes top3 | votes top5 | dist top1 | dist top3 | dist top5 | union top1 | union top3 [len] | union top5 [len] |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for key, v in A.items():
            arm, kind = key.split("|")
            if arm.startswith("ctrl-largest"):
                out.append(f"| `{arm}` | {kind} | {v[f'{lv}_mass_top1']['mean']:.2f} | {v[f'{lv}_mass_top3']['mean']:.2f} | {v[f'{lv}_mass_top5']['mean']:.2f} | — | — | — | — | — | — |")
                continue
            cells = [f"{v[f'{lv}_votes_top{n}']['mean']:.2f}" for n in (1, 3, 5)] + [f"{v[f'{lv}_dist_top{n}']['mean']:.2f}" for n in (1, 3, 5)]
            cells += [f"{v[f'{lv}_union_top1']['mean']:.2f}"] + [f"{v[f'{lv}_union_top{n}']['mean']:.2f} [{v[f'{lv}_union_top{n}_len_first2000']['mean']:.1f}]" for n in (3, 5)]
            out.append(f"| `{arm}` | {kind} | " + " | ".join(cells) + " |")
        out.append("")
    r = d["rule_q2"]
    out += ["**Prefixes and names against Q2's lines (no rule):** " + "; ".join(f"`{k}` {v['e150_top3']:.2f}% / {v['l2_top3']:.2f}%" for k, v in {**r["prefixes_vs_lines"], **r["names_vs_lines"]}.items()) + "."]
    out += ["", "Checks: re-docked V1 translators vs V1's saved vectors, max abs difference " + ", ".join(f"{k.split('_')[0]} {v:.1e}" for k, v in d["checks"].items()) + "."]
    out += ["", "Top-1 vote for a full caption (votes top1) is a single guess by retrieval; V1's `in room` used the nearest map row to the landing point, so it is not the same number."]
    return "\n".join(out)


# ------------------------------------------------------------------------------------------ report
def resources() -> str:
    r = json.loads((R4 / "resources.json").read_text())
    L = r["limits"]
    rows = [("GPU stage-hours (lease wall time)", f"{r['gpu_stage_h']:.3f} h", f"{L['gpu_h']} h"),
            ("CPU core-hours (systemd units, journal 'Consumed ... CPU time'; interactive helpers not counted)", f"{r['cpu_core_h']:.3f} h", f"{L['cpu_core_h']} h"),
            ("Peak VRAM, in-process torch (subprocess workers not counted)", f"{r['peak_vram_gib']:.2f} GiB", f"{L['vram_gib']} GiB"),
            ("Round-4 directory", f"{r['r4_dir_gib']:.3f} GiB", f"{L['disk_gib']} GiB"),
            ("/data2 free", f"{r['data2_free_gib']:.0f} GiB", f">= {L['data2_min_free_gib']:.0f} GiB"),
            ("/data free", f"{r['data_free_gib']:.0f} GiB", f">= {L['data_min_free_gib']:.0f} GiB"),
            ("Wall clock (from the round-4 start)", f"{r['wall_h']:.2f} h", f"{L['wall_h']} h"),
            ("Kernel alert lines (nvidia_uvm / soft lockup / general protection)", f"{len(r['kernel_alert_lines'])}", "0")]
    out = [f"Measured {r['measured_utc']}.", "", "| Resource | Used | Limit |", "| --- | ---: | ---: |"] + [f"| {a} | {b} | {c} |" for a, b, c in rows]
    out += ["", "CPU by unit: " + ", ".join(f"`{k}` {v:.3f} h" for k, v in r["cpu_core_h_by_unit"].items()) + "."]
    return "\n".join(out)


def r4_rows() -> list[tuple[bool, str, str, str]]:
    rows = []
    if (R4 / "l1" / "l1_results.json").exists():
        d = load("l1/l1_results.json")
        for p in [p for p in L1_ORDER if p in d["rules"]]:
            r = d["rules"][p]
            for g in LEVELS:
                if g not in r["levels"]:
                    continue
                lv = r["levels"][g]
                note = " (S not informative; Q all seeds " + tf(lv["quality_all_seeds"]) + ")" if g == "keep-rooms" else ""
                rows.append((lv["meets"], f"L1 `{p}` `{g}`", l1_level_cells(lv) + note, f"shuffled fails {tf(lv['control_fails'])}; native-aligned fails {tf(r['native_aligned_fails'])}"))
    if (R4 / "q2" / "q2_results.json").exists():
        d = load("q2/q2_results.json"); r = d["rule_q2"]
        w1 = min(v["e150_top3"] for v in r["per_seed"].values()); w2 = min(v["l2_top3"] for v in r["per_seed"].values())
        rows.append((r["met"], "Q2 (top-three rooms, full captions, votes)", f"worst seed/translator 150-room {w1:.2f}%, 2,049-room {w2:.2f}%",
                     f"shuffled fails {tf(r['control_shuffled_fails'])}; largest-rooms fails {tf(r['control_mass_fails'])}; ridge baseline meets {tf(r['baseline_ridge']['meets'])}"))
    rows.sort(key=lambda t: t[0])
    return rows


def report_decisions() -> str:
    out = ["| Rule | Outcome | Key numbers (worst seed) | Controls / baseline |", "| --- | --- | --- | --- |"]
    out += [f"| {n} | {'MET' if m else 'MISSED'} | {k} | {c} |" for m, n, k, c in r4_rows()]
    return "\n".join(out)


def _parse_md_rows(md: str) -> list[list[str]]:
    rows = []
    for line in md.splitlines():
        if not line.startswith("|") or set(line.replace("|", "").strip()) <= set("-: "):
            continue
        rows.append([c.strip() for c in line.strip().strip("|").split("|")])
    return rows[1:]  # drop header


def all_rounds() -> str:
    """Every decision rule of rounds 1-4, regenerated now from each round's result files by that
    round's own generator (which verifies each file against the freeze it ran under)."""
    from experiments.plato_20261126 import plato_tables as P1T
    from experiments.plato_20261126 import r2_tables as R2T
    from experiments.plato_20261126 import r3_tables as R3T
    from experiments.plato_20261126 import r4_common as _R  # re-patch writers after the imports above
    _R._patch_earlier_writers()
    out = ["| Round | Rule | Outcome | Key numbers | Controls / baseline |", "| --- | --- | --- | --- | --- |"]
    for r in _parse_md_rows(P1T.gen_decisions()):
        out.append(f"| 1 | {r[0]} | {r[2]} | {r[3]} | {r[4]}{(' ; ' + r[5]) if len(r) > 5 and r[5] else ''} |")
    for r in _parse_md_rows(R2T.report_decisions()):
        out.append(f"| 2 | {r[0]} | {r[1]} | {r[2]} | {r[3]} |")
    for r in _parse_md_rows(R3T.report_decisions()):
        out.append(f"| 3 | {r[0]} | {r[1]} | {r[2]} | {r[3]} |")
    for m, n, k, c in r4_rows():
        out.append(f"| 4 | {n} | {'MET' if m else 'MISSED'} | {k} | {c} |")
    return "\n".join(out)


SECTIONS = {"L1_SUMMARY": l1_summary, "L1_TABLES": l1_tables, "Q1_TABLES": q1_tables, "Q1_FALLBACK": q1_fallback,
            "Q2_SUMMARY": q2_summary, "Q2_TABLES": q2_tables, "RESOURCES": resources, "REPORT_DECISIONS": report_decisions,
            "ALL_ROUNDS": all_rounds}


def replace_block(page: Path, name: str, body: str) -> None:
    txt = page.read_text()
    b, e = f"<!-- BEGIN R4_TABLES {name} -->", f"<!-- END R4_TABLES {name} -->"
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
