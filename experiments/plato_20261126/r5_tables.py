"""Generate every table and every number on the round-5 pages from result JSON files.

  python r5_tables.py --page PATH --section NAME [--section NAME ...]
replaces the block between <!-- BEGIN R5_TABLES NAME --> and <!-- END R5_TABLES NAME -->.
Each round-5 result JSON is verified against the round-5 freeze it ran under (hash + settings_used);
earlier rounds' numbers are read from their own verified result files.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.plato_20261126 import r5_common as R  # noqa: E402
from experiments.plato_20261126.plato_settings import verify_result_settings  # noqa: E402

R5 = R.R5_ROOT
SEEDS = ["42", "43", "44"]
CONFIG_OF = {"jina_onto_qwen3": "a", "jina_onto_nomic": "a", "qwen3_onto_jina": "b", "nomic_onto_jina": "b",
             "qwen3_onto_jina_all": "c", "bge_onto_minilm": "d", "minilm_onto_bge": "d", "nomic_onto_minilm": "d",
             "jina_onto_minilm": "d", "minilm_onto_nomic": "d", "minilm_onto_jina": "d"}
CONFIG_TITLE = {"a": "other direction", "b": "map seed", "c": "more rows", "d": "new pair, 120-token chunks"}
CLAUSE_NAME = {"ratio15": "quality at 15", "ratio100": "quality at 100", "room_kept": "rows kept in their 150-room room", "move": "median move"}


def load(rel: str) -> dict[str, Any]:
    d = json.loads((R5 / rel).read_text())
    sha = d["settings_sha256"]
    verify_result_settings(d, R.load_settings_by_sha(sha), sha, context=rel)
    return d


def ci(c: dict, nd: int = 2) -> str:
    return f"{c['mean']:.{nd}f} [{c['ci_low']:.{nd}f}, {c['ci_high']:.{nd}f}]"


def tf(b) -> str:
    return f"`{bool(b)}`"


def ok(b) -> str:
    return "pass" if b else "MISS"


# ------------------------------------------------------------------------------------------ R1
def r1_summary() -> str:
    d = load("r1/r1_results.json")
    rr, rule = d["rules"], d["rule_r1"]
    lines = [f"**Decision test R1 (generated): {'MET' if rule['met'] else 'MISSED'}.** Rule: `keep-fine` meets round 3's U3 rule "
             f"(ratio at 15 and at 100 >= 0.90 of the best native map, >= 80% of rows in their 150-room room, median move < 1 room radius) "
             f"on every frozen-map seed, in every configuration of a, b and c ({'all meet' if rule['abc_all_meet'] else ('missed: ' + ', '.join('`' + n + '`' for n in rule['abc_missed']) if rule['abc_missed'] else 'none missed, not all run')}), "
             f"and in at least {rule['d_min_pairs']} of the 6 directed pairs of d ({rule['d_passes']} of {rule['d_tested']} meet"
             + (f"; missed: {', '.join('`' + n + '`' for n in rule['d_missed'])}" if rule["d_missed"] else "") + ")."
             + ("" if rule["complete"] else " **Incomplete: not every configuration ran.**"),
             f"Plan's single-seed reading (frozen map seed 42 only): {'MET' if rule['met_seed42_reading'] else 'MISSED'}.", ""]
    order = sorted([n for n in rr if n in CONFIG_OF], key=lambda n: (rr[n]["meets"], CONFIG_OF[n], n))
    for n in order:
        r = rr[n]; w = r["worst"]
        miss = ", ".join(CLAUSE_NAME[c] for c in r["missed_clauses"])
        lines.append(f"- **{'MET' if r['meets'] else 'MISSED'}** ({CONFIG_OF[n]}) `{n}` worst seed: ratio15 {w['ratio15']:.3f}, ratio100 {w['ratio100']:.3f}, "
                     f"room kept {w['room_kept150']:.3f}, median move {w['move_median']:.2f}" + (f"; failed clause(s): {miss}" if miss else "")
                     + f". Controls: shuffled fails {tf(r['control_fails'])}; native-aligned fails stability {tf(r['native_aligned_fails_stability'])}; untouched A map fails {tf(r['a_map_fails'])}.")
    lines.append(f"- Controls fail the rule in every configuration: {tf(rule['controls_all_fail'])}; native-aligned fails stability in every configuration: {tf(rule['native_aligned_all_fail_stability'])}.")
    e = next((v for k, v in rr.items() if "chain" in v), None)
    if e is not None:
        ch = e["chain"]
        lines.append("- **Measurement (e, not in the rule)** two swaps Jina → Qwen3 → Nomic, per Jina map seed: " + "; ".join(
            f"{a.split('@A')[1]}: ratio15 {v['ratio15']:.3f}, ratio100 {v['ratio100']:.3f}, room kept vs Jina {v['room_kept150_vs_A']:.3f}, "
            f"vs the Qwen3 step {v['room_kept150_vs_mid']:.3f}, median move vs Jina {v['move_median_vs_A']:.2f}, lines met {tf(v['meets_lines'])}"
            for a, v in ch["arms"].items()) + ".")
    return "\n".join(lines)


def _arm_row(arm, a, nat, seedA=None):
    b, A = a["B_truth"], a["A_truth"]
    r = [b[f"k{k}"]["mean"] / nat[f"k{k}"] for k in (15, 100, 400)]
    st = a.get("stability")
    cells = [f"`{arm}`", f"{b['k15']['mean']:.2f}", f"{b['k100']['mean']:.2f}", f"{b['k400']['mean']:.2f}", f"{r[0]:.3f} / {r[1]:.3f} / {r[2]:.3f}",
             f"{A['k15']['mean']:.2f}", f"{A['k100']['mean']:.2f}"]
    if st:
        cells += [f"{st['150']['room_kept']:.3f} / {st['2000']['room_kept']:.3f}", f"{st['150']['move_median_radii']:.2f} / {st['2000']['move_median_radii']:.2f}",
                  f"{st['150']['move_p90_radii']:.2f}", f"{st['150']['nn5_rooms_kept']:.3f} / {st['2000']['nn5_rooms_kept']:.3f}"]
    else:
        cells += ["— (own frame)"] + ["—"] * 3
    return "| " + " | ".join(cells) + " |"


def r1_tables() -> str:
    d = load("r1/r1_results.json")
    rr = d["rules"]
    out = [f"Settings hash `{d['settings_sha256'][:12]}…`. Map score = share of the true k nearest among the k nearest in 3D over the query rows; "
           "`B` = arriving encoder's truth, `A` = map encoder's truth; ratio = B score over the best of three native-B maps. "
           "Stability against map A at that seed (rooms: mass-weighted 3D k-means of A's fine-centroid positions): room kept, median and p90 move in room radii, "
           "share of each room's five nearest rooms kept. `@A42` = frozen map A built with seed 42."]
    bc = d.get("builder_check")
    if bc:
        out += ["", f"**Builder check** (round 1's Jina 1M map, seed 42, rebuilt with this round's builder): B15 {bc['rebuilt_B15']:.2f} rebuilt vs {bc['round1_B15']:.2f} round 1, "
                f"B100 {bc['rebuilt_B100']:.2f} vs {bc['round1_B100']:.2f}; coarse centroids max abs difference {bc['c_coarse_max_abs']:.2e}, coarse 3D positions {bc['w_coarse_max_abs']:.2e}. "
                "Seed 42 itself uses round 1's map, not the rebuild."]
    for n in [x for x in ("jina_onto_qwen3", "jina_onto_nomic", "qwen3_onto_jina", "nomic_onto_jina", "qwen3_onto_jina_all",
                          "bge_onto_minilm", "minilm_onto_bge", "nomic_onto_minilm", "jina_onto_minilm", "minilm_onto_nomic", "minilm_onto_jina") if x in d]:
        res, r = d[n], rr[n]
        nat = r["native_denominator"]
        info = "; ".join(f"A{s}: {v['k_fine']:,} fine, {v['keep_fine_info']['centroids_kept']:,} with members, median members {v['keep_fine_info']['members_median']:.0f}"
                         for s, v in res["per_seed"].items())
        out += ["", f"#### ({CONFIG_OF[n]}) `{n}` (A = `{res['A']}`, B = `{res['B']}`; {res['data']}: {res['n_ref']:,} reference rows, {res['n_query']:,} queries; {info})", "",
                "| Arm | B15 | B100 | B400 | ratio 15 / 100 / 400 | A15 | A100 | Room kept (150 / 2,000) | Median move, radii (150 / 2,000) | p90 move (150) | 5-NN rooms kept (150 / 2,000) |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        arms = res["arms"]
        keys = [k for k in arms if k.startswith("native-s")] + [k for k in arms if k.startswith("A-map")] + \
               [k for k in arms if k.startswith("keep-fine")] + [k for k in arms if k.startswith("ctrl-")] + [k for k in arms if k.startswith("native-aligned")]
        out += [_arm_row(k, arms[k], nat) for k in keys]
        out += ["", "Rule per frozen-map seed: " + "; ".join(
            f"A{s}: ratio15 {p['ratio15']:.3f} ({ok(p['clauses']['ratio15'])}), ratio100 {p['ratio100']:.3f} ({ok(p['clauses']['ratio100'])}), "
            f"room kept {p['room_kept150']:.3f} ({ok(p['clauses']['room_kept'])}), move {p['move_median']:.2f} ({ok(p['clauses']['move'])})"
            for s, p in r["per_seed"].items()) + "."]
    e = next((k for k in d if isinstance(d[k], dict) and "chain" in d[k]), None)
    if e and "chain" in rr.get(e, {}):
        ch, rc = d[e]["chain"], rr[e]["chain"]
        out += ["", f"#### (e) two successive swaps Jina → Qwen3 → Nomic (measurement; C = Nomic, denominators = best Nomic native map: B15 {rc['native_C_denominator']['k15']:.2f}, B100 {rc['native_C_denominator']['k100']:.2f})", "",
                "| Jina map seed | C15 | C100 | C400 | ratio 15 / 100 | Room kept vs Jina (150 / 2,000) | Median move vs Jina (150) | Room kept vs Qwen3 step (150 / 2,000) | rows whose nearest centroid changed at step 2 | lines met |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for a, v in ch["arms"].items():
            c = rc["arms"][a]
            out.append(f"| {a.split('@A')[1]} | {v['C_truth']['k15']['mean']:.2f} | {v['C_truth']['k100']['mean']:.2f} | {v['C_truth']['k400']['mean']:.2f} | {c['ratio15']:.3f} / {c['ratio100']:.3f} | "
                       f"{v['stability_vs_A']['150']['room_kept']:.3f} / {v['stability_vs_A']['2000']['room_kept']:.3f} | {v['stability_vs_A']['150']['move_median_radii']:.2f} | "
                       f"{v['stability_vs_mid']['150']['room_kept']:.3f} / {v['stability_vs_mid']['2000']['room_kept']:.3f} | {v['membership_changed_share']:.3f} | {tf(c['meets_lines'])} |")
        if "nomic_onto_jina" in rr:
            single = rr["nomic_onto_jina"]["per_seed"]
            out += ["", "Beside it, the single swap Jina → Nomic on the same Jina maps (config b): " + "; ".join(
                f"A{s}: ratio15 {p['ratio15']:.3f}, ratio100 {p['ratio100']:.3f}, room kept {p['room_kept150']:.3f}, move {p['move_median']:.2f}" for s, p in single.items()) + "."]
    cc = R5 / "r1" / "coords" / "coords_check.json"
    if cc.exists():
        c = load("r1/coords/coords_check.json")
        out += ["", f"**Reproduction and saved coordinates.** `keep-fine` re-run for every configuration and map seed ({len(c['pairs'])} runs) to save its coordinates (`r1/coords/`): "
                f"largest difference to the scores above {c.get('max_abs_diff_pts', float('nan')):.2e} points (B15, B100, rows kept x 100)."]
        cp = R5 / "r1" / "coords" / "check_cpu.json"
        if cp.exists():
            k = load("r1/coords/check_cpu.json")
            out.append("Separately written CPU check from the saved coordinates (sklearn exact 3D neighbours and Python sets for B15; NumPy nearest room centre, before and after, for rows kept): "
                       + "; ".join(f"`{n}`: B15 {v['B15_cpu']:.2f} vs {v['B15_r1']:.2f}, rows kept {v['room_kept_cpu']:.4f} vs {v['room_kept_r1']:.4f}" for n, v in k.items()
                                   if not n.startswith("settings") and isinstance(v, dict) and "B15_cpu" in v) + ".")
    emb = R5 / "fw120" / "embed_results.json"
    if emb.exists():
        out += ["", embed_checks()]
    return "\n".join(out)


def embed_checks() -> str:
    d = load("fw120/embed_results.json")
    pr = d["minilm_alignment_proof"]
    s = d["selection"]
    lines = [f"**Inputs for d (generated from `embed_results.json`).** Rows: shards {s['shards']} of FineWeb-Edu 120-token chunks ({', '.join(f'{x:,}' for x in s['shard_rows'])} rows; saved MiniLM row counts equal the chunk files'), "
             f"seeded disjoint roles: {s['n_ref']:,} reference, {s['n_query']:,} query, {s['n_anchor']:,} anchor.",
             f"- MiniLM row-for-row proof: {pr['rows_checked']:,} rows (head and tail of every shard, random selected rows) re-embedded; cosine to the saved vector at the same row: min {pr['cos_min']:.6f}, median {pr['cos_median']:.6f} (line {pr['line']}); passed {tf(pr['passed'])}. "
             f"Control (saved vector one row later): median {pr['control_next_row_cos_median']:.3f}, share at the line {pr['control_next_row_share_meeting_line']:.4f}; the check fails on it {tf(pr['control_fails'])}."]
    for e, c in d.get("contracts", {}).items():
        if not c.get("checked", True):
            lines.append(f"- {e}: {c['reason']}.")
        elif e == "jina":
            lines.append(f"- jina: round 1's FineWeb-500 contract min cos {c['fw500_contract']['min_cos']:.6f} over {c['fw500_contract']['rows_checked']} rows; against {c['against']}: min {c['cos_min']:.6f}, median {c['cos_median']:.6f}; passed {tf(c['passed'])}.")
        else:
            lines.append(f"- {e}: against {c['against']}: min {c['cos_min']:.6f}, median {c['cos_median']:.6f} over {c['rows']} rows; passed {tf(c['passed'])}.")
    for e, v in d.get("embedded", {}).items():
        lines.append(f"- {e}: {v['rows']:,} rows in {v['seconds']:.0f} s ({v['rows_per_s']:.0f} rows/s, batch {v['batch_size']}).")
    if d.get("skipped"):
        lines.append("- Skipped: " + ", ".join(f"{k} ({v})" for k, v in d["skipped"].items()))
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------ R2
def r2_table() -> str:
    d = load("r2/r2_results.json")
    out = [f"Settings hash `{d['settings_sha256'][:12]}…`. One row per directed pair; the four numbers need no map and are symmetric in the two encoders. "
           "nbr15 / nbr1% = mean share of a query's true 15 (or 1%-of-pool) nearest reference rows shared by the two encoders; AMI ratio = round 1 P2's ratio at K = 32,768; CKA = linear CKA on 100,000 reference rows. "
           "Outcome = `keep-fine`, worst frozen-map seed (vision pairs: round 3's single map).", "",
           "| Pair (A = map, B = arriving) | Rows | nbr15 | nbr1% | AMI ratio | CKA | ratio 15 / 100 | rows kept (150) | median move | keep-fine | Source |",
           "| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | :---: | --- |"]
    for r in sorted(d["table"], key=lambda r: -r["nbr15"]):
        o = r["outcome"]
        out.append(f"| `{r['name']}` | {r['kind']} | {r['nbr15']:.3f} | {r['nbr1pct']:.3f} | {r['ami_ratio']:.3f} | {r['cka']:.3f} | {o['ratio15']:.3f} / {o['ratio100']:.3f} | "
                   f"{o['room_kept150']:.3f} | {o['move_median']:.2f} | {'pass' if o['meets'] else 'MISS'} | {o['source']} |")
    out += ["", "| Number | passes (n) | misses (n) | range among passes | range among misses | separates? | gap |", "| --- | ---: | ---: | --- | --- | :---: | ---: |"]
    for m, s in d["separation"].items():
        if s.get("separates") is None:
            out.append(f"| {m} | {s['n_pass']} | {s['n_miss']} | — | — | — | — |")
        else:
            out.append(f"| {m} | {s['n_pass']} | {s['n_miss']} | {s['min_pass']:.3f}–{s['max_pass']:.3f} | {s['min_miss']:.3f}–{s['max_miss']:.3f} | "
                       f"{'yes (' + s['direction'] + ')' if s['separates'] else 'no'} | {s['gap']:+.3f} |")
    asym = set(d["asymmetric_pairs"])
    rest = [r for r in d["table"] if f"{r['A']}|{r['B']}@{r['kind']}" not in asym and f"{r['B']}|{r['A']}@{r['kind']}" not in asym]
    if asym and rest:
        out += ["", f"Post-hoc description, not a rule: the same separation with the pair(s) that pass one way and miss the other left out ({len(rest)} directed pairs remain):", "",
                "| Number | range among passes | range among misses | separates? | gap |", "| --- | --- | --- | :---: | ---: |"]
        for m in ("nbr15", "nbr1pct", "ami_ratio", "cka"):
            P = [r[m] for r in rest if r["outcome"]["meets"]]; M = [r[m] for r in rest if not r["outcome"]["meets"]]
            if P and M:
                g = max(min(P) - max(M), min(M) - max(P))
                out.append(f"| {m} | {min(P):.3f}–{max(P):.3f} | {min(M):.3f}–{max(M):.3f} | {'yes' if g > 0 else 'no'} | {g:+.3f} |")
    out += ["", "Pairs that pass one way and miss the other (no symmetric number can separate them): "
            + (", ".join(f"`{x}`" for x in d["asymmetric_pairs"]) if d["asymmetric_pairs"] else "none") + ".",
            "AMI E[MI] methods used: " + ", ".join(sorted({m for p in d["pairs"].values() for m in p["ami_methods"]})) + "; same-encoder AMI per pair: "
            + "; ".join(f"{k}: {p['ami_same_A']:.3f} / {p['ami_same_B']:.3f}" for k, p in d["pairs"].items()) + "."]
    return "\n".join(out)


def r2_summary() -> str:
    d = load("r2/r2_results.json")
    sep = d["separation"]
    n = len(d["table"]); npass = sum(r["outcome"]["meets"] for r in d["table"])
    good = [m for m, s in sep.items() if s.get("separates")]
    lines = [f"**Measurement R2 (generated).** {n} directed pairs, {npass} pass and {n - npass} miss `keep-fine`'s rule. "
             + (f"Numbers that separate passes from misses with a gap on these pairs: {', '.join(f'{m} (gap {sep[m]['gap']:+.3f}, {sep[m]['direction']})' for m in good)}." if good
                else "No single number separates passes from misses on these pairs.")
             + " With this few pairs this is a description of these pairs, not a fitted threshold."]
    for m, s in sep.items():
        if s.get("separates") is not None:
            lines.append(f"- {m}: passes {s['min_pass']:.3f}–{s['max_pass']:.3f}, misses {s['min_miss']:.3f}–{s['max_miss']:.3f}; {'separates' if s['separates'] else 'overlaps'} (gap {s['gap']:+.3f}).")
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------ K1
def k1_summary() -> str:
    d = load("k1/k1_results.json")
    r = d["rule_k1"]; L = d["settings_used"]["r5"]["k1"]["lines"]
    lines = [f"**Decision test K1 (generated): {'MET' if r['met'] else 'MISSED'}.** `{r['primary']}` (pre-registered primary) minus `translate-place`, "
             "right room or its five nearest, full held-out captions, line +2.0 points with the paired-bootstrap interval clear of zero, both room levels, every translator seed:"]
    for s, v in r["per_seed"].items():
        lines.append(f"- seed {s}: 150 rooms {v['e150']['diff']:+.2f} [{v['e150']['lo']:+.2f}, {v['e150']['hi']:+.2f}] ({ok(v['e150']['meets'])}); "
                     f"2,049 rooms {v['l2']['diff']:+.2f} [{v['l2']['lo']:+.2f}, {v['l2']['hi']:+.2f}] ({ok(v['l2']['meets'])}).")
    cs = r["control_shuffled"]; br = r["baseline_translate_retrieve"]
    lines.append(f"- Controls: shuffled caption-to-image pairs fail the rule {tf(r['control_shuffled_fails'])} (diff at 150 rooms {min(v['e150']['diff'] for v in cs.values()):+.2f} worst); "
                 f"the rule fails on round 3's `translate-retrieve` as candidate {tf(r['baseline_translate_retrieve_fails'])} "
                 f"(150 rooms {', '.join(f'{v['e150']['diff']:+.2f}' for v in br.values())}; 2,049 rooms {', '.join(f'{v['l2']['diff']:+.2f}' for v in br.values())}).")
    ov = r["other_variants"]
    lines.append("- Other variants (measurements, not the decision): " + "; ".join(
        f"`{k}` worst seed 150 {min(v[s]['e150']['diff'] for s in v):+.2f} / 2,049 {min(v[s]['l2']['diff'] for s in v):+.2f}" for k, v in ov.items()) + ".")
    ln = d["lines"]
    top = ln["highest_single_by_e150_six"]; t = ln["per_arm"][top]; cw = ln["combo_worst_seed"]
    lines.append(f"- **Lines (measurement).** Highest single method by six-room share at 150 rooms: `{top}`: six-room {t['e150_six']:.2f} / {t['l2_six']:.2f} "
                 f"(V1 lines {L['v1_e150_six']:.0f} / {L['v1_l2_six']:.0f}: {'met' if t['v1_met'] else 'missed'}); top three {t['e150_top3']:.2f} / {t['l2_top3']:.2f} "
                 f"(Q2 lines {L['q2_e150_top3']:.0f} / {L['q2_l2_top3']:.0f}: {'met' if t['q2_met'] else 'missed'}).")
    lines.append(f"- Capped combination (worst translator seed): top three {cw['e150_top3']:.2f} / {cw['l2_top3']:.2f} (Q2 lines: {'met' if ln['combo_q2_met_worst_seed'] else 'missed'}); "
                 f"first room's six-room share {cw['e150_six']:.2f} / {cw['l2_six']:.2f} (V1 lines: {'met' if ln['combo_v1_met_worst_seed_first_room'] else 'missed'}); "
                 f"any of the three rooms in the six-room set {cw['e150_list_in_six']:.2f} / {cw['l2_list_in_six']:.2f} (against V1's lines, a looser list measure: {'met' if ln['combo_v1_met_worst_seed_list_in_six'] else 'missed'}).")
    return "\n".join(lines)


def k1_tables() -> str:
    d = load("k1/k1_results.json")
    A = d["arms"]
    out = [f"Settings hash `{d['settings_sha256'][:12]}…`. {d['n_heldout']:,} held-out captions (images on the map, pairs never in any pool); pools: "
           + ", ".join(f"{k} {v:,} captions" for k, v in d["pools"].items())
           + ". Shares in % with 1,000-resample bootstrap CI. Six = landing room (caption-knn and lists: the first room) is the image's room or one of its five nearest; "
           "top-1 / top-3 = the room is first / in the first three. Room names: target = the map room holding most of the named room's rows."]
    for kind, title in (("full", "Full held-out captions"), ("w10", "10-word prefixes"), ("w5", "5-word prefixes"), ("names", "Room names (1,805)")):
        keys = [k for k in A if k.endswith(f"|{kind}")]
        if not keys:
            continue
        out += ["", f"#### {title}", "", "| Arm | 150: six | 150: top-1 | 150: top-3 | 2,049: six | 2,049: top-1 | 2,049: top-3 |", "| --- | --- | --- | --- | --- | --- | --- |"]
        order = sorted(keys, key=lambda k: (k.startswith("ctrl"), not k.startswith("caption-knn"), k))
        for k in order:
            a = A[k]
            g = lambda m: ci(a[m]) if m in a else "—"
            out.append(f"| `{k.split('|')[0]}` | {g('e150_six')} | {g('e150_top1')} | {g('e150_top3')} | {g('l2_six')} | {g('l2_top1')} | {g('l2_top3')} |")
    ch = d["checks"]
    out += ["", "**Checks.** Round 4's top-three vote lists recomputed from its saved 50 nearest rows reproduce its per-query hits (max abs difference "
            + ", ".join(f"{v:.1f}" for k, v in ch.items() if k.startswith("q2_")) + "). "
            + (f"Round 3's per-query `translate-place-s42` six-room share at 150 rooms read here {ch['translate-place-s42_e150_six_vs_v1_results'][0]:.2f} vs its results file {ch['translate-place-s42_e150_six_vs_v1_results'][1]:.2f}."
               if ch.get("translate-place-s42_e150_six_vs_v1_results", [None, None])[1] is not None else "")]
    return "\n".join(out)


# ------------------------------------------------------------------------------------------ report
def resources() -> str:
    r = json.loads((R5 / "resources.json").read_text())
    L = r["limits"]
    rows = [("GPU stage-hours (lease wall time)", f"{r['gpu_stage_h']:.3f} h", f"{L['gpu_h']} h"),
            ("CPU core-hours (systemd units, journal 'Consumed ... CPU time'; interactive helpers not counted)", f"{r['cpu_core_h']:.3f} h", f"{L['cpu_core_h']} h"),
            ("Peak VRAM, in-process torch (subprocess workers not counted)", f"{r['peak_vram_gib']:.2f} GiB", f"{L['vram_gib']} GiB"),
            ("Round-5 directory", f"{r['r5_dir_gib']:.3f} GiB", f"{L['disk_gib']} GiB"),
            ("/data2 free", f"{r['data2_free_gib']:.0f} GiB", f">= {L['data2_min_free_gib']:.0f} GiB"),
            ("/data free", f"{r['data_free_gib']:.0f} GiB", f">= {L['data_min_free_gib']:.0f} GiB"),
            ("Wall clock (from the round-5 start)", f"{r['wall_h']:.2f} h", f"{L['wall_h']} h"),
            ("Kernel alert lines (nvidia_uvm / soft lockup / general protection)", f"{len(r['kernel_alert_lines'])}", "0")]
    out = [f"Measured {r['measured_utc']}.", "", "| Resource | Used | Limit |", "| --- | ---: | ---: |"] + [f"| {a} | {b} | {c} |" for a, b, c in rows]
    out += ["", "CPU by unit: " + ", ".join(f"`{k}` {v:.3f} h" for k, v in r["cpu_core_h_by_unit"].items()) + "."]
    return "\n".join(out)


def report_decisions() -> str:
    rows = []
    if (R5 / "r1" / "r1_results.json").exists():
        d = load("r1/r1_results.json"); rr = d["rules"]; rule = d["rule_r1"]
        rows.append((rule["met"], f"| R1 (keep-fine is a recipe for text encoders) | {'MET' if rule['met'] else 'MISSED'} | a, b, c all meet {tf(rule['abc_all_meet'])}; d {rule['d_passes']} of {rule['d_tested']} (line {rule['d_min_pairs']}) | controls fail {tf(rule['controls_all_fail'])}; native-aligned fails stability {tf(rule['native_aligned_all_fail_stability'])} |"))
        for n in sorted([n for n in rr if n in CONFIG_OF], key=lambda n: (rr[n]["meets"], CONFIG_OF[n])):
            r = rr[n]; w = r["worst"]
            rows.append((r["meets"], f"| R1 ({CONFIG_OF[n]}) `{n}` | {'MET' if r['meets'] else 'MISSED'} | ratio15 {w['ratio15']:.3f}, ratio100 {w['ratio100']:.3f}, room kept {w['room_kept150']:.3f}, median move {w['move_median']:.2f}"
                         + (f" (missed: {', '.join(CLAUSE_NAME[c] for c in r['missed_clauses'])})" if r["missed_clauses"] else "") + f" | shuffled fails {tf(r['control_fails'])}; native-aligned fails stability {tf(r['native_aligned_fails_stability'])} |"))
    if (R5 / "k1" / "k1_results.json").exists():
        d = load("k1/k1_results.json"); r = d["rule_k1"]
        worst150 = min(v["e150"]["diff"] for v in r["per_seed"].values()); worstl2 = min(v["l2"]["diff"] for v in r["per_seed"].values())
        rows.append((r["met"], f"| K1 (caption-knn replaces the translator) | {'MET' if r['met'] else 'MISSED'} | worst seed: " + f"150 rooms {worst150:+.2f}, 2,049 rooms {worstl2:+.2f} points (line +2.0, CI clear of zero) | shuffled pairs fail {tf(r['control_shuffled_fails'])}; translate-retrieve as candidate fails {tf(r['baseline_translate_retrieve_fails'])} |"))
    rows.sort(key=lambda x: x[0])
    return "\n".join(["| Rule | Outcome | Key numbers (worst seed) | Controls / baseline |", "| --- | --- | --- | --- |"] + [r for _, r in rows])


def recipes() -> str:
    d = load("r1/r1_results.json"); rr = d["rules"]; rule = d["rule_r1"]
    k = load("k1/k1_results.json"); r2 = load("r2/r2_results.json")
    w = lambda n: rr[n]["worst"]
    met = [n for n in rr if n in CONFIG_OF and rr[n]["meets"]]
    miss = [n for n in rr if n in CONFIG_OF and not rr[n]["meets"]]
    rng = lambda names, key, lo=True: (min if lo else max)(w(n)[key] for n in names)
    e = next((v for v in rr.values() if "chain" in v), None)
    out = ["**(b) Replacing a text encoder under an existing map: a result on the 500-token text pairs, not a general recipe (rule R1 missed).**",
           "Steps unchanged from round 4: re-embed every row with the new encoder; keep each fine centroid's members and 3D position, set its vector to the normalised mean of its members' new vectors, drop empty centroids; place every row by the map's own rule; do not refit or keep only coarser levels.",
           f"What changed in round 5: on FineWeb-Edu 500-token text it held in the other direction (Jina onto the Qwen3 and Nomic maps), on frozen maps of three seeds, on {d['qwen3_onto_jina_all']['n_ref']:,} rows, and twice in a row; worst seed over those configurations ratio15 {rng([n for n in met if CONFIG_OF[n] in 'abc'], 'ratio15'):.3f}, ratio100 {rng([n for n in met if CONFIG_OF[n] in 'abc'], 'ratio100'):.3f}, rows kept {rng([n for n in met if CONFIG_OF[n] in 'abc'], 'room_kept150'):.3f}"
           + (f"; two swaps in a row: rows kept against the original layout {min(v['room_kept150_vs_A'] for v in e['chain']['arms'].values()):.3f}" if e else "") + ". "
           f"On 120-token chunks with MiniLM, bge-small, Nomic and Jina it met the rule for {rule['d_passes']} of {rule['d_tested']} directed pairs (line {rule['d_min_pairs']}): quality stays near native "
           f"(worst ratio15 among the misses {rng(miss, 'ratio15'):.3f}) but rows kept in their 150-room room fall to {rng(miss, 'room_kept150'):.3f}–{rng(miss, 'room_kept150', lo=False):.3f} (line 0.80). "
           "Use it for the tested 500-token pairs; for other chunk lengths or encoders, measure rows kept on a sample before relying on it. "
           f"R2 found no single cheap number that predicts the outcome on all {len(r2['table'])} pairs tried.",
           ""]
    ln = k["lines"]; cw = ln["combo_worst_seed"]; rk = k["rule_k1"]
    tp = min(k["arms"][f"translate-place-s{s}|full"]["e150_six"]["mean"] for s in SEEDS)
    tpl = min(k["arms"][f"translate-place-s{s}|full"]["l2_six"]["mean"] for s in SEEDS)
    ck = k["arms"][f"{rk['primary']}|full"]
    out += ["**(d) Putting typed text on an image map: unchanged route, nearest captions are not a replacement (rule K1 missed).**",
            "Steps unchanged from round 4 (translator from caption to image vectors, placed by the map's own rule, a short list of rooms by the 50 nearest map rows' votes).",
            f"What changed in round 5: answering a query with its nearest captions' images instead (no translator) lands in the right room or its five nearest {ck['e150_six']['mean']:.2f}% at 150 rooms and {ck['l2_six']['mean']:.2f}% at 2,049, "
            f"below `translate-place`'s worst seed ({tp:.2f}% / {tpl:.2f}%). A three-room list alternating the two methods holds the image's room {cw['e150_top3']:.2f}% / {cw['l2_top3']:.2f}% (worst translator seed; round 4's lines 85 / 65), "
            "above either list alone. The combination needs captions of a spread of the map's images at query time; the translator does not."]
    return "\n".join(out)


def log_basemap() -> str:
    d = load("r1/r1_results.json"); rr = d["rules"]; rule = d["rule_r1"]
    k = load("k1/k1_results.json"); rk = k["rule_k1"]; r2 = load("r2/r2_results.json")
    miss = [n for n in rr if n in CONFIG_OF and not rr[n]["meets"]]
    abc = [n for n in rr if n in CONFIG_OF and CONFIG_OF[n] in "abc"]
    e = next((v for v in rr.values() if "chain" in v), None)
    lines = [f"- **Misses:** R1 — `keep-fine` meets U3 in a, b, c ({len(abc)} configurations, three map seeds each) but only {rule['d_passes']} of {rule['d_tested']} directed pairs on 120-token chunks (line {rule['d_min_pairs']}); "
             + "; ".join(f"`{n}` rows kept {rr[n]['worst']['room_kept150']:.3f}" for n in miss) + " (line 0.80; quality ratios stay near native).",
             f"- K1 — nearest-caption lookup minus translate-place, six-room share, worst seed: {min(v['e150']['diff'] for v in rk['per_seed'].values()):+.2f} pts at 150 rooms, {min(v['l2']['diff'] for v in rk['per_seed'].values()):+.2f} at 2,049 (line +2.0); capped combination top-3 {k['lines']['combo_worst_seed']['e150_top3']:.2f} / {k['lines']['combo_worst_seed']['l2_top3']:.2f} (Q2 lines 85 / 65).",
             f"- R2 — no single cheap number (nbr15, nbr1%, AMI ratio, CKA) separates passes from misses over {len(r2['table'])} directed pairs; the asymmetric pair " + ", ".join(f"`{x}`" for x in r2["asymmetric_pairs"]) + " passes one way only.",
             f"- **Met:** a, b, c worst seed ratio15 {min(rr[n]['worst']['ratio15'] for n in abc):.3f}, ratio100 {min(rr[n]['worst']['ratio100'] for n in abc):.3f}, rows kept {min(rr[n]['worst']['room_kept150'] for n in abc):.3f}"
             + (f"; e (two swaps, measurement) rows kept vs the original Jina layout {min(v['room_kept150_vs_A'] for v in e['chain']['arms'].values()):.3f}." if e else ".")]
    return "\n".join(lines)


def log_embed() -> str:
    d = load("fw120/embed_results.json"); pr = d["minilm_alignment_proof"]; s = d["selection"]
    lines = [f"- Saved `all-MiniLM-L6-v2` 120-token embeddings (raw float32, no header) line up row for row with `/data/chunks/fineweb-edu-sample-10BT-chunked-120` on shards {s['shards']}: {pr['rows_checked']} re-embedded rows, min cosine {pr['cos_min']:.6f}; the next-row control has median {pr['control_next_row_cos_median']:.3f}. Shard 37's saved file is not a whole number of rows (never used).",
             "- " + "; ".join(f"{e}: {v['rows']:,} rows in {v['seconds']:.0f} s ({v['rows_per_s']:.0f} rows/s, batch {v['batch_size']})" for e, v in d["embedded"].items()) + " on the 5090 (fp16 storage).",
             "- Contracts: " + "; ".join(f"{e} min cos {c['cos_min']:.6f}" for e, c in d["contracts"].items() if c.get("checked", True)) + "; bge-small has no saved vectors to check against."]
    return "\n".join(lines)


SECTIONS = {"R1_SUMMARY": r1_summary, "R1_TABLES": r1_tables, "R2_SUMMARY": r2_summary, "R2_TABLE": r2_table,
            "K1_SUMMARY": k1_summary, "K1_TABLES": k1_tables, "RESOURCES": resources, "REPORT_DECISIONS": report_decisions, "RECIPES": recipes, "LOG_BASEMAP": log_basemap, "LOG_EMBED": log_embed}


def replace_block(page: Path, name: str, body: str) -> None:
    txt = page.read_text()
    b, e = f"<!-- BEGIN R5_TABLES {name} -->", f"<!-- END R5_TABLES {name} -->"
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
        if s not in SECTIONS:
            raise SystemExit(f"unknown section {s}")
        replace_block(Path(a.page), s, SECTIONS[s]())
        print(f"filled {s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
