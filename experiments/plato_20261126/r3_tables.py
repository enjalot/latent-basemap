"""Generate every table and every number on the round-3 pages from result JSON files.

  python r3_tables.py --page PATH --section NAME [--section NAME ...]
replaces the block between <!-- BEGIN R3_TABLES NAME --> and <!-- END R3_TABLES NAME -->.
Each result JSON is verified against the round-3 freeze it ran under (hash + settings_used); a
mismatch is a hard stop.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.plato_20261126 import r3_common as R  # noqa: E402
from experiments.plato_20261126.plato_settings import verify_result_settings  # noqa: E402

R3 = R.R3_ROOT
SEEDS = ["42", "43", "44"]


def load(rel: str) -> dict[str, Any]:
    d = json.loads((R3 / rel).read_text())
    sha = d["settings_sha256"]
    verify_result_settings(d, R.load_settings_by_sha(sha), sha, context=rel)
    return d


def load_r2(rel: str) -> dict[str, Any]:
    from experiments.plato_20261126 import r2_common as C2
    d = json.loads((C2.R2_ROOT / rel).read_text())
    verify_result_settings(d, C2.load_settings_by_sha(d["settings_sha256"]), d["settings_sha256"], context="r2:" + rel)
    return d


def yn(b) -> str:
    return "`MET`" if b else "`MISSED`"


def ci(c: dict) -> str:
    return f"{c['mean']:.2f} [{c['ci_low']:.2f}, {c['ci_high']:.2f}]"


def seedagg(vals: list[float], nd=2) -> str:
    return f"{np.mean(vals):.{nd}f} ({min(vals):.{nd}f}–{max(vals):.{nd}f})"


MEAS = [("e150_room", "150-room: in room"), ("e150_six", "150-room: six-room"), ("l2_room", "2,049-room: in room"), ("l2_six", "2,049-room: six-room")]


# ------------------------------------------------------------------------------------------ V1
def v1_summary() -> str:
    d = load("v1/v1_results.json")
    r1, r2 = d["rule_v1"], d["rule_v2"]
    out = ["**Decision tests (generated). Misses first.**", ""]
    items = []
    txt1 = (f"Rule V1 (translate-place six-room share >= {r1['line_l2_six_pts']:.0f}% at the 2,049-room level and >= {r1['line_e150_six_pts']:.0f}% at the 150-room level, every seed): "
            + "; ".join(f"seed {s}: 2,049-room {v['l2_six']:.2f}%, 150-room {v['e150_six']:.2f}%" for s, v in r1["per_seed"].items()))
    txt2 = (f"Rule V2 (translate-place within {r2['max_gap_pts']:.0f} points of translate-retrieve on the full gallery, all four measures, every seed): worst difference "
            + f"{min(m['diff'] for v in r2['per_seed'].values() for m in v['measures'].values()):+.2f} points")
    for met, t in ((r1["met"], txt1), (r2["met"], txt2)):
        items.append((met, t))
    for met, t in sorted(items, key=lambda x: x[0]):
        out.append(f"- **{'MET' if met else 'MISSED'}** — {t}.")
    out.append(f"- Controls: V1 met by shuffled-pair translator `{r1['controls']['ctrl-shuffled-translator']}`, random held-out image `{r1['controls']['ctrl-random-image']}`; "
               f"baseline (ridge-place) meets V1 `{r1['baseline_ridge_meets']}`; oracle meets V1 `{r1['oracle_meets']}`. "
               f"V2 met (against translate-retrieve seed 42) by shuffled translator `{r2['controls_meet_vs_retrieve_s42']['ctrl-shuffled-translator']}`, by ridge-place `{r2['controls_meet_vs_retrieve_s42']['ridge-place']}`.")
    st = d.get("stalls") or []
    out.append(f"- Translator stalls (best checkpoint = step 0): {len(st)}.")
    return "\n".join(out)


def v1_tables() -> str:
    d = load("v1/v1_results.json")
    A = d["arms"]
    out = [f"Settings hash `{d['settings_sha256'][:12]}…`. {d['n_heldout']:,} held-out captions (images on the map, pairs never trained on). Shares in % with 1,000-resample caption bootstrap CI; translator rows are seed means (seed range). "
           "A placed point's room is the room of its nearest map row in the map's 3D frame; retrieve arms take the majority room of their 15 nearest gallery rows. "
           "Distance = landing point to the caption's own image on the map, in radii of the image's room (median / 90th percentile).", "",
           "| Arm | " + " | ".join(m[1] for m in MEAS) + " | Dist 150 (med / p90) | Dist 2,049 (med / p90) |",
           "| --- | " + " | ".join("---" for _ in MEAS) + " | --- | --- |"]

    def row(label, keys):
        cells = []
        for m, _ in MEAS:
            if len(keys) == 1:
                cells.append(ci(A[keys[0]][m]))
            else:
                cells.append(seedagg([A[k][m]["mean"] for k in keys]))
        dist = []
        for lv in ("e150", "l2"):
            med = [A[k][f"{lv}_dist_radii"]["median"] for k in keys]; p90 = [A[k][f"{lv}_dist_radii"]["p90"] for k in keys]
            dist.append(f"{np.mean(med):.2f} / {np.mean(p90):.2f}")
        out.append(f"| {label} | " + " | ".join(cells) + " | " + " | ".join(dist) + " |")

    row("`oracle` (image's own vector placed)", ["oracle"])
    row("`translate-place`", [f"translate-place-s{s}" for s in SEEDS])
    row("`translate-retrieve` (full gallery)", [f"translate-retrieve-s{s}" for s in SEEDS])
    row("`ridge-place` (baseline)", ["ridge-place"])
    row("`ctrl-shuffled-translator`", ["ctrl-shuffled-translator"])
    row("`ctrl-random-image`", ["ctrl-random-image"])
    m = A["oracle"]
    out.append("| mass of the true room / six-room set (% of map rows, mean over captions) | "
               f"{m['e150_mass_room']['mean']:.2f} | {m['e150_mass_six']['mean']:.2f} | {m['l2_mass_room']['mean']:.3f} | {m['l2_mass_six']['mean']:.3f} | — | — |")
    out += ["", "Restricted gallery (the held-out images only; SigLIP 2 has no vectors for the rest of the map). Reference point, no rule:", "",
            "| Arm | " + " | ".join(m[1] for m in MEAS) + " | Dist 150 (med / p90) | Dist 2,049 (med / p90) |",
            "| --- | " + " | ".join("---" for _ in MEAS) + " | --- | --- |"]
    row("`translate-retrieve` (restricted)", [f"translate-retrieve-restricted-s{s}" for s in SEEDS])
    row("`siglip-retrieve` (restricted)", ["siglip-retrieve-restricted"])
    out.append(f"\nSigLIP 2 caption→image top-1 is the caption's own image for {100 * d['siglip_match_top1']:.2f}% of held-out captions.")
    out += ["", "Room of a placed point by majority of its 15 nearest map rows instead of the nearest one (sensitivity, not the rule's reading):", "",
            "| Arm | " + " | ".join(m[1] for m in MEAS) + " |", "| --- | " + " | ".join("---" for _ in MEAS) + " |"]
    for label, keys in (("`oracle`", ["oracle@15"]), ("`translate-place`", [f"translate-place-s{s}@15" for s in SEEDS]), ("`ridge-place`", ["ridge-place@15"])):
        cells = [ci(A[keys[0]][m]) if len(keys) == 1 else seedagg([A[k][m]["mean"] for k in keys]) for m, _ in MEAS]
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    r2 = d["rule_v2"]
    out += ["", "**Rule V2** per seed: translate-place minus translate-retrieve (points, paired caption bootstrap CI):", "",
            "| Seed | " + " | ".join(m[1] for m in MEAS) + " | Meets |", "| --- | " + " | ".join("---" for _ in MEAS) + " | :---: |"]
    for s, v in r2["per_seed"].items():
        cells = [f"{v['measures'][m]['diff']:+.2f} [{v['measures'][m]['ci']['ci_low']:+.2f}, {v['measures'][m]['ci']['ci_high']:+.2f}]" for m, _ in MEAS]
        out.append(f"| {s} | " + " | ".join(cells) + f" | {yn(v['meets'])} |")
    cc = d["centroid_cos"]
    out += ["", "**How far off the image manifold the text lands** (cosine of the placed vector to its nearest of the map's 2^18 fine centroids):", "",
            "| Vectors | Median | 5th pct | 95th pct | Share below images' 5th pct | Median gap (image − caption) |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    o = cc["oracle_images"]
    out.append(f"| held-out images (native) | {o['median']:.3f} | {o['p05']:.3f} | {o['p95']:.3f} | — | — |")
    for key, label in [("translate-s42", "translated captions, seed 42"), ("translate-s43", "translated captions, seed 43"), ("translate-s44", "translated captions, seed 44"),
                       ("ridge", "ridge captions"), ("ctrl-shuffled", "shuffled-translator captions")]:
        c = cc[key]
        out.append(f"| {label} | {c['median']:.3f} | {c['p05']:.3f} | {c['p95']:.3f} | {100 * c['share_below_image_p05']:.2f}% | {c['median_gap_image_minus_caption']:+.3f} |")
    ch = d["checks"]
    amb = ch["ambient_opp15_vs_round2"]
    out += ["", "**Checks.** " + f"Cached held-out image vectors vs the map's own row vectors: max abs difference {d['cache_vs_map_max_abs']:.1e}. "
            + f"Oracle re-placement vs the map's stored positions: max abs difference {ch['oracle_max_abs_pos_diff']:.1e}; oracle lands on its own row for {100 * ch["oracle_share_exact_row"]:.2f}% of images (the rest on another row no farther away than that difference). "
            + "Retrained translators reproduce round 2's T5 ambient opposite-modality share at 15, N = 100K: "
            + "; ".join(f"seed {s} {100 * v['opp15_r3']:.2f}% vs {100 * v['opp15_r2_t5']:.2f}%" for s, v in amb.items()) + "."]
    tm = d["translator_meta"]
    out.append("Translator training: " + "; ".join(f"seed {s} val {100 * m['val0']:.2f} → {100 * m['val_best']:.2f} at step {m['best_step']} of {m['steps']} ({m['stopped']})" for s, m in tm.items())
               + f"; ridge alpha {d['ridge_alpha']}.")
    return "\n".join(out)


SECTIONS = {"V1_SUMMARY": v1_summary, "V1_TABLES": v1_tables}


# ------------------------------------------------------------------------------------------ V2
LENS = [("w3", "3 words"), ("w5", "5 words"), ("w10", "10 words"), ("w20", "20 words"), ("sent1", "first sentence"), ("full", "full caption")]


def v2_summary() -> str:
    d = load("v2/v2_results.json")
    r = d["rule_v3"]
    out = ["**Decision test (generated).**", "",
           f"- **{'MET' if r['met'] else 'MISSED'}** — Rule V3 (augmented translator, 5-word prefixes, six-room share at the 150-room level >= {r['line_pts']:.0f}%, every seed): "
           + ", ".join(f"seed {s} {v:.2f}%" for s, v in r["per_seed_aug_w5_e150_six"].items()) + ".",
           f"- Controls: shuffled-pair translator on 5-word prefixes meets V3 `{r['control_shuffled_meets']}`; the un-augmented translator (V1's) meets V3 `{r['baseline_base_translator_meets']}`.",
           f"- Translator stalls: augmented {len(d.get('aug_stalls') or [])}; pairs refits {sum(len(v['stalls']) for b in d['pairs'].values() for v in b['seeds'].values())}.",
           "- Room names and pairs scaling are measurements (no line)."]
    return "\n".join(out)


def v2_tables() -> str:
    d = load("v2/v2_results.json")
    L = d["lengths_scores"]
    out = [f"Settings hash `{d['settings_sha256'][:12]}…`. Held-out captions as in V1; shares in %, seed mean (seed range) over three translator seeds. "
           f"Qwen3 re-embedding contract on {d['checks']['qwen3_contract']['rows']} held-out captions vs round 1's cache: min cosine {d['checks']['qwen3_contract']['min_cos']:.4f}.", "",
           "| Text | Median words | Share = whole caption | Translator | " + " | ".join(m[1] for m in MEAS) + " | Dist 2,049 (median radii) |",
           "| --- | ---: | ---: | --- | " + " | ".join("---" for _ in MEAS) + " | ---: |"]
    for k, lab in LENS:
        li = d["lengths"][k]
        for t, tl in (("base", "V1's"), ("aug", "augmented")):
            keys = [f"{t}-s{s}-{k}" for s in SEEDS]
            cells = [seedagg([L[x][m]["mean"] for x in keys]) for m, _ in MEAS]
            dist = np.mean([L[x]["l2_dist_radii"]["median"] for x in keys])
            out.append(f"| {lab} | {li['median_words']:.0f} | {100 * li['share_whole_caption']:.1f}% | {tl} | " + " | ".join(cells) + f" | {dist:.2f} |")
    for k in ("w5", "full"):
        x = L[f"ctrl-shuffled-{k}"]
        out.append(f"| {dict(LENS)[k]} | — | — | shuffled-pair control | " + " | ".join(ci(x[m]) for m, _ in MEAS) + f" | {x['l2_dist_radii']['median']:.2f} |")
    am = d["aug"]
    out += ["", "Augmented translator training: " + "; ".join(f"seed {s} val {100 * m['val0']:.2f} → {100 * m['val_best']:.2f} at step {m['best_step']} of {m['steps']} ({m['stopped']})" for s, m in am.items()) + "."]
    # names
    N = d["names"]
    S = N["scores"]
    cols = [("world_room", "in its world room"), ("world_six", "world room or 5 nearest"), ("e150_room", "150-room: plurality room"), ("e150_six", "150-room: six-room"), ("l2_room", "2,049-room: plurality room"), ("l2_six", "2,049-room: six-room")]
    out += ["", f"**Room names** ({N['n_names']:,} named sub-containers of `world-monet-v1-e3dbal`; target = the named room's member rows, or the map room holding most of them (median share of members in that room: 150-room {100 * N['e150_plurality_share_median']:.1f}%, 2,049-room {100 * N['l2_plurality_share_median']:.1f}%)). Shares in % (name bootstrap CI or seed mean (range)):", "",
            "| Translator | " + " | ".join(c[1] for c in cols) + " |", "| --- | " + " | ".join("---" for _ in cols) + " |"]
    for t, tl in (("base", "V1's"), ("aug", "augmented")):
        keys = [f"{t}-s{s}" for s in SEEDS]
        out.append(f"| {tl} | " + " | ".join(seedagg([S[x][c]["mean"] for x in keys]) for c, _ in cols) + " |")
    for t, tl in (("base", "V1's"), ("aug", "augmented")):
        x = S[f"ctrl-shuffled-names-{t}-s42"]
        out.append(f"| control: names shuffled across rooms ({tl}, seed 42) | " + " | ".join(ci(x[c]) for c, _ in cols) + " |")
    out.append("| mass of the target (% of map rows, mean over names) | " + " | ".join(f"{N['mass'][c]:.3f}" for c, _ in cols) + " |")
    # pairs
    P = d["pairs"]
    out += ["", "**More pairs** (held-out = the first 10,000 test pairs; training rows nested prefixes of one random order of the rest, validation rows excluded). Seed mean (range):", "",
            "| Pairs | " + " | ".join(m[1] for m in MEAS) + " | Opp-modality share k15, N = 10K | image q / caption q | Best steps | Stopped |",
            "| ---: | " + " | ".join("---" for _ in MEAS) + " | --- | --- | --- | --- |"]
    for B, rec in P.items():
        sd = rec["seeds"]
        cells = [seedagg([sd[s]["scores"][m]["mean"] for s in SEEDS]) for m, _ in MEAS]
        opp = seedagg([100 * sd[s]["opp15_n10k"] for s in SEEDS])
        iq = np.mean([100 * sd[s]["opp15_img_q"] for s in SEEDS]); cq = np.mean([100 * sd[s]["opp15_cap_q"] for s in SEEDS])
        out.append(f"| {int(B):,} | " + " | ".join(cells) + f" | {opp} | {iq:.2f} / {cq:.2f} | " + ", ".join(str(sd[s]["meta"]["best_step"]) for s in SEEDS)
                   + " | " + ", ".join(sd[s]["meta"]["stopped"] for s in SEEDS) + " |")
    return "\n".join(out)


SECTIONS.update({"V2_SUMMARY": v2_summary, "V2_TABLES": v2_tables})


# ------------------------------------------------------------------------------------------ U3
U3_ORDER = ["qwen3_onto_jina", "nomic_onto_jina", "clip_onto_siglip2", "siglip2_onto_dino", "clip_onto_dino"]


def u3_summary() -> str:
    d = load("u3/u3_results.json")
    rr = d["rules"]
    out = ["**Decision test U3 per pair (generated). Misses first.**", ""]
    for p in sorted([p for p in U3_ORDER if p in rr], key=lambda p: rr[p]["met"]):
        r = rr[p]
        best = []
        for g, v in r["arms"].items():
            w = min(v["per_seed"].values(), key=lambda x: (x["meets"], min(x["ratio15"], x["ratio100"])))
            best.append(f"`{g}` ratio15 {w['ratio15']:.3f}, ratio100 {w['ratio100']:.3f}, room kept {w['room_kept150']:.3f}, median move {w['move_median']:.2f} radii"
                        + (" (worst seed)" if len(v["per_seed"]) > 1 else ""))
        out.append(f"- **{'MET' if r['met'] else 'MISSED'}** `{p}`" + (f" by {', '.join('`' + g + '`' for g in r['met_by'])}" if r["met"] else "") + ": " + "; ".join(best) + ".")
    ctrl = {p: rr[p]["control_fails_quality"] for p in U3_ORDER if p in rr}
    out.append(f"- Control (transfer with membership shuffled) fails the quality clause on every pair: `{all(ctrl.values())}` ({', '.join(f'{p}: `{v}`' for p, v in ctrl.items())}).")
    na = {p: (any(v["quality"] for v in rr[p]["native_aligned"].values()), any(v["stability"] for v in rr[p]["native_aligned"].values())) for p in U3_ORDER if p in rr}
    out.append("- `native-aligned` (any seed) passes quality / passes stability: " + ", ".join(f"{p}: `{q}` / `{s}`" for p, (q, s) in na.items()) + ".")
    return "\n".join(out)


def u3_tables() -> str:
    d = load("u3/u3_results.json")
    rr = d["rules"]
    out = [f"Settings hash `{d['settings_sha256'][:12]}…`. Map score = share of the true k nearest among the k nearest in 3D, 4,096 queries; `B` = arriving encoder's truth, `A` = old encoder's truth. "
           "Ratio = B-truth score over the best of the three native-B maps. Stability against map A: rooms are a mass-weighted 3D k-means of A's fine-centroid positions; "
           "room kept = share of reference rows still in their room; move = row displacement in radii of its room; 5-NN kept = share of each room's five nearest rooms kept. Refit rows: one row per seed.", ""]
    for p in [p for p in U3_ORDER if p in d and isinstance(d[p], dict) and "arms" in d[p]]:
        res = d[p]; A = res["arms"]; nat = rr[p]["native_denominator"]
        ti = res.get("transfer_info", {})
        out += [f"#### `{p}` (A = `{res['A']}`, B = `{res['B']}`; {res['n_ref']:,} rows, {res['k_fine']:,} fine centroids, {ti.get('centroids_with_members', 0):,} with members)", "",
                "| Arm | B15 | B100 | B400 | ratio 15 / 100 / 400 | A15 | A100 | Room kept (150 / 2,000) | Median move, radii (150 / 2,000) | p90 move (150) | 5-NN rooms kept (150 / 2,000) |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for arm, v in A.items():
            b = v["B_truth"]; a = v["A_truth"]
            rat = " / ".join(f"{b[k]['mean'] / nat[k]:.3f}" for k in ("k15", "k100", "k400"))
            st = v.get("stability")
            if st and not arm.startswith("native-s"):
                s150, s2k = st["150"], st["2000"]
                stab = (f"{s150['room_kept']:.3f} / {s2k['room_kept']:.3f} | {s150['move_median_radii']:.2f} / {s2k['move_median_radii']:.2f} | {s150['move_p90_radii']:.2f} | "
                        f"{s150['nn5_rooms_kept']:.3f} / {s2k['nn5_rooms_kept']:.3f}")
            else:
                stab = "— (other frame) | — | — | —"
            out.append(f"| `{arm}` | {b['k15']['mean']:.2f} | {b['k100']['mean']:.2f} | {b['k400']['mean']:.2f} | {rat} | {a['k15']['mean']:.2f} | {a['k100']['mean']:.2f} | {stab} |")
        out.append("")
    return "\n".join(out)


SECTIONS.update({"U3_SUMMARY": u3_summary, "U3_TABLES": u3_tables})


# ------------------------------------------------------------------------------------------ U4
U4_ORDER = ["qwen3_to_jina", "jina_to_qwen3", "clip_to_siglip2", "siglip2_to_clip"]


def u4_summary() -> str:
    d = load("u4/u4_results.json")
    out = ["**Decision test U1 (round 2's rule, unchanged) for the pairs round 2 skipped (generated). Misses first.**", ""]
    ps = [p for p in U4_ORDER if p in d and d[p].get("done")]
    for p in sorted(ps, key=lambda p: d[p]["rule_u1"]["met"]):
        r = d[p]; arms = r["arms"]
        per = [arms[f"translator-s{s}"] for s in SEEDS]
        out.append(f"- **{'MET' if r['rule_u1']['met'] else 'MISSED'}** `{p}` (append, random half): ratio15 " + "/".join(f"{x['ratio15']:.3f}" for x in per)
                   + "; ratio100 " + "/".join(f"{x['ratio100']:.3f}" for x in per) + "; native change15 " + "/".join(f"{x['native_change15_pts']:+.2f}" for x in per)
                   + "; native change100 " + "/".join(f"{x['native_change100_pts']:+.2f}" for x in per) + " (per seed).")
    out.append("- Baseline (ridge refitted on the same rows) meets U1: " + ", ".join(f"`{p}` `{d[p]['rule_u1']['baseline_ridge_meets']}`" for p in ps)
               + "; shuffled-pair translator meets U1: " + ", ".join(f"`{p}` `{d[p]['rule_u1']['control_shuffled_meets']}`" for p in ps) + ".")
    out.append(f"- Stalls: {sum(len(d[p].get('stalls') or []) for p in ps)}. Random half reproduced equal to round 2's manifest: " + ", ".join(f"`{p}` `{d[p]['manifest_equals_round2']}`" for p in ps) + ".")
    return "\n".join(out)


def u4_tables() -> str:
    d = load("u4/u4_results.json")
    out = [f"Settings hash `{d['settings_sha256'][:12]}…`. Map scores in points [query bootstrap CI]; native queries against the target's truth, arriving queries against the arriving encoder's truth. Ratio = arriving B over the native map's own A (round 2's U1 denominator); the ratio against the arriving encoder's own map is beside it.", ""]
    for p in [p for p in U4_ORDER if p in d and d[p].get("done")]:
        r = d[p]
        nf, rb = r["native_map_full"], r["native_rebuild"]
        out += [f"#### `{p}` ({r['n_arriving']:,} arriving of {r['n_ref']:,}; translators refitted on {r['n_pairs_refit']:,} non-arriving pairs)", "",
                "| Arm | Native q A15 | Native q A100 | Arriving q B15 | Arriving q B100 | Ratio 15 / 100 | Native change 15 / 100 (pts) | Ratio 15 vs own map | U1 |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | :---: |",
                f"| native map (frozen, no arrivals) | {ci(nf['k15'])} | {ci(nf['k100'])} | — | — | — | — | — | |",
                f"| arriving encoder's own map | — | — | {ci(rb['k15'])} | {ci(rb['k100'])} | — | — | — | |"]
        for arm, v in r["arms"].items():
            sc = v["scores"]
            out.append(f"| `{arm}` | {ci(sc['native_q_A']['k15'])} | {ci(sc['native_q_A']['k100'])} | {ci(sc['arriving_q_B']['k15'])} | {ci(sc['arriving_q_B']['k100'])} | "
                       f"{v['ratio15']:.3f} / {v['ratio100']:.3f} | {v['native_change15_pts']:+.2f} / {v['native_change100_pts']:+.2f} | {v['ratio15_vs_rebuild']:.3f} | {yn(v['meets_u1'])} |")
        tm = [r["arms"][f"translator-s{s}"]["meta"] for s in SEEDS]
        out += ["", "Translators: " + "; ".join(f"seed {m['seed']} val {100 * m['val0']:.2f} → {100 * m['val_best']:.2f} at step {m['best_step']} of {m['steps']} ({m['stopped']})" for m in tm) + ".", ""]
    return "\n".join(out)


# ------------------------------------------------------------------------------------------ X1
def x1_tables() -> str:
    d = load("x1/x1_results.json")
    out = [f"Settings hash `{d['settings_sha256'][:12]}…`. Round 2's Stage 1 (exact search, 4,096 queries): `A` = share of the target's true k nearest found by the docked query among the target-native pool, `B` = share of the arriving encoder's own k nearest found there, `D400` = distortion among docked gallery-only rows. Round 2's capped runs are its three full-pool seeds (read from its per-query arrays).", "",
           "| Pair | Run | Steps (best / run / cap) | Stopped | val step 0 → best (%) | A15 | A100 | A400 | B15 | B400 | D400 |", "| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for p, r in d["pairs"].items():
        L = r["long"]; m = L["meta"]
        out.append(f"| `{p}` | long cap, seed {m['seed']} | {m['best_step']} / {m['steps']} / {m['max_steps']} | {m['stopped']} | {100 * m['val0']:.2f} → {100 * m['val_best']:.2f} | "
                   + " | ".join(f"{L['means'][k]:.2f}" for k in ("A15", "A100", "A400", "B15", "B400", "D400")) + " |")
        for s, v in r["r2_capped_seeds"].items():
            out.append(f"| `{p}` | round 2 capped, seed {s} | — | max_steps | — | " + " | ".join(f"{v[k]:.2f}" for k in ("A15", "A100", "A400", "B15", "B400", "D400")) + " |")
        w = r["whitened"]
        out.append(f"| `{p}` | whitened Procrustes (round 2) | — | — | — | " + " | ".join(f"{w[k]:.2f}" for k in ("A15", "A100", "A400", "B15", "B400", "D400")) + " |")
    out += ["", "Long run minus round 2's capped run with the same seed, and minus whitened Procrustes (points, paired query bootstrap CI):", "",
            "| Pair | vs | A15 | A100 | A400 | B15 | B400 |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for p, r in d["pairs"].items():
        for key, lab in (("vs_r2_capped_s42", "round 2 capped (same seed)"), ("vs_whitened", "whitened Procrustes")):
            out.append(f"| `{p}` | {lab} | " + " | ".join(f"{r['diffs'][k][key]['mean']:+.2f} [{r['diffs'][k][key]['ci_low']:+.2f}, {r['diffs'][k][key]['ci_high']:+.2f}]" for k in ("A15", "A100", "A400", "B15", "B400")) + " |")
    out += ["", "Validation curve of the long run (val_nn15 %, every 4th evaluation):", ""]
    for p, r in d["pairs"].items():
        h = r["long"]["history"]
        out.append(f"- `{p}`: " + ", ".join(f"{st}: {100 * v:.2f}" for st, v in h[::4]) + (f", {h[-1][0]}: {100 * h[-1][1]:.2f}" if (len(h) - 1) % 4 else "") + ".")
    return "\n".join(out)


SECTIONS.update({"U4_SUMMARY": u4_summary, "U4_TABLES": u4_tables, "X1_TABLES": x1_tables})


def replace_block(page: Path, name: str, body: str) -> None:
    txt = page.read_text()
    b, e = f"<!-- BEGIN R3_TABLES {name} -->", f"<!-- END R3_TABLES {name} -->"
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
