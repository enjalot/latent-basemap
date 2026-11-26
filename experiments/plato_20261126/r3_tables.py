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
