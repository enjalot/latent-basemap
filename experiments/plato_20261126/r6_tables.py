"""Plato round 6: generate every table and number of the H1 page and the round report from the
result JSON files (h1_results.json, h1_gpu.json, ledger, journal), verified against the round-6
freeze. Writes between `<!-- BEGIN R6_TABLES NAME -->` / `<!-- END R6_TABLES NAME -->` markers.

  python r6_tables.py            # rewrite the generated blocks in both pages
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.plato_20261126 import r6_common as R  # noqa: E402

CAMP = Path("/home/enjalot/code/latent-labs/research/campaigns/plato-20261126")
PAGE = CAMP / "r6-h1-learning.md"
REPORT = CAMP / "r6-report.md"
OUT = R.R6_ROOT / "h1"
SEEDS = [42, 43, 44]
UNITS = ["r6-h1-gpu", "r6-h1-score", "r6-tables"]
ARM_LABEL = {
    "florence-plain": "`florence-trained` (round 3 V1, plain)",
    "florence-aug": "`florence-trained` (round 3 V2, truncation-augmented)",
    "orig-trained": "`orig-trained`",
    "mixed-trained": "`mixed-trained`",
    "ridge-orig": "`ridge` fitted on original captions (baseline)",
    "ridge-florence": "`ridge` fitted on Florence captions (round 3's)",
    "ctrl-shuffled-orig": "control: shuffled-pair translator (original captions)",
    "ctrl-shuffled-r3": "control: shuffled-pair translator (round 3's)",
}
TEXT_LABEL = {"orig": "original", "florence": "Florence"}


def f2(x):
    return f"{x:.2f}"


def ci(d):
    return f"{d['mean']:.2f} [{d['ci_low']:.2f}, {d['ci_high']:.2f}]"


def seeded(store, arm, text, m, fam="mean"):
    v = [store[f"{arm}-s{s}|{text}"][m]["mean"] for s in SEEDS]
    return f"{np.mean(v):.2f} ({min(v):.2f}–{max(v):.2f})"


def cell(res, fam, arm, text, m):
    store = res[fam]
    if f"{arm}-s42|{text}" in store:
        return seeded(store, arm, text, m)
    k = f"{arm}|{text}"
    d = store[k][m]
    return ci(d) if "ci_low" in d else f2(d["mean"])


def dist(res, arm, text, lv):
    store = res["place"]
    ks = [f"{arm}-s{s}|{text}" for s in SEEDS] if f"{arm}-s42|{text}" in store else [f"{arm}|{text}"]
    med = np.mean([store[k][f"{lv}_dist_radii"]["median"] for k in ks])
    p90 = np.mean([store[k][f"{lv}_dist_radii"]["p90"] for k in ks])
    return f"{med:.2f} / {p90:.2f}"


def votes(res, arm, text, m):
    store = res["votes"]
    ks = [f"{arm}-s{s}|{text}" for s in SEEDS] if f"{arm}-s42|{text}" in store else [f"{arm}|{text}"]
    if ks[0] not in store:
        return "—"
    v = [store[k][m]["mean"] for k in ks]
    return f"{np.mean(v):.2f}" + (f" ({min(v):.2f}–{max(v):.2f})" if len(v) > 1 else "")


def gmean(res, fam, arm, text, g, m):
    store = res["groups"][fam]
    ks = [f"{arm}-s{s}|{text}" for s in SEEDS] if f"{arm}-s42|{text}" in store else [f"{arm}|{text}"]
    v = [store[k][g][m] for k in ks]
    return f"{np.mean(v):.1f}" + (f" ({min(v):.1f}–{max(v):.1f})" if len(v) > 1 else "")


def mark(ok):
    return "`MET`" if ok else "`MISSED`"


# ------------------------------------------------------------------------------------------------
def block_summary(res):
    h1, h2, mc = res["rule_h1"], res["rule_h2"], res["mixed_cost"]
    line = h1["line_pct"]
    L = ["**Decision tests (generated). Misses first.**", ""]
    items = []
    fp, fa = h1["arms"]["florence-plain"], h1["arms"]["florence-aug"]
    h1_txt = (f"Rule H1 (best arm's worst seed, original captions, 150-room six-room share >= {line:.0f}%). Baseline first — `florence-trained` transfer: plain worst seed {fp['worst']:.2f}% "
              f"(seeds {', '.join(f'{v:.2f}' for v in fp['per_seed'].values())}), augmented worst seed {fa['worst']:.2f}% "
              f"(seeds {', '.join(f'{v:.2f}' for v in fa['per_seed'].values())}). "
              + "; ".join(f"`{a}` worst seed {d['worst']:.2f}%" for a, d in h1["arms"].items() if not a.startswith("florence"))
              + f". Best arm `{h1['best_arm']}`, worst seed {h1['best_worst_seed']:.2f}%.")
    ctl = ", ".join(f"`{k.split('|')[0]}` {'meets' if v else 'fails'}" for k, v in h1["controls_meet"].items())
    h1_txt += f" Controls: {ctl}. Ridge on original captions {'meets' if h1['ridge_orig_meets'] else 'fails'}. The rule can fail on the baseline: {'yes' if not any(h1['baseline_florence_trained_meets'].values()) else 'no (the baseline meets it)'}."
    cands = "; ".join(f"`{a}` worst seed ({d['key'].split('|')[0].split('-s')[-1]}) minus `{h2['comparator'].split('|')[0]}`: "
                      f"{d['diff_pts']:+.2f} pts [{d['ci']['ci_low']:+.2f}, {d['ci']['ci_high']:+.2f}]" for a, d in h2["candidates"].items())
    h2_txt = (f"Rule H2 (`orig-trained` or `mixed-trained` beats the best `florence-trained` seed on original captions by >= {h2['line_pts']:.0f} points, CI clear of zero, worst seed). "
              f"{cands}. Controls in the candidate's place: "
              + ", ".join(f"`{k.split('|')[0]}` {v['diff_pts']:+.2f} pts ({'meets' if v['meets'] else 'fails'})" for k, v in h2["controls_meet"].items())
              + f". Baseline in the candidate's place (`ridge` on original captions): {h2['ridge_orig_meets']['diff_pts']:+.2f} pts ({'meets' if h2['ridge_orig_meets']['meets'] else 'fails'}).")
    mc_txt = (f"Mixed-trained on Florence captions (measurement; a drop of more than {mc['line_pts']:.0f} point is a cost): seed-mean difference vs plain "
              f"{mc['seed_mean_diff_pts']:+.2f} pts, worst mixed seed minus best plain seed {mc['worst_mixed_minus_best_plain_pts']:+.2f} pts; "
              f"cost by seed mean: `{mc['is_cost_seed_mean']}`, by worst seed: `{mc['is_cost_worst']}`.")
    order = sorted([(h1["met"], h1_txt), (h2["met"], h2_txt)], key=lambda x: x[0])
    for ok, t in order:
        items.append(f"- **{'MET' if ok else 'MISSED'}** — {t}")
    items.append(f"- {mc_txt}")
    st = res["stalls"]
    items.append(f"- Translator stalls (best checkpoint = step 0): {len(st)}.")
    return "\n".join(L + items)


def block_main(res, sha):
    n = res["n_scored"]
    L = [f"Settings hash `{sha[:12]}…`. {n:,} held-out rows that have an original caption (their images are rows of the map; their pairs were never trained on); "
         "every arm is scored on these same rows. Shares in %: seeded arms show seed mean (range over seeds 42/43/44), single arms mean [1,000-resample caption bootstrap CI]. "
         "Placed point's room = room of its nearest map row (round 3 V1). Six-room = the image's room or its five nearest rooms. Distance = landing point to the image's own map position in radii of the image's room (median / 90th percentile, seed mean). "
         "Top-3 = round 4's votes (summed cosine of the 50 nearest of all 19.3M map rows).", ""]
    hdr = "| Arm | Text | 150: in room | 150: six-room | 2,049: in room | 2,049: six-room | Dist 150 | Dist 2,049 | Top-3 150 | Top-3 2,049 |"
    L += [hdr, "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    rows = [("florence-plain", "orig"), ("florence-aug", "orig"), ("orig-trained", "orig"), ("mixed-trained", "orig"), ("ridge-orig", "orig"),
            ("ridge-florence", "orig"), ("ctrl-shuffled-orig", "orig"), ("ctrl-shuffled-r3", "orig"),
            ("florence-plain", "florence"), ("florence-aug", "florence"), ("orig-trained", "florence"), ("mixed-trained", "florence"),
            ("ridge-florence", "florence"), ("ridge-orig", "florence"), ("ctrl-shuffled-r3", "florence")]
    for a, t in rows:
        L.append(f"| {ARM_LABEL[a]} | {TEXT_LABEL[t]} | " + " | ".join(cell(res, "place", a, t, m) for m in ("e150_room", "e150_six", "l2_room", "l2_six"))
                 + f" | {dist(res, a, t, 'e150')} | {dist(res, a, t, 'l2')} | {votes(res, a, t, 'e150_top3')} | {votes(res, a, t, 'l2_top3')} |")
    rr = res["place"]["ctrl-random-image|any"]
    L.append("| control: a random scored row's image place | — | " + " | ".join(ci(rr[m]) for m in ("e150_room", "e150_six", "l2_room", "l2_six"))
             + f" | {rr['e150_dist_radii']['median']:.2f} / {rr['e150_dist_radii']['p90']:.2f} | {rr['l2_dist_radii']['median']:.2f} / {rr['l2_dist_radii']['p90']:.2f} | — | — |")
    lr = res["votes"]["ctrl-largest-rooms|any"]
    L.append(f"| control: the three largest rooms | — | — | — | — | — | — | — | {lr['e150_top3']['mean']:.2f} | {lr['l2_top3']['mean']:.2f} |")
    o = res["place"]["oracle|image"]
    L.append("| `oracle` (the image's own vector placed) | image | " + " | ".join(ci(o[m]) for m in ("e150_room", "e150_six", "l2_room", "l2_six")) + " | — | — | — | — |")
    L.append("| mass of the true room / six-room set (% of map rows, mean) | — | "
             f"{o['e150_mass_room']['mean']:.2f} | {o['e150_mass_six']['mean']:.2f} | {o['l2_mass_room']['mean']:.3f} | {o['l2_mass_six']['mean']:.3f} | — | — | — | — |")  # summarize already stores masses in %
    return "\n".join(L)


def block_restricted(res):
    L = ["Restricted gallery: the 100,000 held-out images (SigLIP 2 has image vectors only for them; round 3 V1's reference). Room = majority room of the 15 nearest gallery images; top-3 = votes of the 50 nearest. Reference, no rule.", "",
         "| Arm | Text | 150: in room | 150: six-room | 2,049: in room | 2,049: six-room | Top-3 150 | Top-3 2,049 | own image first |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    rows = [("siglip", "orig", "`siglip-retrieve` (SigLIP 2 text → held-out images)"), ("siglip", "florence", "`siglip-retrieve` (SigLIP 2 text → held-out images)"),
            ("florence-plain", "orig", "`florence-trained` plain, retrieve"), ("orig-trained", "orig", "`orig-trained`, retrieve"),
            ("mixed-trained", "orig", "`mixed-trained`, retrieve"), ("florence-plain", "florence", "`florence-trained` plain, retrieve"),
            ("ctrl-shuffled-orig", "orig", "control: shuffled-pair translator, retrieve")]
    for a, t, lab in rows:
        L.append(f"| {lab} | {TEXT_LABEL[t]} | " + " | ".join(cell(res, "restricted", a, t, m) for m in ("e150_room", "e150_six", "l2_room", "l2_six", "e150_top3", "l2_top3"))
                 + f" | {cell(res, 'restricted', a, t, 'own_image_top1')} |")
    return "\n".join(L)


def block_groups(res, kind):
    gn = res["group_n"]
    gs = [g for g in gn if g.startswith(kind + "=")]
    if kind == "source":
        gs = sorted(gs, key=lambda g: -gn[g])
    cols = [("place", "florence-plain", "orig", "`florence-trained` plain"), ("place", "florence-aug", "orig", "`florence-trained` aug"),
            ("place", "orig-trained", "orig", "`orig-trained`"), ("place", "mixed-trained", "orig", "`mixed-trained`"),
            ("place", "ridge-orig", "orig", "`ridge` (orig)"), ("restricted", "siglip", "orig", "SigLIP 2 (restricted)"),
            ("place", "florence-plain", "florence", "`florence-trained` plain"), ("restricted", "siglip", "florence", "SigLIP 2 (restricted)")]
    L = []
    for m, title in (("e150_six", "150-room six-room share"), ("l2_six", "2,049-room six-room share")):
        L += [f"**By {kind}: {title}** (%, seeded arms seed mean (range); first six columns on original captions, last two on Florence captions of the same rows)", "",
              f"| {kind.capitalize()} | rows | " + " | ".join(f"{c[3]} ({TEXT_LABEL[c[2]]})" for c in cols) + " |",
              "| --- | ---: | " + " | ".join("---" for _ in cols) + " |"]
        for g in gs:
            lab = g.split('=', 1)[1]
            lab = lab.split('-')[0] + '+' if lab.endswith('-1000000') else lab
            L.append(f"| {lab} | {gn[g]:,} | " + " | ".join(gmean(res, c[0], c[1], c[2], g, m) for c in cols) + " |")
        L.append("")
    if kind == "words":
        L.append("Length bins are the original caption's word count; Florence columns use the same rows (their own captions are longer).")
    return "\n".join(L).rstrip()


def block_h2(res):
    h2 = res["rule_h2"]
    L = [f"Rule H2 detail. Comparator = the best seed of the better `florence-trained` translator on original captions: `{h2['comparator'].split('|')[0]}`. "
         "Difference in 150-room six-room share, points, paired caption bootstrap 95% CI.", "",
         "| Candidate seed | minus comparator | CI | meets (>= line and CI > 0) |", "| --- | ---: | --- | :---: |"]
    for a, d in h2["candidates"].items():
        for s, v in d["per_seed_vs_comparator"].items():
            L.append(f"| `{a}` s{s} | {v['diff_pts']:+.2f} | [{v['ci']['ci_low']:+.2f}, {v['ci']['ci_high']:+.2f}] | {mark(v['meets'])} |")
    mc = res["mixed_cost"]
    L += ["", "Mixed-trained minus plain `florence-trained` on Florence captions, same seed (points, paired CI):", "",
          "| Seed | difference | CI |", "| --- | ---: | --- |"]
    for s, v in mc["per_seed_same_seed"].items():
        L.append(f"| {s} | {v['diff_pts']:+.2f} | [{v['ci']['ci_low']:+.2f}, {v['ci']['ci_high']:+.2f}] |")
    return "\n".join(L)


def block_training(res, g):
    L = ["| Translator | pairs | val probe step 0 → best | best step / steps | stopped |", "| --- | ---: | --- | --- | --- |"]
    for k, m in res["train"].items():
        L.append(f"| `{k}` | {m['n_pairs']:,} | {m['val0']:.4f} → {m['val_best']:.4f} | {m['best_step']} / {m['steps']} | {m['stopped']} |")
    L.append("")
    L.append(f"Ridge alpha: original captions {res['ridge_alpha']['orig']}, mixed {res['ridge_alpha']['mixed']}. "
             f"`mixed-trained`'s probe is the mean of the validation-Florence and validation-original probes, so its value is not comparable to the others'.")
    return "\n".join(L)


def block_manifold(res):
    cc = res["centroid_cos"]
    L = ["Cosine of each placed vector to its nearest of the map's 2^18 fine centroids (seed 42 for seeded arms):", "",
         "| Vectors | Text | median | 5th pct | share below the images' 5th pct |", "| --- | --- | ---: | ---: | ---: |"]
    o = cc["oracle|image"]
    L.append(f"| held-out images (native) | — | {o['median']:.3f} | {o['p05']:.3f} | — |")
    for a, t in (("florence-plain-s42", "orig"), ("orig-trained-s42", "orig"), ("mixed-trained-s42", "orig"), ("ridge-orig", "orig"),
                 ("florence-plain-s42", "florence"), ("mixed-trained-s42", "florence")):
        d = cc[f"{a}|{t}"]
        L.append(f"| `{a}` | {TEXT_LABEL[t]} | {d['median']:.3f} | {d['p05']:.3f} | {100 * d['share_below_image_p05']:.2f}% |")
    return "\n".join(L)


def block_checks(res, g):
    c = res["checks"]
    rd = ", ".join(f"s{s} {v:.1e}" for s, v in c["redock_vs_round3_max_abs"].items())
    return "\n".join([
        f"**Checks.** Rows with original text (fit / validation / held-out): {g['counts']['fit']:,} / {g['counts']['val']:,} / {g['counts']['heldout']:,}, equal to the frozen counts; fit, validation and held-out rows and their image rows asserted disjoint. "
        f"Qwen3 contract on {c['qwen3_contract']['rows']} held-out Florence captions vs round 1's cache: min cosine {c['qwen3_contract']['min_cos']:.4f}. "
        f"SigLIP 2 text contract on {c['siglip_contract']['rows']}: min cosine {c['siglip_contract']['min_cos']:.4f}. "
        f"Share of held-out original captions longer than SigLIP 2's 64-token window (cut by its own tokenizer, as round 1): {100 * c['siglip_orig_share_truncated_at_64_tokens']:.2f}%. "
        f"Re-docked round-3 plain translators on Florence text vs round 3's saved vectors, max abs difference: {rd}. "
        f"Oracle re-placement (threads 8) vs the map's stored positions: max abs difference {c['oracle_max_abs_pos_diff']:.1e}; lands on its own row for {100 * c['oracle_share_exact_row']:.2f}% of images. "
        f"SigLIP 2 caption → image top-1 is the row's own image for {100 * c['siglip_top1_own_image|orig']:.2f}% (original) and {100 * c['siglip_top1_own_image|florence']:.2f}% (Florence) of scored rows. "
        f"Original caption words on scored rows: median {res['words']['median']:.0f}, 10th pct {res['words']['p10']:.0f}, 90th pct {res['words']['p90']:.0f}."])


def esc(s, k):
    s = s.replace("|", "\\|").replace("\n", " ")
    return s if len(s) <= k else s[:k] + " [...]"


def block_examples(res, settings):
    k = int(settings["r6"]["h1"]["examples"]["display_max_chars"])
    ex = res["examples"]
    yn = lambda b: "yes" if b else "**no**"  # noqa: E731
    L = [f"{len(ex)} held-out rows drawn with seed {settings['r6']['h1']['examples']['seed']} from the {res['n_scored']:,} scored rows. "
         f"'Lands' = the image's 150-room room or one of its five nearest. Texts shown as stored, cut at {k} characters with '[...]'. Captions belong to their sources under the per-row licence column; shown here only as this reading aid.", "",
         "| # | Source | Words | Original caption | Florence caption | `florence-trained` s42, original | `orig-trained` s42, original | `florence-trained` s42, Florence |",
         "| ---: | --- | ---: | --- | --- | :---: | :---: | :---: |"]
    for i, e in enumerate(ex, 1):
        L.append(f"| {i} | {e['source']} | {e['words']} | {esc(e['orig'], k)} | {esc(e['florence'], k)} | {yn(e['plain_on_orig'])} | {yn(e['orig_on_orig'])} | {yn(e['plain_on_florence'])} |")
    tot = {c: sum(e[c] for e in ex) for c in ("plain_on_orig", "orig_on_orig", "plain_on_florence")}
    L.append("")
    L.append(f"Landed among these {len(ex)}: `florence-trained` on original {tot['plain_on_orig']}, `orig-trained` on original {tot['orig_on_orig']}, `florence-trained` on Florence {tot['plain_on_florence']}.")
    return "\n".join(L)


def resources():
    led = [json.loads(l) for l in R.R6_LEDGER.read_text().splitlines() if l.strip()] if R.R6_LEDGER.exists() else []
    gpu_h = sum(r.get("gpu_h", 0) for r in led if r.get("accounting") == "lease")
    wait_h = sum(r.get("wait_h", 0) for r in led if r.get("accounting") == "wait")
    peak = max([r.get("peak_vram_gb", 0) for r in led if r.get("accounting") == "lease"] or [0])
    cpu = {}
    for u in UNITS:
        out = subprocess.run(["journalctl", "--user", "-u", u, "--no-pager", "-q", "-o", "cat"], capture_output=True, text=True).stdout
        tot = 0.0
        for m in re.finditer(r"Consumed ((?:\d+h )?(?:\d+min )?[\d.]+s) CPU time", out):
            s = m.group(1); h = 0.0
            for val, unit in re.findall(r"([\d.]+)(h|min|s)", s):
                h += float(val) * {"h": 1.0, "min": 1 / 60, "s": 1 / 3600}[unit]
            tot += h
        cpu[u] = tot
    st = R.check_disk()
    wall = (time.time() - R.start_utc()) / 3600
    out = subprocess.run(["journalctl", "-k", "--utc", "--since", time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(R.start_utc())), "--no-pager", "-q"],
                         capture_output=True, text=True).stdout
    alerts = sum(1 for l in out.splitlines() if any(x in l.lower() for x in ("nvidia_uvm", "soft lockup", "general protection")))
    L = [f"Measured {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}.", "", "| Resource | Used | Limit |", "| --- | ---: | ---: |",
         f"| GPU stage-hours (lease wall time) | {gpu_h:.3f} h | {R.GPU_BUDGET_H} h |",
         f"| Waiting for the lease (round 5 held the GPU; not GPU time) | {wait_h:.3f} h | — |",
         f"| CPU core-hours (systemd units, journal 'Consumed ... CPU time'; earlier units of a re-run included; interactive smoke tests not counted) | {sum(cpu.values()):.3f} h | {R.CPU_BUDGET_H} h |",
         f"| Peak VRAM, in-process torch | {peak:.2f} GiB | {R.GPU_CAP_GIB} GiB |",
         f"| Round-6 directory | {st['r6_dir_gib']:.3f} GiB | {R.DISK_CAP_GIB} GiB |",
         f"| /data2 free | {st['data2_free_gib']:.0f} GiB | >= 150 GiB |", f"| /data free | {st['data_free_gib']:.0f} GiB | >= 100 GiB |",
         f"| Wall clock (from the round-6 start) | {wall:.2f} h | {R.WALL_LIMIT_H} h |",
         f"| Kernel alert lines (nvidia_uvm / soft lockup / general protection) | {alerts} | 0 |", "",
         "CPU by unit: " + ", ".join(f"`{u}` {h:.3f} h" for u, h in cpu.items()) + "."]
    return "\n".join(L)


def block_report_decisions(res):
    h1, h2, mc = res["rule_h1"], res["rule_h2"], res["mixed_cost"]
    fp, fa = h1["arms"]["florence-plain"], h1["arms"]["florence-aug"]
    rows = [
        (h1["met"], f"| H1 (original captions land; best arm, worst seed, 150-room six-room >= {h1['line_pct']:.0f}%) | {'MET' if h1['met'] else 'MISSED'} | "
                    f"transfer (baseline): plain {fp['worst']:.2f}%, aug {fa['worst']:.2f}%; best arm `{h1['best_arm']}` {h1['best_worst_seed']:.2f}% | "
                    f"controls fail: `{not any(h1['controls_meet'].values())}`; baseline fails: `{not any(h1['baseline_florence_trained_meets'].values())}` |"),
        (h2["met"], f"| H2 (training on original text gains >= {h2['line_pts']:.0f} pts, CI > 0, worst seed vs best comparator seed) | {'MET' if h2['met'] else 'MISSED'} | "
                    + "; ".join(f"`{a}` {d['diff_pts']:+.2f} [{d['ci']['ci_low']:+.2f}, {d['ci']['ci_high']:+.2f}]" for a, d in h2["candidates"].items())
                    + f" | controls fail: `{not any(v['meets'] for v in h2['controls_meet'].values())}`; ridge baseline meets: `{h2['ridge_orig_meets']['meets']}` |"),
    ]
    rows.sort(key=lambda r: r[0])
    L = ["| Rule | Outcome | Key numbers | Controls / baseline |", "| --- | --- | --- | --- |"] + [r[1] for r in rows]
    L.append(f"| Mixed-trained cost on Florence captions (measurement, line {mc['line_pts']:.0f} pt) | {'cost' if mc['is_cost_worst'] else 'no cost beyond the line'} (worst-seed reading) | seed-mean {mc['seed_mean_diff_pts']:+.2f} pts; worst mixed − best plain {mc['worst_mixed_minus_best_plain_pts']:+.2f} pts | — |")
    return "\n".join(L)


def replace_block(text, name, body):
    pat = re.compile(rf"(<!-- BEGIN R6_TABLES {name} -->\n)(?:.*?\n)?(<!-- END R6_TABLES {name} -->)", re.S)
    if not pat.search(text):
        raise RuntimeError(f"marker {name} missing")
    return pat.sub(lambda m: m.group(1) + body + "\n" + m.group(2), text)


def main() -> int:
    settings, sha = R.load_r6_settings()
    res = json.loads((OUT / "h1_results.json").read_text())
    g = json.loads((OUT / "h1_gpu.json").read_text())
    for d, nm in ((res, "h1_results"), (g, "h1_gpu")):
        if d["settings_sha256"] != sha or not d.get("complete"):
            raise RuntimeError(f"HARD STOP: {nm} not complete under the current freeze")
    blocks = {"H1_SUMMARY": block_summary(res), "H1_MAIN": block_main(res, sha), "H1_RESTRICTED": block_restricted(res),
              "H1_SOURCE": block_groups(res, "source"), "H1_LENGTH": block_groups(res, "words"), "H1_H2": block_h2(res),
              "H1_TRAIN": block_training(res, g), "H1_MANIFOLD": block_manifold(res), "H1_CHECKS": block_checks(res, g),
              "H1_EXAMPLES": block_examples(res, settings)}
    page = PAGE.read_text()
    for k, v in blocks.items():
        page = replace_block(page, k, v)
    PAGE.write_text(page)
    rep = REPORT.read_text()
    rep = replace_block(rep, "REPORT_DECISIONS", block_report_decisions(res))
    rep = replace_block(rep, "REPORT_SUMMARY", blocks["H1_SUMMARY"])
    rep = replace_block(rep, "RESOURCES", resources())
    REPORT.write_text(rep)
    print(f"[r6_tables] wrote {len(blocks)} blocks to {PAGE.name} and 3 to {REPORT.name} (settings {sha[:12]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
