"""Generate every number on the Embedding Push pages from result JSON files (each verified against the
freeze it ran under). Pages hold hand-written prose without numbers and generated blocks between
<!-- BEGIN EP_TABLES NAME --> ... <!-- END EP_TABLES NAME --> markers; this script rewrites the blocks.
  python -m experiments.embedding_push_20261126.ep_tables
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
from experiments.embedding_push_20261126 import ep_common as C  # noqa: E402

PAGES = Path("/home/enjalot/code/latent-labs/research/campaigns/embedding-push-20261126")
R = C.EP_ROOT


def load(rel: str):
    p = R / rel
    if not p.exists():
        return None
    return C.read_result(p)


def f(x, d=3):
    if x is None:
        return "—"
    if isinstance(x, bool):
        return f"`{x}`"
    if isinstance(x, (int, np.integer)):
        return f"{int(x):,}"
    return f"{float(x):.{d}f}"


def pct(x, d=2):
    return "—" if x is None else f"{100 * float(x):.{d}f}%"


def ci(rec, d=2):
    return f"{rec['mean']:.{d}f} [{rec['ci_low']:.{d}f}, {rec['ci_high']:.{d}f}]"


def yes(b):
    return "MET" if b else "MISSED"


# ---------------------------------------------------------------------------------------------
# E0
# ---------------------------------------------------------------------------------------------
def e0_block():
    d = load("e0/e0_audit.json")
    if d is None:
        return "E0 not run."
    c = d["checks"]; cl = d["clauses"]
    L = [f"Settings hash `{d['settings_sha256'][:12]}…`. Clauses missed: {', '.join('`' + x + '`' for x in d['missed_clauses']) or 'none'}. "
         f"Gate per experiment: " + ", ".join(f"{k} `{v}`" for k, v in d["gate"].items()) + ".", "",
         "| Check | Result | Line / control |", "| --- | --- | --- |"]
    j = c["jina_first5m"]
    L.append(f"| Jina v5 nano (fp32, rope_theta pinned) re-embedding {f(j['rows'])} rows across the first {f(j['shards'])} fw500 shards vs saved | median cos {f(j['cos_median'], 5)}, min {f(j['cos_min'], 4)}; share >= 0.999: {pct(j['share_ge_0999'], 1)}; rows below the min line: {f(j['rows_below_min_line'])} | median line {f(0.999)} `{j['median_line_passed']}`; min line {f(0.995)} `{j['min_line_passed']}`; next-row control median {f(j['control_next_row_median'], 3)} (fails `{j['control_fails']}`); every row closer to its own saved vector than to its neighbours' `{j['per_row_own_beats_neighbours']}` (smallest margin {f(j['per_row_min_margin_over_neighbours'], 3)}); round 1's 128-row contract min {f(j['round1_contract']['min_cos'], 6)} |")
    toks = j["below_min_line_tokens"]
    L.append(f"| … token counts of the rows below the min line | median {f(float(np.median(toks)), 0)}, range {f(min(toks))}–{f(max(toks))}; share over 470 tokens {pct(np.mean(np.array(toks) > 470), 0)} | — |")
    m = c["minilm_first5m"]
    L.append(f"| MiniLM saved fw120 vectors, row-for-row (shards {', '.join(str(x) for x in m['shards'])}; {f(m['rows'])} rows) | min cos {f(m['cos_min'], 6)}, median {f(m['cos_median'], 6)} | line 0.999 `{m['passed']}`; next-row control share meeting the line {pct(m['control_next_row_share_meeting_line'], 1)} |")
    n = c["nomic_contract"]
    L.append(f"| Nomic v1.5 (bf16, search_document prefix) vs round 1's saved vectors ({f(n['rows'])} rows) | min cos {f(n['cos_min'], 7)} | line 0.999 `{n['passed']}` |")
    s = c["siglip_thumb_alignment"]
    L.append(f"| SigLIP 2 re-embedding {f(s['rows'])} pool thumbnails vs siglip-random-2m (same input) | min cos {f(s['cos_min'], 5)} | line 0.999 `{s['passed']}`; next-row control median {f(s['control_next_row_median'], 3)} |")
    st = c["siglip_text_contract"]
    L.append(f"| SigLIP 2 text vs round 6's cached caption_original vectors ({f(st['rows'])} rows) | min cos {f(st['cos_min'], 5)} | line 0.999 `{st['passed']}` |")
    cb = c["clip_b32_thumb_vs_stored"]
    L.append(f"| CLIP-B/32 on 256px thumbnails vs stored full-resolution vectors ({f(cb['rows'])} rows) | median cos {f(cb['cos_median'], 4)}, p10 {f(cb['cos_p10'], 4)}, min {f(cb['cos_min'], 4)}; 15-NN overlap within the sample {f(cb['nn15_overlap'], 3)} | below the plan's 0.97 re-embedding line `{cb['below_line']}` (E2 re-embeds CLIP-B/32 from thumbnails, as A4 requires anyway) |")
    dg = c["dinov2_g_thumb_vs_stored"]; di = c["dinov2_g_impl_vs_hf_processor"]
    L.append(f"| DINOv2-g/14 on thumbnails vs stored ({f(dg['rows'])} rows) | median cos {f(dg['cos_median'], 4)}, mean {f(dg['cos_mean'], 4)}, p10 {f(dg['cos_p10'], 4)}; 15-NN overlap {f(dg['nn15_overlap'], 3)} | drift measurement (no same-input saved vectors exist) |")
    L.append(f"| DINOv2-g/14: surgery campaign's preprocessing vs the transformers processor on the same thumbnails ({f(di['rows'])} rows) | min cos {f(di['cos_min'], 4)}, median {f(di['cos_median'], 5)} | implementation line 0.999 `{di['passed']}` |")
    rv = c["random2m_vs_pool_dino"]; rr = c["random2m_rows"]
    L.append(f"| random-2m substrates (DINOv2, CLIP, SigLIP 2) row counts vs manifest | {f(rr['dino'])} each | equal `{rr['equal']}`; pool-20m rows of every random-2m row found (absent {f(c['random2m_in_pool']['absent'])}); pool vs substrate DINOv2 min cos {f(rv['cos_min'], 6)} |")
    pr = c["pairs"]
    L.append(f"| 250K pairs: caption parquet order, round 1 pool index, pool ids (2,000 rows), split disjointness, SigLIP cache order, round 6 scored rows | all `{all(v for k, v in pr.items() if isinstance(v, bool))}`; scored rows with caption_original {f(pr['n_scored_orig'])} | DINOv2 PCA-768 cache vs PCA of pool vectors max abs {f(c['pairs_dino_pca_max_abs'], 5)} (line 0.002) |")
    h = c["heldout_pairs_in_random2m"]; sp = c["e1_split"]
    L.append(f"| Held-out pair images that are random-2m rows | {f(h['heldout'])} of the held-out (all {f(h['all_250k'])} of the 250K) | removed from E1's map rows: map rows {f(sp['ref'])}, visual queries {f(sp['query'])}, disjoint `{sp['disjoint']}` |")
    th = c["thumbs"]
    L.append(f"| Thumbnails: {f(th['sample_rows'])}-row decode sample; E2's {f(th['e2_index_rows'])}-row index | missing or corrupt {f(th['sample_missing_or_corrupt'])}; empty spans {f(th['e2_index_empty_spans'])} | zero required |")
    cn = c["cone"]
    L.append(f"| Cone statistic (norm of the mean unit vector) | DINOv2 PCA-768 {f(cn['dino_pca768_raw'], 4)}; SigLIP 2 images {f(cn['siglip_img_raw'], 3)}; SigLIP 2 text, caption_original fit split {f(cn['siglip_txt_orig_fit_raw'], 3)}; Florence fit split {f(cn['siglip_txt_florence_raw_r1_mean'], 3)} | frozen convention: centred per modality (E1) |")
    fl = c["flatness_pilot"]
    for conv, pv in fl["profiles"].items():
        L.append(f"| A2 flatness pilot, {conv} ({f(fl['queries'])} queries, {f(fl['pilot_k'])} SigLIP image centroids) | text cos top-1 / top-15 median {f(pv['text_cos1_median'])} / {f(pv['text_cos15_median'])}, gap {f(pv['text_gap_median'])}; image {f(pv['image_cos1_median'])} / {f(pv['image_cos15_median'])}, gap {f(pv['image_gap_median'])} | flat (text gap < 0.25 x image gap) `{pv['flat']}`; rank-weight ratio top-1 : top-15 = {f(fl['rank_weight_ratio_1_to_15'], 0)} for every query by construction |")
    tx = R / "e0" / "tests.xml"
    if tx.exists():
        s_ = tx.read_text()
        m_ = re.search(r'tests="(\d+)"', s_); fl_ = re.search(r'failures="(\d+)"', s_); er_ = re.search(r'errors="(\d+)"', s_)
        L.append(f"| Self-tests (`tests/test_ep_core.py`: fusion norms and w = 0 / 1 identity, slice scoring = full scoring at w = 0, shuffled controls fail rules E1, E2, E4 on a 10K smoke fixture) | {m_.group(1)} tests, {fl_.group(1)} failures, {er_.group(1)} errors | — |")
    return "\n".join(L)


# ---------------------------------------------------------------------------------------------
# E1
# ---------------------------------------------------------------------------------------------
def e1_data():
    d = load("e1/e1_results.json")
    return d


def e1_rule(d, S):
    rule = S["e1"]["rule"]; seeds = S["common"]["map_seeds"]
    M = d["maps"]
    nat = {e: max(M[f"w{w0}_s{s}"]["truth"][f"{e}_raw"]["k100"]["mean"] for s in seeds if f"w{w0}_s{s}" in M) for e, w0 in (("dino", 1.0), ("siglip", 0.0))}
    nat15 = {e: max(M[f"w{w0}_s{s}"]["truth"][f"{e}_raw"]["k15"]["mean"] for s in seeds if f"w{w0}_s{s}" in M) for e, w0 in (("dino", 1.0), ("siglip", 0.0))}
    nat400 = {e: max(M[f"w{w0}_s{s}"]["truth"][f"{e}_raw"]["k400"]["mean"] for s in seeds if f"w{w0}_s{s}" in M) for e, w0 in (("dino", 1.0), ("siglip", 0.0))}
    rows = {}
    for name, r in M.items():
        t = r["truth"]
        rat = {e: {k: t[f"{e}_raw"][f"k{k}"]["mean"] / {15: nat15, 100: nat, 400: nat400}[k][e] for k in (15, 100, 400)} for e in ("dino", "siglip")}
        six = r["landing"].get("zero-translator|orig", {}).get("150", {}).get("six", {}).get("mean")
        rows[name] = {"ratio": rat, "six150_orig": six, "clause": __import__("experiments.embedding_push_20261126.ep_core", fromlist=["x"]).e1_clause(
            rat["dino"][100], rat["siglip"][100], six if six is not None else -1, rule), "w": r.get("w"), "seed": r.get("seed")}
    cands = {}
    for w in S["e1"]["candidate_w"]:
        names = [f"w{w}_s{s}" for s in seeds]
        if all(n in rows for n in names):
            cands[str(w)] = {"per_seed": {n: rows[n] for n in names}, "meets": all(rows[n]["clause"]["meets"] for n in names),
                             "worst_r100_dino": min(rows[n]["ratio"]["dino"][100] for n in names), "worst_r100_siglip": min(rows[n]["ratio"]["siglip"][100] for n in names),
                             "worst_six150": min(rows[n]["six150_orig"] for n in names),
                             "worst_r15_dino": min(rows[n]["ratio"]["dino"][15] for n in names), "worst_r15_siglip": min(rows[n]["ratio"]["siglip"][15] for n in names)}
        else:
            cands[str(w)] = {"seeds_run": [n for n in names if n in rows], "meets": False, "note": "seed 42 only (not the balance point)"}
    return rows, cands, nat


def e1_blocks():
    d = e1_data()
    if d is None:
        return {k: "E1 not run." for k in ("E1_SUMMARY", "E1_MAPS", "E1_TEXT", "E1_BASELINES", "E1_STRATA", "E1_CHECKS")}
    S = C.settings_by_sha(d["settings_sha256"])
    rows, cands, nat = e1_rule(d, S)
    M = d["maps"]; seeds = S["common"]["map_seeds"]
    out = {}
    met = any(v["meets"] for v in cands.values())
    L = [f"**Rule E1: {yes(met)}.** Settings hash `{d['settings_sha256'][:12]}…`. Ratios are over the best of three seeds of the pure maps (DINOv2 truth over w = 1.0, SigLIP 2 truth over w = 0.0); raw-space truth."]
    for w, v in cands.items():
        if "per_seed" in v:
            L.append(f"- w = {w}: {yes(v['meets'])}; worst seed B100 ratio DINOv2 {f(v['worst_r100_dino'])}, SigLIP 2 {f(v['worst_r100_siglip'])} (line 0.85); B15 ratio DINOv2 {f(v['worst_r15_dino'])}, SigLIP 2 {f(v['worst_r15_siglip'])} (flag below 0.75: `{v['worst_r15_dino'] < 0.75 or v['worst_r15_siglip'] < 0.75}`); caption_original six-room share at 150 rooms {f(v['worst_six150'], 2)}% (line 70.0).")
        else:
            r = rows.get(f"w{w}_s42")
            L.append(f"- w = {w}: seed 42 only (not chosen as the balance point, so not a candidate under the rule); seed 42 B100 ratio DINOv2 {f(r['ratio']['dino'][100]) if r else '—'}, SigLIP 2 {f(r['ratio']['siglip'][100]) if r else '—'}, six-room {f(r['six150_orig'], 2) if r else '—'}%.")
    bal = d.get("balance", {})
    if bal:
        L.append(f"- Balance point on seed 42 (min of the two B100 ratios): " + ", ".join(f"w = {k}: {f(v)}" for k, v in bal["min_ratio_by_w_seed42"].items()) + f"; w* = {bal['w_star']}.")
    # controls and baselines vs the rule
    ctrl = rows.get("ctrl-shuffled-fusion_s42")
    if ctrl:
        L.append(f"- Control `ctrl-shuffled-fusion` (w = 0.5, seed 42): B100 ratio DINOv2 {f(ctrl['ratio']['dino'][100])}, SigLIP 2 {f(ctrl['ratio']['siglip'][100])}, six-room {f(ctrl['six150_orig'], 2)}% — fails the rule `{not ctrl['clause']['meets']}` (fidelity clause fails `{not ctrl['clause']['fidelity']}`, text clause fails `{not ctrl['clause']['text']}`).")
    rnd = [M[n]["landing"]["ctrl-random-image|orig"]["150"]["six"]["mean"] for n in M if "ctrl-random-image|orig" in M[n]["landing"]]
    L.append(f"- Control `ctrl-random-text-place` (a random held-out image's place): six-room share at 150 rooms {f(min(rnd), 2)}–{f(max(rnd), 2)}% over maps — fails the text clause `{max(rnd) < 70.0}`.")
    for w0 in (0.0, 1.0):
        rr = [rows[f"w{w0}_s{s}"] for s in seeds if f"w{w0}_s{s}" in rows]
        if rr:
            L.append(f"- Baseline w = {w0} (pure {'SigLIP 2' if w0 == 0 else 'DINOv2'}), worst seed: B100 ratio DINOv2 {f(min(r['ratio']['dino'][100] for r in rr))}, SigLIP 2 {f(min(r['ratio']['siglip'][100] for r in rr))}; six-room {f(min((r['six150_orig'] for r in rr if r['six150_orig'] is not None), default=None), 2)}{'%' if w0 == 0 else ' (no SigLIP slice: no zero-translator route)'} — would meet the rule's clauses if it were a candidate `{all(r['clause']['meets'] for r in rr)}`.")
    # A2: fusion worth
    fw = fusion_worth(d, S, rows)
    if fw:
        L.append(f"- **A2 condition, what fusion buys over w = 0 (\"only worth having if\"): {yes(fw['met'])}.** Fused w* = {fw['w']} worst-seed DINOv2-truth B100 minus w = 0 best seed: {f(fw['gain_dino_b100'], 2)} pts against a seed spread of {f(fw['spread'], 2)} pts (beats it `{fw['beats_spread']}`); caption_original six-room, fused worst seed minus w = 0 best seed: {f(fw['text_diff'], 2)} pts (within 2 points `{fw['text_within']}`).")
    out["E1_SUMMARY"] = "\n".join(L)
    # maps table
    T = ["| Map | DINOv2 truth B15 / B100 / B400 | ratio 15 / 100 / 400 | SigLIP 2 truth B15 / B100 / B400 | ratio 15 / 100 / 400 | centred-truth B100 (DINOv2 / SigLIP 2) | caption_original six-room 150 / 2,000 | wall s |",
         "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name in sorted(M, key=lambda n: (M[n].get("pca", False), n.startswith("ctrl"), M[n].get("w", 9), M[n].get("seed", 0))):
        r = M[name]; t = r["truth"]; ra = rows[name]["ratio"]
        lz = r["landing"].get("zero-translator|orig")
        T.append(f"| `{name}` | {t['dino_raw']['k15']['mean']:.2f} / {t['dino_raw']['k100']['mean']:.2f} / {t['dino_raw']['k400']['mean']:.2f} | {ra['dino'][15]:.3f} / {ra['dino'][100]:.3f} / {ra['dino'][400]:.3f} | "
                 f"{t['siglip_raw']['k15']['mean']:.2f} / {t['siglip_raw']['k100']['mean']:.2f} / {t['siglip_raw']['k400']['mean']:.2f} | {ra['siglip'][15]:.3f} / {ra['siglip'][100]:.3f} / {ra['siglip'][400]:.3f} | "
                 f"{t['dino_centered']['k100']['mean']:.2f} / {t['siglip_centered']['k100']['mean']:.2f} | "
                 + (f"{lz['150']['six']['mean']:.2f} / {lz['2000']['six']['mean']:.2f}" if lz else "— (no slice)") + f" | {f(r.get('wall_s'), 0)} |")
    out["E1_MAPS"] = "\n".join(T)
    # text landing detail per map: room, six, distance
    T = ["| Map | Route | room 150 | six-room 150 | room 2,000 | six-room 2,000 | median / p90 distance (radii, 150) |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for name in sorted(M):
        for hk, v in M[name]["landing"].items():
            if hk.startswith("zero-translator") or hk.startswith("retrieve") or hk.startswith("mixed") or hk.startswith("ctrl"):
                T.append(f"| `{name}` | `{hk.replace('|', ' / ')}` | {ci(v['150']['room'])} | {ci(v['150']['six'])} | {ci(v['2000']['room'])} | {ci(v['2000']['six'])} | {f(v['150']['dist_median_radii'], 2)} / {f(v['150']['dist_p90_radii'], 2)} |")
    out["E1_TEXT"] = "\n".join(T)
    out["E1_BASELINES"] = baselines_block(d, S)
    # strata
    T = ["| Map | Route | " + " | ".join(k for k in next(iter(M.values()))["landing"]["retrieve|orig"]["strata_150"]) + " |"]
    keys = list(next(iter(M.values()))["landing"]["retrieve|orig"]["strata_150"])
    T.append("| --- | --- | " + " | ".join("---" for _ in keys) + " |")
    for name in sorted(M):
        for hk, v in M[name]["landing"].items():
            if "strata_150" in v:
                T.append(f"| `{name}` | `{hk.replace('|', ' / ')}` | " + " | ".join(f"{v['strata_150'][k]['six']:.1f} (n={v['strata_150'][k]['n']:,})" if v['strata_150'][k].get('n') else "—" for k in keys) + " |")
    out["E1_STRATA"] = "Six-room share at 150 rooms (%), caption_original, by source and by word count.\n\n" + "\n".join(T)
    # checks: retrieval reproduction, flatness on real maps, bytes, PCA
    rc = d.get("retrieve_check", {})
    L = [f"- Retrieval reproduction: SigLIP 2 top-1 identical to round 6's stored list for {pct(rc.get('top1_equal_round6_share_orig'), 2)} of caption_original queries; top-1 is the own image for {pct(rc.get('top1_own_image_orig'), 2)} (caption_original) and {pct(rc.get('top1_own_image_florence'), 2)} (Florence)."]
    for name in ("w0.0_s42", "w0.5_s42", "w0.25_s42", "pca768_w0.5_s42"):
        fl = M.get(name, {}).get("flatness")
        if fl:
            L.append(f"- A2 flatness on `{name}`: caption_original text top-1 minus top-15 cosine median {f(fl['orig']['text_gap_median'])} vs held-out image queries {f(fl['orig']['image_gap_median'])} (ratio {f(fl['orig']['text_gap_median'] / max(fl['orig']['image_gap_median'], 1e-9))}; flat below 0.25 `{fl['orig']['text_gap_median'] < 0.25 * fl['orig']['image_gap_median']}`); text top-1 cosine median {f(fl['orig']['text_cos1_median'])}, image {f(fl['orig']['image_cos1_median'])}.")
    k = int(S["e1"]["k_fine"])
    nrows = int(next(iter(M.values()))["rooms"]["150"].get("n", 0)) if False else None
    sp = np.load(R / "e0" / "e1_split.npz")
    L.append(f"- Query-time bytes (fp16): fused map's SigLIP centroid slices {f(k * 1152 * 2 / 1024 ** 2, 1)} MiB ({f(k)} x 1,152) plus fine positions {f(k * 3 * 4 / 1024 ** 2, 2)} MiB; retrieve-then-highlight needs one SigLIP 2 vector per image: {f(len(sp['ref']) * 1152 * 2 / 1024 ** 3, 2)} GiB for this map's rows, {f(100000 * 1152 * 2 / 1024 ** 2, 1)} MiB for round 6's 100,000-image gallery; round 6's translator {f(sum((R.parent / 'plato-20261126-r6' / 'h1' / 'ckpt' / f'mixed_cos_s{s}.pt').stat().st_size for s in (42,)) / 1024 ** 2, 1)} MiB per checkpoint plus a Qwen3 text encoder.")
    if "pca" in d:
        L.append(f"- PCA-768 of x(w*): explained variance share {f(d['pca']['explained_variance_share'], 4)} (fit on the freeze's 500,000 map rows).")
    out["E1_CHECKS"] = "\n".join(L)
    return out


def fusion_worth(d, S, rows):
    seeds = S["common"]["map_seeds"]
    M = d["maps"]
    w = d.get("balance", {}).get("w_star")
    if w is None:
        return None
    fn = [f"w{w}_s{s}" for s in seeds]; zn = [f"w0.0_s{s}" for s in seeds]
    if not all(n in M for n in fn + zn):
        return None
    fd = [M[n]["truth"]["dino_raw"]["k100"]["mean"] for n in fn]; zd = [M[n]["truth"]["dino_raw"]["k100"]["mean"] for n in zn]
    spread = max(max(fd) - min(fd), max(zd) - min(zd))
    ft = [M[n]["landing"]["zero-translator|orig"]["150"]["six"]["mean"] for n in fn]; zt = [M[n]["landing"]["zero-translator|orig"]["150"]["six"]["mean"] for n in zn]
    g = min(fd) - max(zd)
    td = min(ft) - max(zt)
    return {"w": w, "gain_dino_b100": g, "spread": spread, "beats_spread": g > spread, "text_diff": td, "text_within": td >= -S["e1"]["fusion_worth"]["text_within_pts"],
            "met": bool(g > spread and td >= -S["e1"]["fusion_worth"]["text_within_pts"])}


def baselines_block(d, S):
    """Fused (w*, worst seed) minus each same-map baseline (best configuration), paired bootstrap CIs."""
    from experiments.embedding_push_20261126.ep_core import paired_diff
    M = d["maps"]; seeds = S["common"]["map_seeds"]
    w = d.get("balance", {}).get("w_star")
    if w is None:
        return "—"
    fn = [f"w{w}_s{s}" for s in seeds if f"w{w}_s{s}" in M]
    if not fn:
        return "—"
    worst = min(fn, key=lambda n: M[n]["landing"]["zero-translator|orig"]["150"]["six"]["mean"])
    n_boot = int(S["common"]["n_boot"])
    L = [f"Fused map w = {w}, worst seed `{worst}` (zero-translator caption_original), minus each baseline's best configuration; paired bootstrap over the scored rows ({n_boot} resamples). Positive = fused better.", "",
         "| Baseline (route on map) | rooms | baseline six-room | fused six-room | fused − baseline, pts [95% CI] |", "| --- | --- | --- | --- | --- |"]
    pf = np.load(R / "e1" / "perq" / f"{worst}.npz")
    cand = {"translator `mixed-trained` on the pure DINOv2 map (w = 1.0)": [(f"w1.0_s{s}", f"mixed-trained-s{t}__orig") for s in seeds for t in (42, 43, 44)],
            "retrieve-then-highlight on the pure DINOv2 map (w = 1.0)": [(f"w1.0_s{s}", "retrieve__orig") for s in seeds],
            f"retrieve-then-highlight on the fused map (w = {w})": [(n, "retrieve__orig") for n in fn],
            "zero-translator on the pure SigLIP 2 map (w = 0.0)": [(f"w0.0_s{s}", "zero-translator__orig") for s in seeds],
            "retrieve-then-highlight on the pure SigLIP 2 map (w = 0.0)": [(f"w0.0_s{s}", "retrieve__orig") for s in seeds]}
    for label, opts in cand.items():
        for K_ in (150, 2000):
            best, bv = None, -1
            for mname, key in opts:
                pp = R / "e1" / "perq" / f"{mname}.npz"
                if not pp.exists():
                    continue
                z = np.load(pp)
                kk = f"{key}__{K_}"
                if kk in z.files and z[kk].mean() > bv:
                    bv, best = z[kk].mean(), (mname, z[kk])
            if best is None:
                continue
            fa = pf[f"zero-translator__orig__{K_}"]
            dd = paired_diff(fa.astype(np.float64), best[1].astype(np.float64), n_boot)
            L.append(f"| {label} (best: `{best[0]}`) | {K_:,} | {100 * bv:.2f}% | {100 * fa.mean():.2f}% | {dd['diff_mean']:+.2f} [{dd['ci_low']:+.2f}, {dd['ci_high']:+.2f}] |")
    return "\n".join(L)


# ---------------------------------------------------------------------------------------------
# E4
# ---------------------------------------------------------------------------------------------
def e4_blocks():
    out = {}
    emb = load("e4/embed_results.json")
    rows = []
    for arm in ("fw120", "fw500"):
        d = load(f"e4/{arm}/e4a_results.json")
        if d is None or "rule" not in d:
            out[f"E4A_{arm.upper()}"] = f"E4a {arm} not run."
            continue
        S = C.settings_by_sha(d["settings_sha256"])
        r = d["rule"]; w = r["worst"]
        rows.append((arm, d, r))
        L = [f"**{('Production arm (MiniLM, 120-token)' if arm == 'fw120' else 'Favourable arm (Jina, 500-token)')}: keep-fine meets round 3's U3 at the owner's line (kept150 >= 0.75) on every seed: {yes(w['meets'])}; at the 0.80 line: {yes(w['meets_at_080'])}.** "
             f"{f(d['n_ref'])} map rows, {f(d['n_query'])} queries, {f(d['k_fine'])} fine centroids ({f(d['rows_per_centroid'], 1)} rows per centroid). Worst seed: ratio15 {f(w['ratio15'])}, ratio100 {f(w['ratio100'])}, rows kept (150) {f(w['room_kept150'])}, median move {f(w['move_median'], 2)} radii. "
             f"Control (shuffled membership) fails quality `{r['control_fails_quality']}`; native-aligned fails stability `{r['native_aligned_fails_stability']}`; the unchanged A map fails the rule `{r['a_map_fails']}` (it keeps every row by construction, so it can fail only on quality).", "",
             "| Arm | B15 | B100 | B400 | ratio 15 / 100 / 400 | A15 | A100 | rows kept 150 / 2,000 | median move (150) | p90 move (150) | 5-NN rooms kept 150 |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        nat = r["native_denominator"]
        for nm, a in d["arms"].items():
            b = a["B_truth"]; st = a.get("stability")
            L.append(f"| `{nm}` | {b['k15']['mean']:.2f} | {b['k100']['mean']:.2f} | {b['k400']['mean']:.2f} | {b['k15']['mean'] / nat['k15']:.3f} / {b['k100']['mean'] / nat['k100']:.3f} / {b['k400']['mean'] / nat['k400']:.3f} | "
                     f"{a['A_truth']['k15']['mean']:.2f} | {a['A_truth']['k100']['mean']:.2f} | " + (f"{st['150']['room_kept']:.3f} / {st['2000']['room_kept']:.3f} | {st['150']['move_median_radii']:.2f} | {st['150']['move_p90_radii']:.2f} | {st['150']['nn5_rooms_kept']:.3f} |" if st else "— | — | — | — |"))
        L.append("")
        L.append("| Map-A seed | centroids kept / empty | members median | swap wall s | native rebuild wall s | process max RSS GiB |")
        L.append("| --- | --- | --- | --- | --- | --- |")
        for s, ps_ in d["per_seed"].items():
            ki = ps_.get("keep_fine_info", {})
            L.append(f"| {s} | {f(ki.get('centroids_kept'))} / {f(ki.get('centroids_empty'))} | {f(ki.get('members_median'), 1)} | {f(ki.get('swap_wall_s'), 0)} | {f(ki.get('native_rebuild_wall_s'), 0)} | {f(ki.get('process_max_rss_gib'), 1)} |")
        out[f"E4A_{arm.upper()}"] = "\n".join(L)
        # E4c
        L = ["| Map-A seed | rooms | share Jaccard >= 0.80 | share shift < 0.25 radii | share top-10 exemplars >= 50% | median Jaccard | median shift (radii) | median exemplar overlap |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for s, ps_ in d["per_seed"].items():
            for K_, v in ps_.get("e4c", {}).items():
                L.append(f"| {s} | {int(K_):,} | {pct(v['share_jaccard_ge_line'], 1)} | {pct(v['share_shift_lt_line'], 1)} | {pct(v['share_exemplars_ge_line'], 1)} | {f(v['jaccard_median'])} | {f(v['shift_median_radii'], 2)} | {f(v['exemplar_overlap_median'], 2)} |")
        out[f"E4C_{arm.upper()}"] = "\n".join(L)
    if emb:
        L = []
        for arm in ("fw120", "fw500"):
            if arm in emb:
                e = emb[arm]
                L.append(f"- Nomic v1.5 on the first {f(e['rows'])} {arm} rows: {f(e['seconds'] / 3600, 2)} h at {f(e['rows_per_s'], 0)} rows/s (batch {e['batch_size']}).")
        if "fw500_reuse" in emb:
            r_ = emb["fw500_reuse"]
            L.append(f"- fw500: {f(r_['rows_from_round1_cache'])} of the rows are round 1's saved Nomic vectors (same model and settings), reused instead of re-embedded; a fresh embedding of {f(r_['fresh_vs_cache_rows'])} of them matches the cache at min cos {f(r_['cos_min'], 6)} (line 0.999, passed `{r_['passed']}`). The throughput above counts reused rows.")
        if "fw500_alignment_vs_round1" in emb:
            a = emb["fw500_alignment_vs_round1"]
            L.append(f"- Row-alignment check (fw500; for the reused rows it is tautological, the fresh-vs-cache line above is the real check): new Nomic vectors at round 1's reference rows mapped into this campaign's numbering vs round 1's saved Nomic, {f(a['rows'])} rows: min cos {f(a['cos_min'], 6)}, unmapped {f(a['unmapped'])}; passed `{a['passed']}`.")
        out["E4_EMBED"] = "\n".join(L)
    else:
        out["E4_EMBED"] = "Not run."
    # E4b
    b = load("e4/e4b/e4b_results.json")
    if b is None or "rule" not in b:
        out["E4B"] = "E4b not run."
    else:
        rr = b["rule"]; rule = C.settings_by_sha(b["settings_sha256"])["e4"]["rule"]
        L = [f"**E4b clause (surgery composition, every seed, both batches): {yes(rr['meets'])}.** Control (arrivals on 15 random centroids) ratio15 / ratio100 {f(rr['control_ratio']['k15'])} / {f(rr['control_ratio']['k100'])} — fails `{rr['control_fails']}`.", "",
             "| Seed | Batch | arrivals B15 / B100 | native B15 / B100 (best seed) | ratio 15 / 100 | pre-existing Δ15 / Δ100 (pts) | arrivals on new centroids | familiar rows on new centroids (false minting) | new fine / coarse | clause |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        natS = rr["native_same_denominator"]
        for s, v in b["seeds"].items():
            pv = rr["per_seed"][s]
            for bat, key, natd in (("same distribution", "same", natS), ("new territory", "topical", None)):
                x = v[key]
                nd = natd or {kk: max(q[kk]["mean"] for q in x["native"].values()) for kk in ("k15", "k100")}
                ratio = pv["same_ratio"] if key == "same" else pv["topical_ratio"]
                cl = pv["same"] if key == "same" else pv["topical"]
                L.append(f"| {s} | {bat} | {x['arrivals']['k15']['mean']:.2f} / {x['arrivals']['k100']['mean']:.2f} | {nd['k15']:.2f} / {nd['k100']:.2f} | {ratio['k15']:.3f} / {ratio['k100']:.3f} | "
                         f"{x['existing_delta_pts']['k15']:+.2f} / {x['existing_delta_pts']['k100']:+.2f} | {pct(x['arrivals_on_new'], 2)} | {pct(x['familiar_on_new'], 2)} | {x['new_fine']:,} / {x['new_coarse']:,} | "
                         f"arrivals `{cl['arrivals']}`, existing `{cl['existing']}`, minting `{cl['minting']}` |")
        tp = next(iter(b["seeds"].values()))["topical"]
        L.append("")
        L.append(f"New-territory batch per seed: {f(tp['withheld_coarse'])} coarse centroids withheld, {f(tp['n_arriving'])} arriving rows, {f(tp['n_native'])} rows kept in the map (seed {next(iter(b['seeds']))}). Same-distribution batch: {f(b['same_dist_rows']['n'])} rows drawn from {f(b['same_dist_rows']['candidates'])} candidates.")
        out["E4B"] = "\n".join(L)
    # E4 rule per arm
    L = ["| Arm | E4a (U3, kept150 >= 0.75) worst seed | E4a at 0.80 | E4b, both batches (frozen reading, decides) | E4b, same-distribution batch only (reading without A3's added batch) | Rule E4 | Rule E4 at 0.80 | Rule E4, same-distribution reading |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    e4b_met = (b is not None and "rule" in b and b["rule"]["meets"])
    e4b_same = (b is not None and "rule" in b and all(v["same"]["meets"] for v in b["rule"]["per_seed"].values()))
    for arm, d, r in rows:
        L.append(f"| {arm} ({'production' if arm == 'fw120' else 'favourable'}) | {yes(r['worst']['meets'])} | {yes(r['worst']['meets_at_080'])} | {yes(e4b_met) if b else 'not run'} | {yes(e4b_same) if b else 'not run'} | {yes(r['worst']['meets'] and e4b_met)} | {yes(r['worst']['meets_at_080'] and e4b_met)} | {yes(r['worst']['meets'] and e4b_same)} |")
    out["E4_RULE"] = "\n".join(L)
    return out


# ---------------------------------------------------------------------------------------------
# E3
# ---------------------------------------------------------------------------------------------
def e3_blocks():
    d = load("e3/e3_results.json")
    if d is None:
        return {k: "E3 not run." for k in ("E3_D1", "E3_D5", "E3_D6", "E3_READING")}
    out = {}
    L = ["| Configuration (map A seed 42) | rows | jumpers | stayers | room changed | feature | jumper median [IQR] | stayer median [IQR] | AUROC (jumper vs stayer) | rank-biserial | logistic (3 features) test AUROC |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name, r in d["configs"].items():
        dd = r["diag1"]
        for i, k in enumerate(dd["logistic_features"]):
            v = dd[k]
            L.append(f"| `{name}` | {f(r['n']) if i == 0 else ''} | {pct(r['jumper_share'], 1) if i == 0 else ''} | {pct(r['stayer_share'], 1) if i == 0 else ''} | {pct(r['room_changed_share'], 1) if i == 0 else ''} | {k} | {v['jumper_median']:.4f} [{v['jumper_iqr'][0]:.4f}, {v['jumper_iqr'][1]:.4f}] | {v['stayer_median']:.4f} [{v['stayer_iqr'][0]:.4f}, {v['stayer_iqr'][1]:.4f}] | {v['auroc']:.3f} | {v['rank_biserial']:+.3f} | {f(dd['logistic_test_auroc']) if i == 0 else ''} |")
    out["E3_D1"] = "\n".join(L)
    L = ["| Map A, targets | jumpers (first / second) | both | Jaccard | Jaccard if independent | lift over chance |", "| --- | --- | --- | --- | --- | --- |"]
    for k, v in d.get("diag5", {}).items():
        a = v.get("jumpers_qwen3", v.get("jumpers_a")); b_ = v.get("jumpers_nomic", v.get("jumpers_b"))
        L.append(f"| `{k}`{' (extra)' if v.get('extra') else ''} | {f(a)} / {f(b_)} | {f(v['both'])} | {f(v['jaccard'])} | {f(v['chance_jaccard'])} | {f(v['lift'], 2)} |")
    out["E3_D5"] = "\n".join(L)
    L = ["| Configuration | overlap rows (shard 0, first 10,000) | jumpers / stayers | 1 − mean pairwise token cos, jumper / stayer median | AUROC | 1 − PCA1 share, jumper / stayer median | AUROC |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for k, v in d.get("diag6", {}).items():
        L.append(f"| `{k}` | {f(v['rows_overlap'])} | {f(v['jumpers'])} / {f(v['stayers'])} | {v['dispersion_jumper_median']:.4f} / {v['dispersion_stayer_median']:.4f} | {v['dispersion_auroc']:.3f} | {v['pca1_resid_jumper_median']:.4f} / {v['pca1_resid_stayer_median']:.4f} | {v['pca1_resid_auroc']:.3f} |")
    out["E3_D6"] = "\n".join(L)
    L = []
    for i, e in enumerate(d.get("reading_aid", []), 1):
        esc = lambda s: s.replace("\n", " ").replace("|", "/")  # noqa: E731
        L.append(f"{i}. `{e['config']}` row {e['row']:,}, moved {e['move_radii']:.1f} radii, room {e['old_room']} → {e['new_room']}.  \n   > {esc(e['excerpt'])}  \n   Old room: " + " · ".join(f"“{esc(x)[:120]}”" for x in e["old_room_reps"]) + "  \n   New room: " + " · ".join(f"“{esc(x)[:120]}”" for x in e["new_room_reps"]))
    out["E3_READING"] = "\n".join(L) or "—"
    return out


# ---------------------------------------------------------------------------------------------
# E2
# ---------------------------------------------------------------------------------------------
def e2_blocks():
    d = load("e2/e2_results.json")
    emb = load("e2/embed_results.json")
    out = {}
    if d is None or "rule_e2" not in d:
        out["E2_SUMMARY"] = "E2 not run."; out["E2_TABLE"] = "—"; out["E2_DIAG"] = "—"
        return out
    r = d["rule_e2"]
    L = [f"**Rule E2 (both directions of at least one within-family pair, thumbnail-matched, kept150 >= 0.75): {yes(r['met'])}; at the 0.80 line: {yes(r['met_at_080'])}.** Controls (shuffled membership) fail quality on every direction `{r['controls_fail_quality']}`; native-aligned fails stability on every direction `{r['native_aligned_fail_stability']}`."]
    for pk, v in r["pairs"].items():
        L.append(f"- `{pk.replace('|', ' / ')}`: upgrade (large onto small map) {yes(v['up'])}, downgrade {yes(v['down'])}; both `{v['both']}` (at 0.80 `{v['both_at_080']}`).")
    if emb:
        L.append(f"- Implementation checks: " + "; ".join(f"{m} min cos {f(v['cos_min'], 4)} vs {v['vs']} (line 0.999 `{v['passed']}`)" for m, v in emb.get("impl_checks", {}).items()) + ".")
        if emb.get("skipped"):
            L.append(f"- Skipped models: {emb['skipped']}.")
    out["E2_SUMMARY"] = "\n".join(L)
    T = ["| Direction | arm | worst seed ratio15 / ratio100 | rows kept 150 (worst) | median move (worst) | meets (0.75) | meets (0.80) | per seed ratio15 / ratio100 / kept150 | ratio400 / kept2000 / p90 move (seed 42) |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for nm, v in d["directions"].items():
        w = v["rule"]["worst"]; ps_ = v["rule"]["per_seed"]
        s42 = ps_.get("42", {})
        T.append(f"| `{nm}` | {v['arm']} | {f(w['ratio15'])} / {f(w['ratio100'])} | {f(w['room_kept150'])} | {f(w['move_median'], 2)} | {yes(w['meets'])} | {yes(w['meets_at_080'])} | "
                 + "; ".join(f"{s}: {p['ratio15']:.3f} / {p['ratio100']:.3f} / {p['room_kept150']:.3f}" for s, p in ps_.items()) + f" | {f(s42.get('ratio400'))} / {f(s42.get('room_kept2000'))} / {f(s42.get('move_p90'), 2)} |")
    T.append("")
    T.append("| Direction | control ratio15 / ratio100 (seed 42) | native-aligned rows kept 150 (max over seeds) | unchanged A map ratio15 / ratio100 (worst) |")
    T.append("| --- | --- | --- | --- |")
    for nm, v in d["directions"].items():
        c_ = v["arms"]["ctrl-shuffled-membership@A42"]["line"]
        na = max(a["line"]["room_kept150"] for k, a in v["arms"].items() if k.startswith("native-aligned"))
        am = [v["arms"][f"A-map-s{s}"]["line"] for s in (42, 43, 44)]
        T.append(f"| `{nm}` | {f(c_['ratio15'])} / {f(c_['ratio100'])} | {f(na)} | {f(min(a['ratio15'] for a in am))} / {f(min(a['ratio100'] for a in am))} |")
    out["E2_TABLE"] = "\n".join(T)
    T = ["| Pair | neighbour agreement @15 | @1% of pool | AMI cross / seed ceiling | linear CKA |", "| --- | --- | --- | --- | --- |"]
    for k, v in d.get("diagnostics", {}).items():
        T.append(f"| `{k.replace('|', ' / ')}` | {f(v['nbr15'])} | {f(v['nbr1pct'])} (k = {v['k_1pct']:,}) | {f(v['ami_ratio'])} | {f(v['cka'])} |")
    out["E2_DIAG"] = "\n".join(T)
    return out


# ---------------------------------------------------------------------------------------------
# Resources
# ---------------------------------------------------------------------------------------------
def resources_block():
    S, _ = C.load_settings(log_it=False)
    lines = [json.loads(x) for x in C.LEDGER.read_text().splitlines() if x.strip()] if C.LEDGER.exists() else []
    gpu = sum(r.get("gpu_h", 0) for r in lines if r.get("accounting") == "lease")
    wait = sum(r.get("wait_h", 0) for r in lines if r.get("accounting") == "lease_wait")
    peak = max([r.get("peak_vram_gb", 0) for r in lines if r.get("accounting") == "lease"] or [0])
    cpu = C.cpu_used_h()
    disk = C.dir_size_gib(R)
    hf = C.dir_size_gib(Path("/data/hf/hub/models--openai--clip-vit-large-patch14"))
    import shutil
    since = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(C.start_epoch()))
    k = subprocess.run(["journalctl", "-k", "--utc", "--since", since, "--no-pager", "-q"], capture_output=True, text=True).stdout
    alerts = sum(1 for l in k.splitlines() if any(x in l.lower() for x in ("nvidia_uvm", "soft lockup", "general protection")))
    L = [f"Measured {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}.", "", "| Resource | Used | Limit |", "| --- | ---: | ---: |",
         f"| GPU stage-hours (lease wall time) | {gpu:.3f} h | {S['limits']['gpu_stage_hours']} h |",
         f"| Waiting for the lease (not GPU time) | {wait:.3f} h | — |",
         f"| CPU core-hours (systemd units, journal 'Consumed … CPU time'; interactive helpers not counted) | {cpu:.3f} h | {S['limits']['cpu_core_hours']} h |",
         f"| Peak VRAM, in-process torch | {peak:.2f} GiB | {S['limits']['vram_cap_gib']} GiB |",
         f"| Campaign directory | {disk:.3f} GiB | {S['limits']['disk_gib']} GiB |",
         f"| Model cache added (openai/clip-vit-large-patch14; facebook/dinov2-base was already cached) | {hf:.2f} GiB | {S['limits']['hf_cache_gib']} GiB |",
         f"| /data2 free | {shutil.disk_usage('/data2').free / 1024 ** 3:.0f} GiB | >= 150 GiB |",
         f"| /data free | {shutil.disk_usage('/data').free / 1024 ** 3:.0f} GiB | >= 100 GiB |",
         f"| Wall clock (from the campaign start) | {C.wall_h():.2f} h | {S['limits']['wall_clock_hours']} h |",
         f"| Kernel alert lines (nvidia_uvm / soft lockup / general protection) | {alerts} | 0 |"]
    by = {}
    for r in lines:
        if r.get("accounting") == "lease":
            by[r["step"]] = by.get(r["step"], 0) + r["gpu_h"]
    L.append("")
    L.append("GPU by lease: " + ", ".join(f"`{k.replace('lease:', '')}` {v:.3f} h" for k, v in by.items()) + ".")
    return "\n".join(L)




# ---------------------------------------------------------------------------------------------
# Report: decisions across E1 / E2 / E4 (misses first)
# ---------------------------------------------------------------------------------------------
def report_block():
    rows = []
    d = e1_data()
    if d is not None:
        S = C.settings_by_sha(d["settings_sha256"])
        r1, cands, _ = e1_rule(d, S)
        met = any(v["meets"] for v in cands.values())
        ws = d.get("balance", {}).get("w_star")
        v = cands.get(str(ws), {})
        ctrl = r1.get("ctrl-shuffled-fusion_s42")
        z = [r1[f"w0.0_s{s}"] for s in S["common"]["map_seeds"] if f"w0.0_s{s}" in r1]
        rows.append((met, "E1 (fused DINOv2 + SigLIP 2 map: B100 ratios >= 0.85 on both truths AND caption_original six-room >= 70% at 150 rooms, some w, every seed)",
                     f"w* = {ws}: worst seed B100 ratio DINOv2 {f(v.get('worst_r100_dino'))}, SigLIP 2 {f(v.get('worst_r100_siglip'))}; B15 ratio {f(v.get('worst_r15_dino'))} / {f(v.get('worst_r15_siglip'))}; six-room {f(v.get('worst_six150'), 2)}%",
                     f"shuffled fusion fails `{bool(ctrl and not ctrl['clause']['meets'])}`; pure SigLIP 2 map fails (DINOv2 B100 ratio {f(min(x['ratio']['dino'][100] for x in z)) if z else '—'}) `{bool(z and not all(x['clause']['meets'] for x in z))}`; pure DINOv2 map fails `True` (no text slice)"))
        fw = fusion_worth(d, S, r1)
        if fw:
            rows.append((fw["met"], "E1 / A2 condition (fused beats w = 0 on DINOv2-truth B100 by more than the seed spread AND text within 2 points of w = 0)",
                         f"gain {f(fw['gain_dino_b100'], 2)} pts vs spread {f(fw['spread'], 2)}; text difference {f(fw['text_diff'], 2)} pts", "—"))
    b = load("e4/e4b/e4b_results.json")
    e4b = b["rule"] if b is not None and "rule" in b else None
    for arm in ("fw120", "fw500"):
        a = load(f"e4/{arm}/e4a_results.json")
        if a is None or "rule" not in a:
            rows.append((False, f"E4 {arm}", "not run", "—"))
            continue
        r = a["rule"]; w = r["worst"]
        both = bool(w["meets"] and e4b and e4b["meets"]); both80 = bool(w["meets_at_080"] and e4b and e4b["meets"])
        lab = "production arm, MiniLM 120-token, decides (A3)" if arm == "fw120" else "favourable arm, Jina 500-token (reference; E0 Jina min line missed)"
        rows.append((both, f"E4 {lab}: E4a U3 at kept150 >= 0.75 AND E4b",
                     f"E4a worst seed ratio15 {f(w['ratio15'])}, ratio100 {f(w['ratio100'])}, kept150 {f(w['room_kept150'])}, median move {f(w['move_median'], 2)} (E4a {yes(w['meets'])}; at 0.80 {yes(w['meets_at_080'])}, rule E4 at 0.80 {yes(both80)}); E4b {yes(bool(e4b and e4b['meets'])) if e4b else 'not run'} (same-distribution batch alone {yes(bool(e4b and all(v['same']['meets'] for v in e4b['per_seed'].values()))) if e4b else '—'}; new-territory arrivals worst ratio15 / ratio100 {f(min(v['topical_ratio']['k15'] for v in e4b['per_seed'].values())) if e4b else '—'} / {f(min(v['topical_ratio']['k100'] for v in e4b['per_seed'].values())) if e4b else '—'})",
                     f"shuffled membership fails quality `{r['control_fails_quality']}`; native-aligned fails stability `{r['native_aligned_fails_stability']}`" + (f"; random-centroid arrivals fail `{e4b['control_fails']}`" if e4b else "")))
    e2 = load("e2/e2_results.json")
    if e2 is not None and "rule_e2" in e2:
        r = e2["rule_e2"]
        rows.append((r["met"], "E2 (keep-fine within a vision family, both directions of one pair, thumbnail-matched, kept150 >= 0.75)",
                     "; ".join(f"{k.replace('|', ' / ')}: up {yes(v['up'])}, down {yes(v['down'])}" for k, v in r["pairs"].items()) + f"; at 0.80 {yes(r['met_at_080'])}",
                     f"shuffled fails quality `{r['controls_fail_quality']}`; native-aligned fails stability `{r['native_aligned_fail_stability']}`"))
    else:
        rows.append((False, "E2", "not run", "—"))
    rows.sort(key=lambda x: x[0])
    L = ["| Rule | Outcome | Key numbers (worst seed) | Controls / baselines |", "| --- | --- | --- | --- |"]
    for met, name, nums, ctrl in rows:
        out = "not run" if nums == "not run" else yes(met)
        L.append(f"| {name} | {out} | {nums} | {ctrl} |")
    return "\n".join(L)


# ---------------------------------------------------------------------------------------------
def check_block():
    d = load("check_cpu.json")
    if d is None or "e4a" not in d:
        return "Not run."
    e = d["e4a"]
    L = [f"Separately written CPU check (`ep_check_cpu.py`: numpy matrix products for exact Nomic truth, scipy cKDTree for 3D neighbours and for rooms, scikit-learn k-means for the 150-room cut; shares only the saved coordinates and the saved membership with the GPU pipeline) on the production arm, map-A seed {e['seed']}, keep-fine:", "",
         "| Number | CPU check | Stored by `e4_scale.py` |", "| --- | ---: | ---: |",
         f"| B15 | {e['B15_cpu']:.4f} | {e['B15_stored']:.4f} |", f"| B100 | {e['B100_cpu']:.4f} | {e['B100_stored']:.4f} |",
         f"| rows kept (150) | {e['kept150_cpu']:.4f} | {e['kept150_stored']:.4f} |", "",
         f"Largest difference: {max(abs(e['B15_cpu'] - e['B15_stored']), abs(e['B100_cpu'] - e['B100_stored']), 100 * abs(e['kept150_cpu'] - e['kept150_stored'])):.4f} points."]
    return "\n".join(L)


def all_blocks() -> dict[str, str]:
    b = {"E0_TABLE": e0_block(), "RESOURCES": resources_block(), "REPORT_DECISIONS": report_block(), "CHECK_CPU": check_block()}
    b.update(e1_blocks()); b.update(e4_blocks()); b.update(e3_blocks()); b.update(e2_blocks())
    return b


def fill(text: str, blocks: dict[str, str]) -> str:
    def rep(m):
        name = m.group(1)
        if name not in blocks:
            return m.group(0)
        return f"<!-- BEGIN EP_TABLES {name} -->\n{blocks[name]}\n<!-- END EP_TABLES {name} -->"
    return re.sub(r"<!-- BEGIN EP_TABLES (\w+) -->.*?<!-- END EP_TABLES \1 -->", rep, text, flags=re.S)


def main() -> int:
    blocks = all_blocks()
    for p in sorted(PAGES.glob("*.md")) + [Path("/home/enjalot/code/latent-labs/logs/process/2026-11-26_embedding-push.md")]:
        if not p.exists():
            continue
        t = p.read_text()
        n = fill(t, blocks)
        if n != t:
            p.write_text(n)
            print("updated", p.name)
    (R / "tables-blocks.json").write_text(json.dumps(blocks, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
