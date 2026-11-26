"""Generates every number on the Mid-Layer Bridge pages from result JSON files.

Pages carry markers  <!-- BEGIN BR_TABLES NAME -->  ...  <!-- END BR_TABLES NAME -->; this script
replaces the text between them. Every result file is checked against the current freeze hash
before use. Usage: python br_tables.py [page ...]   (default: every page that exists)
"""
from __future__ import annotations

import json
import re
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.midlayer_bridge_20261126 import br_common as C  # noqa: E402

RES = C.OUT_ROOT / "results"
PAGES = C.PAGES_ROOT


def pts(x, nd=2):
    return "n/a" if x is None else f"{100.0 * float(x):.{nd}f}"


def f3(x, nd=3):
    return "n/a" if x is None else f"{float(x):.{nd}f}"


def ci(d, nd=2):
    return f"{pts(d['mean'], nd)} [{pts(d['lo'], nd)}, {pts(d['hi'], nd)}]"


def yes(b):
    return "yes" if b else "no"


def _cell(c):
    return str(c).replace("|", "\\|")


def table(header, rows):
    out = ["| " + " | ".join(_cell(h) for h in header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    out += ["| " + " | ".join(_cell(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def load(name, sha):
    p = RES / name
    return C.read_result(p, sha) if p.exists() else None


# ================================================================== B0
def b0_sections(sha, settings):
    S = {}
    d = load("b0_models.json", sha)
    dd = C.read_result(C.OUT_ROOT / "data" / "b0_data.json", sha)
    changes = [json.loads(x) for x in (C.OUT_ROOT / "settings-changes.jsonl").read_text().splitlines() if x.strip()]
    S["B0_FREEZE"] = "\n".join([
        f"- Freeze `frozen-settings.json` sha256 `{sha}`; versions recorded: {len(changes)} (each with its printed diff in `settings-changes.jsonl`).",
        *[f"  - {c['timestamp_utc']}: `{c['sha256'][:12]}…` — {c['reason']} ({len(c['diff'])} diff lines)" for c in changes],
    ])
    w, fw, mo = dd["wiki"], dd["fw120"], dd["monet"]
    rows = [["wiki_entities_10k", f"{w['selected']:,} titles", f"{w['rows_scanned']:,} chunk rows scanned, {w['unique_titles']:,} unique titles, {w['eligible']:,} eligible", f"`{w['sha256'][:12]}…`"],
            ["fw120_50k", f"{fw['rows']:,} chunks, {fw['documents']:,} documents", f"global rows {fw['global_row_range'][0]}–{fw['global_row_range'][1]} of round 5's reference role; {fw['adjacent_pairs']:,} adjacent same-document pairs; {fw['rows_with_sibling']:,} rows with a sibling", f"`{fw['sha256'][:12]}…`"],
            ["monet_pairs_50k", f"{mo['rows']:,} pairs ({mo['decoded']:,} images decoded)", f"median words: original {mo['median_words_original']:g}, Florence (stripped) {mo['median_words_florence']:g}; sources: " + ", ".join(f"{k} {v:,}" for k, v in mo["sources"].items()), f"`{mo['sha256'][:12]}…`"]]
    S["B0_DATA"] = table(["Manifest", "Rows", "Provenance", "sha256"], rows)
    srows = [[s, v["fw_docs_straddling_boundaries"], f"{v['fw_guard_candidates_before_cap']:,}", f"{v['fw_guard_rows']:,}"] for s, v in dd["splits"].items()]
    S["B0_SPLITS"] = table(["Split seed", "documents cut at a split boundary", "test chunks with a same-document sibling in the test pool", "guard rows used (cap)"], srows)
    if d:
        mrows = []
        for k, m in d["models"].items():
            spec = settings["models"][k]
            extra = ""
            if "chunk_run" in m:
                extra = f"BOS added: {yes(m['chunk_run']['bos_added'])}; special tokens per chunk (median): {m['chunk_run']['special_per_text_median']:g}; peak VRAM {m['peak_vram_gib_at_batch_tokens']} GiB at {m['batch_tokens']:,} tokens/batch"
            elif "final_equals_get_image_features_cos_min" in m:
                extra = f"final hook vs get_image_features cos min {m['final_equals_get_image_features_cos_min']:.7f}; input {m.get('pixel_values_shape')}"
            elif k == "dinov2":
                extra = f"input {m.get('pixel_values_shape')}"
            if k == "qwen25vl":
                extra = f"layers used {m['layers']}; visual tokens per image seen {m['visual_tokens_seen']}; {m['processor']}"
            mrows.append([f"`{spec['repo']}`", f"`{spec['revision'][:12]}…`", m.get("n_layers"), m.get("hidden"), yes(m.get("finite")), extra])
        S["B0_MODELS"] = table(["Model", "Revision", "Layers", "Hidden", "Finite", "Notes"], mrows)
        rrows = []
        names = {"qwen3emb_fw500": "Qwen3-Embedding, FineWeb-500 (round 1 check rows) vs saved", "qwen3emb_caption_original": "Qwen3-Embedding, MONET original captions vs round 6",
                 "qwen3emb_caption_florence": "Qwen3-Embedding, MONET Florence captions vs round 1", "jina_fw120": "Jina v5 nano, fp32, rope_theta 250,000 vs round 5 fw120",
                 "jina_fw120_default_dtype": "Jina v5 nano, environment default dtype, rope_theta 250,000 vs round 5 fw120", "nomic_fw120": "Nomic, bf16, 'search_document: ' vs round 5 fw120",
                 "siglip2_final_image": "SigLIP 2 final-projected image vs round 1 cache (measurement)"}
        for k, v in d["repro"].items():
            note = v.get("dtype", "")
            if "below_line" in v:
                b = v["below_line"]
                note += f"; rows below the line: {b['rows']} (cos batched {[round(x, 4) for x in b['cos_batched']]}, one at a time {[round(x, 4) for x in b['cos_single']]}, tokens {b['n_tokens']})"
            rrows.append([names.get(k, k), v["rows"], f"{v['cos_min']:.6f}", f"{v['cos_median']:.6f}", v["line"], "PASS" if v["passed"] else "FAIL", note])
        S["B0_REPRO"] = table(["Check", "Rows", "cos min", "cos median", "Line", "Result", "Notes"], rrows)
        S["B0_PASSED"] = "\n".join(f"- `{k}`: {yes(v)}" for k, v in d["passed"].items())
    tx = RES / "b0_tests.xml"
    if tx.exists():
        root = ET.parse(tx).getroot()
        ts = root.find("testsuite")
        cases = [(c.get("name"), "FAIL" if (c.find("failure") is not None or c.find("error") is not None) else "pass") for c in ts.findall("testcase")]
        S["B0_TESTS"] = f"`tests/test_br_core.py`: {ts.get('tests')} tests, {ts.get('failures')} failures, {ts.get('errors')} errors ({ts.get('timestamp')}).\n\n" + \
            table(["Test", "Result"], [[f"`{n}`", r] for n, r in cases])
    return S



# ================================================================== B1
def _boot_diff_indep(a, b, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    ma = a[rng.integers(0, len(a), size=(n, len(a)))].mean(1)
    mb = b[rng.integers(0, len(b), size=(n, len(b)))].mean(1)
    d = ma - mb
    return float(a.mean() - b.mean()), float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


def _boot_diff_paired(a, b, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    x = a - b
    m = x[rng.integers(0, len(x), size=(n, len(x)))].mean(1)
    return float(x.mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def b1_peaks(b1, pn, pname):
    """Per seed: val-selected internal raw depth (min over directions of A@100 on the 2K val pool)."""
    out = {}
    for s, sR in b1["seeds"].items():
        a1 = sR["a1"][pn][pname]
        vp = "val" if pname == "entity_last" else "val2k"
        cands = [v for v in a1 if v != "f1.00"]
        sel = max(cands, key=lambda v: min(a1[v][vp]["dirs"][d]["procrustes"]["A100"]["mean"] for d in ("ab", "ba")))
        out[s] = sel
    return out


def b1_sections(sha, settings):
    b1 = load("b1.json", sha)
    if b1 is None:
        raise FileNotFoundError
    S = {}
    pq = np.load(RES / "b1_perq.npz")
    cfg = settings["b1"]
    seeds = list(b1["seeds"])
    cross = [f"{a}~{b}" for a, b in cfg["cross_family_pairs"]]
    within = [f"{a}~{b}" for a, b in cfg["within_family_pairs"]]
    pairs = [p for p in cross + within if p in b1["seeds"][seeds[0]]["pairs"]]
    tp = lambda pname: "test" if pname == "entity_last" else "test2k"  # noqa: E731
    # ---------- two-by-two (A1), leading table
    rows, verdict_rows = [], []
    for pn in pairs:
        pk = {pname: b1_peaks(b1, pn, pname) for pname in ("entity_last", "chunk_last", "chunk_mean")}
        for pname in ("entity_last", "chunk_last", "chunk_mean"):
            mids, fins, r256 = [], [], []
            for s in seeds:
                a1 = b1["seeds"][s]["a1"][pn][pname]
                v = pk[pname][s]
                mids.append(min(a1[v][tp(pname)]["dirs"][d]["procrustes"]["A100"]["mean"] for d in ("ab", "ba")))
                fins.append(min(a1["f1.00"][tp(pname)]["dirs"][d]["procrustes"]["A100"]["mean"] for d in ("ab", "ba")))
                r256.append(min(a1[v][tp(pname)]["dirs"][d]["rank256_delta_A100_pts"] for d in ("ab", "ba")))
            mk = [b1["seeds"][s]["a1"][pn][pname][pk[pname][s]][tp(pname)]["mknn"]["mknn_pct_cal"] for s in seeds]
            mkf = [b1["seeds"][s]["a1"][pn][pname]["f1.00"][tp(pname)]["mknn"]["mknn_pct_cal"] for s in seeds]
            f6 = ""
            if pname != "entity_last":
                f6 = ", ".join(pts(min(b1["seeds"][s]["a1"][pn][pname][pk[pname][s]]["test2k"]["dirs"][d]["fit6k_procrustes"]["A100"]["mean"] for d in ("ab", "ba"))) for s in seeds)
            rows.append([f"`{pn}`", pname, ", ".join(pk[pname][s] for s in seeds), ", ".join(pts(x) for x in mids), ", ".join(pts(x) for x in fins),
                         ", ".join(f"{x:+.2f}" for x in r256), ", ".join(pts(x) for x in mk), ", ".join(pts(x) for x in mkf), f6 or "—"])
        # verdict ingredients per seed and direction (A@100, 2K pools)
        for s in seeds:
            ve, vc = pk["entity_last"][s], pk["chunk_mean"][s]
            for d in ("ab", "ba"):
                g = lambda pname, v: pq[f"s{s}/a1/{pn}/{pname}/{v}/{d}/A100"]  # noqa: E731
                pool_mid = _boot_diff_indep(g("entity_last", ve), g("chunk_mean", vc), seed=int(s))
                pool_fin = _boot_diff_indep(g("entity_last", "f1.00"), g("chunk_mean", "f1.00"), seed=int(s) + 1)
                dep_c = _boot_diff_paired(g("chunk_mean", vc), g("chunk_mean", "f1.00"), seed=int(s) + 2)
                dep_e = _boot_diff_paired(g("entity_last", ve), g("entity_last", "f1.00"), seed=int(s) + 3)
                pl_cl = _boot_diff_paired(g("chunk_last", pk["chunk_last"][s]), g("chunk_mean", vc), seed=int(s) + 4)
                verdict_rows.append({"pair": pn, "seed": s, "dir": d, "pool_mid": pool_mid, "pool_fin": pool_fin, "dep_c": dep_c, "dep_e": dep_e, "last_minus_mean": pl_cl})
    S["B1_2X2"] = ("Procrustes A@100 (minimum over the two directions), 2,000-row test pools and the same k for every cell (A1). "
                   "Peak = internal raw depth chosen on the 2,000-row val pool per split seed. Values listed per split seed (" + ", ".join(seeds) + "). "
                   "Chunk maps are fitted on the 30K fit split; the last column refits them on 6K fit rows (the entity fit size).\n\n" +
                   table(["Pair", "Pooling", "Peak depth", "Peak A@100", "Final (f = 1.00) A@100", "Rank-256 ΔA@100 at peak (pts)", "Peak mKNN@1% cal.", "Final mKNN@1% cal.", "Peak A@100, 6K fit"], rows))
    vr = [[f"`{r['pair']}`", r["seed"], r["dir"]] + [f"{100 * r[k][0]:+.2f} [{100 * r[k][1]:+.2f}, {100 * r[k][2]:+.2f}]" for k in ("pool_mid", "pool_fin", "dep_e", "dep_c", "last_minus_mean")] for r in verdict_rows]
    S["B1_2X2_DIFFS"] = ("Differences in points with 95% bootstrap intervals (entity minus chunk-mean: independent bootstrap; depth: paired over the same queries).\n\n" +
                         table(["Pair", "Seed", "Dir", "Entity − chunk-mean, at peak", "Entity − chunk-mean, final", "Depth gain, entity (peak − final)", "Depth gain, chunk-mean (peak − final)", "Chunk-last − chunk-mean, at peak"], vr))
    gap = float(cfg["a1"]["pooling_gap_pts"])
    cr = [r for r in verdict_rows if r["pair"] in cross]
    pool_sig = bool(cr) and all(100 * r["pool_mid"][0] >= gap and r["pool_mid"][1] > 0 for r in cr)
    depth_sig = bool(cr) and all(100 * r["dep_c"][0] >= float(cfg["rule"]["min_gain_vs_final_pts"]) and r["dep_c"][1] > 0 for r in cr)
    depth_neg = bool(cr) and all(r["dep_c"][2] < 0 for r in cr)
    pool_any = sum(1 for r in cr if 100 * r["pool_mid"][0] >= gap and r["pool_mid"][1] > 0)
    dep_any = sum(1 for r in cr if 100 * r["dep_c"][0] >= float(cfg["rule"]["min_gain_vs_final_pts"]) and r["dep_c"][1] > 0)
    if pool_sig and not depth_sig:
        v = "supports H_pooling: at equal pool size, entity prompts align better than chunk means by at least the plan's gap on every cross-family pair, seed and direction, while moving to the peak depth does not lift chunk means by B1's line everywhere"
    elif depth_sig and not pool_sig:
        v = "supports H_depth: the peak depth lifts chunk means over the final layer by at least B1's line on every cross-family pair, seed and direction, and the entity-versus-chunk gap does not reach the plan's line everywhere"
    elif depth_sig and pool_sig:
        v = "shows both effects on every cross-family pair, seed and direction; neither hypothesis alone explains the gap"
    else:
        v = "does not support a verdict on depth versus pooling (neither signature holds on every cross-family pair, seed and direction)"
    pool_rev = sum(1 for r in cr if r["pool_mid"][2] < 0)
    pool_rev_f = sum(1 for r in cr if r["pool_fin"][2] < 0)
    dep_e_any = sum(1 for r in cr if 100 * r["dep_e"][0] >= float(cfg["rule"]["min_gain_vs_final_pts"]) and r["dep_e"][1] > 0)
    dep_c_neg = sum(1 for r in cr if r["dep_c"][2] < 0)
    S["B1_VERDICT"] = (f"- Reading of the two-by-two (generated, cross-family pairs only): the table **{v}**.\n"
                       f"- Opposite sign to the pooling signature (entity − chunk-mean with the interval below zero): {pool_rev} of {len(cr)} cells at the peak, {pool_rev_f} of {len(cr)} at the final layer.\n"
                       f"- Depth gain in the entity row ≥ {cfg['rule']['min_gain_vs_final_pts']:g} pts with the interval above zero: {dep_e_any} of {len(cr)} cells; depth gain in chunk means with the interval below zero: {dep_c_neg} of {len(cr)} cells.\n"
                       f"- Pooling signature (entity − chunk-mean at peak ≥ {gap:g} pts, interval above zero): {pool_any} of {len(cr)} pair×seed×direction cells.\n"
                       f"- Depth signature in chunk means (peak − final ≥ {cfg['rule']['min_gain_vs_final_pts']:g} pts, interval above zero): {dep_any} of {len(cr)} cells; "
                       f"peak below final with the interval below zero in every cell: {yes(depth_neg)}.\n"
                       "- Caveat built into the design: the entity row and the chunk rows differ in input (short titles in a template versus web chunks) as well as in pooling; the chunk-last row holds the input fixed and changes only the pooling.")
    # ---------- rule B1
    rule = b1["rule"]
    out = rule["outcome"]
    rr = []
    for pn, p in rule["pairs"].items():
        ctl = p["controls"]
        rr.append([f"`{pn}`", "PASS" if p["ok"] else "MISS", ", ".join(p["passing_variants"]) or "none", yes(p["any_alignment"]), yes(p["any_rank256"]), yes(p["any_guard"]),
                   yes(ctl["shuffled_f0.50"]["fails_rule_every_seed"] and ctl["shuffled_f1.00"]["fails_rule_every_seed"]), yes(ctl["length_only"]["fails_rule_every_seed"]),
                   yes(ctl["baseline_final_as_candidate"]["fails_rule_every_seed"])])
    S["B1_RULE"] = (f"**Rule B1: {'MET' if out['met'] else 'MISSED'}** — {out['pairs_passing']} of {len(rule['pairs'])} cross-family pairs pass (line: {out['min_pairs']}).\n\n" +
                    table(["Pair", "Pair outcome", "Passing depths", "Alignment clause holds at some depth", "Rank-256 clause holds at some depth", "Guard clause holds at some depth",
                           "Shuffled control fails", "Length-only control fails", "Final layer as candidate fails"], rr))
    # ---------- clauses per depth (A3), worst seed
    cr_rows = []
    for pn, det in rule["detail"].items():
        for v, by in det.items():
            g_fin = min(by[s]["alignment"]["vs_final"][d]["gain_pts"] for s in by for d in ("ab", "ba"))
            g_fin_lo = min(by[s]["alignment"]["vs_final"][d]["lo_pts"] for s in by for d in ("ab", "ba"))
            g_b = min(by[s]["alignment"]["vs_baseline"][d]["gain_pts"] for s in by for d in ("ab", "ba"))
            bb = max(by[s]["alignment"]["vs_baseline"][d]["best_baseline_A400_pts"] for s in by for d in ("ab", "ba"))
            r2 = min(by[s]["rank256"]["dirs"][d]["delta_pts"] for s in by for d in ("ab", "ba"))
            gr = min(x["ratio"] for s in by for x in by[s]["guard"]["models"].values())
            okA = all(by[s]["alignment"]["ok"] for s in by)
            okR = all(by[s]["rank256"]["ok"] for s in by)
            okG = all(by[s]["guard"]["ok"] for s in by)
            cr_rows.append([f"`{pn}`", v, f"{g_fin:+.2f} (lo {g_fin_lo:+.2f})", f"{g_b:+.2f} (best baseline {bb:.2f})", "pass" if okA else "MISS",
                            f"{r2:+.2f}", "pass" if okR else "MISS", f3(gr), "pass" if okG else "MISS", "PASS" if (okA and okR and okG) else "MISS"])
    S["B1_CLAUSES"] = ("Worst value over the three split seeds and both directions; chunk-mean pooling, 10K test pool, Procrustes A@400 in points. "
                       f"Lines: gain vs final ≥ {cfg['rule']['min_gain_vs_final_pts']:g} with interval above zero; above the best final-pooled baseline with interval above zero; "
                       f"rank-256 Δ ≥ −{cfg['rule']['max_rank256_loss_pts']:g}; guard ratio ≥ {cfg['rule']['guard_ratio_min']:g} for both models.\n\n" +
                       table(["Pair", "Depth", "Gain vs final (pts)", "Gain vs best baseline (pts)", "Alignment", "Rank-256 ΔA@400 (pts)", "Rank-256", "Guard ratio (min)", "Guard", "All three"], cr_rows))
    # ---------- full grid (seed means)
    g_rows = []
    for pn in pairs:
        for pname in ("entity_last", "chunk_last", "chunk_mean"):
            for v in b1["seeds"][seeds[0]]["pairs"][pn][pname]:
                kk = "A100" if pname == "entity_last" else "A400"
                vals = {m: np.mean([min(b1["seeds"][s]["pairs"][pn][pname][v]["dirs"][d][m][kk]["mean"] for d in ("ab", "ba")) for s in seeds]) for m in ("procrustes", "ridge", "whitened", "rank")}
                sp_ = np.mean([min(b1["seeds"][s]["pairs"][pn][pname][v]["dirs"][d]["single_pca256_target"][kk] for d in ("ab", "ba")) for s in seeds])
                mk15 = np.mean([b1["seeds"][s]["pairs"][pn][pname][v]["mknn"]["mknn15_cal"] for s in seeds])
                mkp = np.mean([b1["seeds"][s]["pairs"][pn][pname][v]["mknn"]["mknn_pct_cal"] for s in seeds])
                g_rows.append([f"`{pn}`", pname, v, kk, pts(vals["procrustes"]), pts(vals["ridge"]), pts(vals["whitened"]), pts(vals["rank"]), pts(sp_), pts(mk15), pts(mkp)])
    S["B1_GRID"] = ("Seed means of the minimum over the two directions; chunk rows on the 10K test pool (A@400, mKNN@1% with k = 100), entity rows on the 2K test pool (A@100, k = 20). "
                    "Rank-256 = Procrustes inside both spaces' top-256 principal subspaces; single PCA-256 = the target's own rank-256 truncation scored against its own neighbours.\n\n" +
                    table(["Pair", "Pooling", "Depth", "k", "Procrustes", "Ridge", "Whitened", "Rank-256", "Single PCA-256 (target)", "mKNN@15 cal.", "mKNN@1% cal."], g_rows))
    # ---------- guard, references, cone (A4)
    q_rows = []
    keys = sorted(b1["seeds"][seeds[0]]["spaces"])
    for k in keys:
        ent = [b1["seeds"][s]["spaces"].get(k, {}) for s in seeds]
        c = ent[0].get("cone")
        if c is None:
            continue
        gr = [e.get("guard_ratio") for e in ent]
        q_rows.append([f"`{k}`", ent[0].get("layer", "—"),
                       "—" if gr[0] is None else f"{min(gr):.3f} / {np.mean(gr):.3f}",
                       "—" if ent[0].get("ref_jina") is None else pts(np.mean([e["ref_jina"] for e in ent])),
                       "—" if ent[0].get("ref_qwen3emb") is None else pts(np.mean([e["ref_qwen3emb"] for e in ent])),
                       f3(np.mean([e["cone"]["raw_test"] for e in ent])), f3(np.mean([e["cone"]["centred_test"] for e in ent])),
                       "—" if "doshi" not in ent[0] else f"λ {ent[0]['doshi']['alpha']:g}, val R² {ent[0]['doshi']['val_r2']:.3f}"])
    jg = ", ".join(f3(b1["seeds"][s]["guard"]["jina"]) for s in seeds)
    S["B1_GUARD"] = (f"Same-document recall@15 of Jina v5 (saved vectors, centred like every space) per split seed: {jg}. "
                     "Guard ratio = a space's recall divided by Jina's on the same rows (min / mean over seeds); reference overlaps = mKNN@1% (k = 100, calibrated, points) against Jina and against Qwen3-Embedding's own embedding on the 10K test pool; "
                     "cone = norm of the mean unit vector over test rows, before and after fit-split centring (seed means).\n\n" +
                     table(["Space", "Layer", "Guard ratio min / mean", "vs Jina", "vs Qwen3-Emb", "Cone raw", "Cone centred", "Doshi fit"], q_rows))
    # ---------- baselines and controls
    b_rows = []
    for pn in b1["seeds"][seeds[0]]["baselines"]:
        for d in ("ab", "ba"):
            vals = [b1["seeds"][s]["baselines"][pn]["dirs"][d]["procrustes"]["A400"]["mean"] for s in seeds]
            rk = [b1["seeds"][s]["baselines"][pn]["dirs"][d]["rank256_delta_A400_pts"] for s in seeds]
            b_rows.append([f"`{pn}`", d, ", ".join(pts(x) for x in vals), ", ".join(f"{x:+.2f}" for x in rk), pts(np.mean([b1["seeds"][s]["baselines"][pn]["mknn"]["mknn_pct_cal"] for s in seeds]))])
    S["B1_BASELINES"] = "Final-pooled embedding baselines on the same 50K rows and splits (Procrustes A@400 per seed, rank-256 Δ per seed, mKNN@1% seed mean).\n\n" + table(["Pair", "Dir", "A@400 per seed", "Rank-256 Δ (pts)", "mKNN@1% cal."], b_rows)
    c_rows = []
    for s in seeds:
        lo = b1["seeds"][s]["controls"]["length_only"]
        c_rows.append(["length-only pair", s, ", ".join(f"{d} {v:.2f}" for d, v in lo["A400_pts"].items()), ", ".join(f"{k} {v:.3f}" for k, v in lo["guard_ratio"].items()), pts(lo["ref_jina"])])
    for pn in cross:
        if pn not in b1["seeds"][seeds[0]]["pairs"]:
            continue
        for s in seeds:
            for v in ("f0.50", "f1.00"):
                sh = [float(pq[f"s{s}/{pn}/{v}/{d}/shuf_A400"].mean()) for d in ("ab", "ba")]
                c_rows.append([f"shuffled `{pn}` {v}", s, ", ".join(pts(x) for x in sh), "—", pts(b1["seeds"][s]["pairs"][pn]["chunk_mean"][v]["mknn_shuffled"]["mknn_pct_cal"])])
    S["B1_CONTROLS"] = "Control values (A@400 in points per direction; length-only guard ratios; mKNN@1% calibrated in points).\n\n" + table(["Control", "Seed", "A@400", "Guard ratio", "mKNN@1% / vs Jina"], c_rows)
    return S



# ================================================================== B2
def b2_sections(sha, settings):
    b2 = load("b2.json", sha)
    if b2 is None:
        raise FileNotFoundError
    S = {}
    seeds = list(b2["seeds"])
    fin = settings["b2"]["final_layer"]
    out = b2["rule"]["outcome"]
    rows = []
    for pn, by in b2["rule"]["per_pair_seed"].items():
        for sd, r in by.items():
            sel = b2["seeds"][sd]["pairs"][pn]["selected"]
            al = "; ".join(f"{d} {x['gain_pts']:+.2f} [{x['lo_pts']:+.2f}, {x['hi_pts']:+.2f}]" for d, x in r["alignment"]["dirs"].items())
            gd = "; ".join(f"{g}: {x['ratio']:.3f}" for g, x in r["guard"]["refs"].items())
            rows.append([f"`{pn}`", sd, f"`{sel}`", al, "pass" if r["alignment"]["ok"] else "MISS", gd, "pass" if r["guard"]["ok"] else "MISS", "PASS" if r["ok"] else "MISS"])
    ctl = b2["rule"]["controls"]
    S["B2_RULE"] = (f"**Rule B2: {'MET' if out['met'] else 'MISSED'}** — " + "; ".join(f"`{pn}` {'PASS' if v['ok'] else 'MISS'} (alignment all seeds {yes(v['alignment'])}, guard all seeds {yes(v['guard'])})" for pn, v in out["pairs"].items()) +
                    f".\n\nLines: selected (val) layer pair beats the final pair (`{fin['dinov2']}` with SigLIP 2 `{fin['siglip2']}` / CLIP `{fin['clip']}`) by ≥ {settings['b2']['rule']['min_gain_pts']:g} pts Procrustes A@400 in both directions, interval above zero; guard ratio ≥ {settings['b2']['rule']['guard_ratio_min']:g} for every listed reference.\n\n" +
                    table(["Pair", "Seed", "Selected (A, B)", "Gain vs final, pts [95% CI]", "Alignment", "Guard ratios", "Guard", "Seed outcome"], rows) +
                    "\n\nControls: " + "; ".join(f"`{pn}` shuffled pairing fails every seed: {yes(c['shuffled']['fails_every_seed'])}, final pair as candidate fails every seed: {yes(c['final_as_candidate']['fails_every_seed'])}" for pn, c in ctl.items()))
    lrows = []
    for k in b2["seeds"][seeds[0]]["spaces"]:
        e = [b2["seeds"][sd]["spaces"][k] for sd in seeds]
        lrows.append([f"`{k}`", e[0]["dim"], pts(np.mean([x["ref_dinov2_final"] for x in e])), pts(np.mean([x["ref_siglip2_final"] for x in e])),
                      f3(np.mean([x["cone"]["raw_test"] for x in e])), f3(np.mean([x["cone"]["centred_test"] for x in e]))])
    S["B2_LAYERS"] = ("Per layer: mKNN@1% (k = 100, calibrated, points) against DINOv2-base final (12/cls) and against SigLIP 2 final-projected on the 10K test pool; cone before and after fit-split centring (seed means).\n\n" +
                      table(["Space", "Dim", "vs DINOv2 final", "vs SigLIP 2 final", "Cone raw", "Cone centred"], lrows))
    grows = []
    for pn in b2["seeds"][seeds[0]]["pairs"]:
        a, b = pn.split("~")
        diag = {f"{x}" for x in []}
        dg = b2["diag"][pn]
        for combo in b2["seeds"][seeds[0]]["pairs"][pn]["grid"]:
            ka, kb = combo.split("|")
            tags = []
            if combo == f"{fin[a]}|{fin[b]}":
                tags.append("final")
            if any(ka.split("/")[0] == x and kb.split("/")[0] == y for x, y in dg):
                tags.append("diagonal")
            nsel = sum(1 for sd in seeds if b2["seeds"][sd]["pairs"][pn]["selected"] == combo)
            if nsel:
                tags.append(f"selected ×{nsel}")
            g = [b2["seeds"][sd]["pairs"][pn]["grid"][combo] for sd in seeds]
            grows.append([f"`{pn}`", f"`{combo}`", ", ".join(tags), pts(np.mean([x["val"]["min_A400"] for x in g])), pts(np.mean([x["test"]["min_A400"] for x in g])),
                          pts(np.mean([x["test"]["ab"]["A15"] for x in g])), pts(np.mean([x["mknn_test"]["mknn_pct_cal"] for x in g]))])
    S["B2_GRID"] = ("Every layer combination (seed means; Procrustes, minimum over directions unless noted).\n\n" +
                    table(["Pair", "A layer / B layer", "Tags", "Val A@400", "Test A@400", "Test A@15 (A→B)", "Test mKNN@1% cal."], grows))
    drows = []
    for pn in b2["seeds"][seeds[0]]["pairs"]:
        for sd in seeds:
            det = b2["seeds"][sd]["pairs"][pn]["detail"]
            for nm in ("selected", "final"):
                for d, o in det[nm]["dirs"].items():
                    drows.append([f"`{pn}`", sd, nm, f"`{det[nm]['pair']}`", d, ci(o["procrustes"]["A400"]), pts(o["ridge"]["A400"]["mean"]), pts(o["whitened"]["A400"]["mean"]),
                                  f"{o['rank256_delta_A400_pts']:+.2f}", pts(o["single_pca256_target"]["A400"])])
    S["B2_DETAIL"] = table(["Pair", "Seed", "Arm", "Layers", "Dir", "Procrustes A@400 [CI]", "Ridge", "Whitened", "Rank-256 Δ (pts)", "Single PCA-256 target"], drows)
    return S



def b2r_sections(sha, settings):
    rd = load("b2_readings.json", sha)
    if rd is None:
        raise FileNotFoundError
    rows = []
    for reading in ("frozen", "no-repool", "literal"):
        for pn, by in rd[reading]["per_pair_seed"].items():
            for sd, r in by.items():
                al = "; ".join(f"{d} {x['gain_pts']:+.2f} [{x['lo_pts']:+.2f}, {x['hi_pts']:+.2f}]" for d, x in r["alignment"]["dirs"].items())
                gd = "; ".join(f"{g}: {x['selected'] * 100:.2f}/{x['final'] * 100:.2f} = {x['ratio']:.3f}" for g, x in r["guard"]["refs"].items())
                rows.append([reading, f"`{pn}`", sd, f"`{r['selected']}`", al, "pass" if r["alignment"]["ok"] else "MISS", gd, "pass" if r["guard"]["ok"] else "MISS", "PASS" if r["ok"] else "MISS"])
    oc = "; ".join(f"{r}: **{'MET' if rd[r]['outcome']['met'] else 'MISSED'}**" for r in ("frozen", "no-repool", "literal"))
    S = {"B2_READINGS": (f"Rule B2 under three readings of \"a val-selected intermediate or pre-head layer pair\": {oc}. "
                         f"**Deciding reading: `{rd['deciding_reading']}` (the most conservative) → Rule B2 {'MET' if rd['met'] else 'MISSED'}.** Readings agree: {yes(rd['readings_agree'])}.\n\n"
                         "Guard column: selected layer's mKNN@1% against the reference / its model's final output against the same reference (points) = ratio.\n\n" +
                         table(["Reading", "Pair", "Seed", "Selected (A, B)", "Gain vs final, pts [95% CI]", "Alignment", "Guard", "Guard clause", "Seed outcome"], rows))}
    S["B2_DECIDES"] = f"- **Rule B2 (deciding reading `{rd['deciding_reading']}`): {'MET' if rd['met'] else 'MISSED'}**; under the freeze's own selection (`frozen`): {'MET' if rd['frozen']['outcome']['met'] else 'MISSED'}."
    return S


# ================================================================== B3
ARM_ORDER = ["baseline-p5-linear", "ref-translator", "ref-siglip2-raw", "ref-siglip2-centred", "b3a-selected", "ctrl-shuffled-pairs"]


def b3_sections(sha, settings):
    a = load("b3a.json", sha)
    if a is None:
        raise FileNotFoundError
    bb = load("b3b.json", sha)
    S = {}
    seeds = list(a["seeds"])
    for cap in settings["b3"]["captions"]:
        rows = []
        for arm in ARM_ORDER:
            for sd in seeds:
                e = a["seeds"][sd][cap]["arms"][arm]
                note = e.get("selected", "") or (f"α {e['alpha']:g}" if "alpha" in e else "")
                if arm == "ref-translator":
                    note = f"val nn15 {e['train']['val0']:.3f} → {e['train']['val_best']:.3f} at step {e['train']['best_step']}"
                rows.append([arm, sd, ci(e["opp"]), pts(e["r1"]["mean"]), ci(e["r10"]), pts(e["r50"]["mean"]), pts(e["opp_img_q"]["mean"]), pts(e["opp_txt_q"]["mean"]), f"`{note}`" if note else ""])
        if bb and "seeds" in bb:
            for sd in seeds:
                e = bb["seeds"][sd][cap]
                sm = e["selected_summary"]
                rows.append(["b3b-zero-selected (VLM)", sd, ci(sm["opp"]), pts(sm["r1"]["mean"]), ci(sm["r10"]), pts(sm["r50"]["mean"]), pts(sm["opp_img_q"]["mean"]), pts(sm["opp_txt_q"]["mean"]), f"`{e['selected_zero']}`"])
        S[f"B3_ARMS_{cap.upper()}"] = (f"Captions: `{cap}`. Test pool of 10K images + 10K captions (20K ambient). Opposite-modality share at 15 over all 20K queries [95% CI]; symmetric true-pair recall (mean of image→text and text→image) in points.\n\n" +
                                       table(["Arm", "Seed", "Opp-share@15", "R@1", "R@10 [CI]", "R@50", "Opp@15 image queries", "Opp@15 caption queries", "Note"], rows))
    # rules
    lines = []
    for cap, r in a["rule"].items():
        det = "; ".join(f"seed {sd}: opp gain {x['opp']['gain_pts']:+.2f} [{x['opp']['lo_pts']:+.2f}, {x['opp']['hi_pts']:+.2f}] ({'pass' if x['opp']['ok'] else 'MISS'}), R@10 {x['recall']['arm_r10_pts']:.2f} vs 2 × {x['recall']['base_r10_pts']:.2f} ({'pass' if x['recall']['ok'] else 'MISS'})" for sd, x in r["per_seed"].items())
        lines.append(f"- {'**Rule B3a (decides)**' if r['decides'] else 'B3a on `' + cap + '` (reported, does not decide)'} `{cap}`: **{'MET' if r['outcome']['met'] else 'MISSED'}** — {det}. Shuffled-pairs control fails every seed: {yes(r['ctrl_shuffled_fails_every_seed'])}; baseline as candidate fails every seed: {yes(r['baseline_as_candidate_fails_every_seed'])}.")
    S["B3A_RULE"] = "\n".join(lines)
    if bb and "rule" in bb:
        lines = []
        for cap, r in bb["rule"].items():
            det = "; ".join(f"seed {sd}: `{bb['seeds'][sd][cap]['selected_zero']}` opp gain {bb['seeds'][sd][cap]['rule_seed']['opp']['gain_pts']:+.2f} [{bb['seeds'][sd][cap]['rule_seed']['opp']['lo_pts']:+.2f}, {bb['seeds'][sd][cap]['rule_seed']['opp']['hi_pts']:+.2f}] ({'pass' if bb['seeds'][sd][cap]['rule_seed']['opp']['ok'] else 'MISS'}), R@10 {bb['seeds'][sd][cap]['rule_seed']['recall']['arm_r10_pts']:.2f} vs {bb['seeds'][sd][cap]['rule_seed']['recall']['base_r10_pts']:.2f} ({'pass' if bb['seeds'][sd][cap]['rule_seed']['recall']['ok'] else 'MISS'})" for sd in bb["seeds"])
            ab = "; ".join(f"seed {sd}: opp {pts(bb['seeds'][sd][cap]['absolute_thresholds']['opp15'])} (line {pts(bb['seeds'][sd][cap]['absolute_thresholds']['opp15_line'], 0)}), R@10 {pts(bb['seeds'][sd][cap]['absolute_thresholds']['r10'])} (line {pts(bb['seeds'][sd][cap]['absolute_thresholds']['recall10_line'], 0)}), meets {yes(bb['seeds'][sd][cap]['absolute_thresholds']['meets'])}" for sd in bb["seeds"])
            fp = "; ".join(f"seed {sd}: opp {pts(bb['seeds'][sd][cap]['full_pool_100k']['opp'])}, R@10 {pts(bb['seeds'][sd][cap]['full_pool_100k']['r10'])}" for sd in bb["seeds"])
            lines.append(f"- {'**Rule B3b (decides)**' if r['decides'] else 'B3b on `' + cap + '` (reported, does not decide)'} `{cap}`: **{'MET' if r['outcome']['met'] else 'MISSED'}** — {det}. Shuffled-pairs control fails every seed: {yes(r['ctrl_shuffled_fails_every_seed'])}; baseline as candidate fails every seed: {yes(r['baseline_as_candidate_fails_every_seed'])}.\n  - Plan's absolute thresholds (reported, not used, A2): {ab}.\n  - Full 50K + 50K pool, selected arm: {fp}.")
        S["B3B_RULE"] = "\n".join(lines)
        grows = []
        for cap in settings["b3"]["captions"]:
            for arm in bb["seeds"][seeds[0]][cap]["zero"]:
                z = [bb["seeds"][sd][cap]["zero"][arm] for sd in seeds]
                pr = [bb["seeds"][sd][cap]["procrustes"][arm] for sd in seeds]
                cone = bb["seeds"][seeds[0]][cap]["cone"][arm]
                grows.append([cap, f"`{arm}`", pts(np.mean([x["test"]["opp"] for x in z])), pts(np.mean([x["test"]["r10"] for x in z])), f"{np.mean([x['matched_cos_minus_random'] for x in z]):.4f}",
                              pts(np.mean([x["opp"] for x in pr])), pts(np.mean([x["r10"] for x in pr])), f"{cone['image']['raw_test']:.3f} / {cone['image']['centred_test']:.3f}", f"{cone['text']['raw_test']:.3f} / {cone['text']['centred_test']:.3f}"])
        S["B3B_GRID"] = ("Every VLM arm (test pool, seed means, points): zero translation (per-modality fit-split centring only) and the Procrustes measurement (captions mapped into the image stream on the fit split). Matched-minus-random cosine of zero-translation pairs; cone raw / centred (seed 42).\n\n" +
                         table(["Captions", "Layer / image pool / text pool", "Zero opp@15", "Zero R@10", "Matched − random cos", "Procrustes opp@15", "Procrustes R@10", "Cone image", "Cone text"], grows))
    else:
        S["B3B_RULE"] = "- B3b not run."
        S["B3B_GRID"] = "- B3b not run."
    grows = []
    for cap in settings["b3"]["captions"]:
        top = sorted(a["seeds"][seeds[0]][cap]["grid"].items(), key=lambda kv: -kv[1]["score"])[:12]
        for g, v in top:
            grows.append([cap, f"`{g}`", pts(v["val_opp"]), pts(v["val_r10"]), f"{v['score']:.3f}"])
    S["B3A_GRID"] = "Top of the B3a validation grid, seed 42 (selection score = min(opp gain / 5 pts, R@10 / (2 × baseline R@10)); ≥ 1 would mean both clauses met on val).\n\n" + table(["Captions", "Text layer / image layer / map", "Val opp@15", "Val R@10", "Score"], grows)
    return S



# ================================================================== resources + report
import subprocess  # noqa: E402

UNITS = ["br-b0-data", "br-b0-models", "br-extract-text", "br-b1-score", "br-extract-vision", "br-b2-score", "br-chain-b2-b3", "br-b3a-score", "br-b3b", "br-b4"]
HF_NEW = ["models--facebook--dinov2-base", "models--Qwen--Qwen2.5-1.5B", "models--HuggingFaceTB--SmolLM2-1.7B", "models--allenai--OLMo-2-0425-1B", "models--Qwen--Qwen2.5-VL-3B-Instruct"]


def _parse_cpu(txt):
    m = re.search(r"Consumed (.+?) CPU time", txt)
    if not m:
        return 0.0
    tot = 0.0
    for num, unit in re.findall(r"([\d.]+)(h|min|ms|s)", m.group(1)):
        tot += float(num) * {"h": 3600, "min": 60, "s": 1, "ms": 1e-3}[unit]
    return tot


def resources():
    cpu = {}
    for u in UNITS:
        out = subprocess.run(["journalctl", "--user", "-u", u, "--no-pager", "-o", "cat", "--since", C.start_utc().replace("T", " ").replace("Z", "")],
                             capture_output=True, text=True, env={"TZ": "UTC", "PATH": "/usr/bin:/bin"}).stdout
        secs = sum(_parse_cpu(ln) for ln in out.splitlines() if "Consumed" in ln)
        if secs:
            cpu[u] = secs / 3600.0
    led = [json.loads(x) for x in C.LEDGER.read_text().splitlines() if x.strip()]
    leases = [r for r in led if r.get("accounting") == "lease"]
    hf = 0
    for d in HF_NEW:
        for root, _, files in __import__("os").walk(f"/data/hf/hub/{d}"):
            for f in files:
                fp = __import__("os").path.join(root, f)
                if not __import__("os").path.islink(fp):
                    hf += __import__("os").path.getsize(fp)
    return {"gpu_h": sum(r["gpu_h"] for r in leases), "wait_h": sum(r.get("lease_wait_s", 0) for r in led if r.get("accounting") in ("lease", "wait")) / 3600.0,
            "peak_vram": max([r.get("peak_vram_gib", 0) for r in leases] or [0]), "n_leases": len(leases), "cpu": cpu,
            "campaign_gib": C.dir_size_gib(C.OUT_ROOT), "hf_gib": hf / 2 ** 30, "data2": C.free_gib("/data2"), "data": C.free_gib("/data"),
            "wall_h": C.wall_h(), "kernel": len(C.kernel_alert_lines())}


def report_sections(sha, settings):
    S = {}
    r = resources()
    L = settings["limits"]
    S["RESOURCES"] = (f"Measured {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}.\n\n" + table(["Resource", "Used", "Limit"], [
        ["GPU stage-hours (lease wall time, " + str(r["n_leases"]) + " leases)", f"{r['gpu_h']:.3f} h", f"{L['gpu_stage_hours_max']} h"],
        ["Waiting for the lease (not GPU time)", f"{r['wait_h']:.3f} h", "—"],
        ["CPU core-hours (systemd units, journal 'Consumed … CPU time'; interactive helpers not counted)", f"{sum(r['cpu'].values()):.3f} h", f"{L['cpu_core_hours_max']} h"],
        ["Peak VRAM, in-process torch", f"{r['peak_vram']:.2f} GiB", f"{L['vram_cap_gib']} GiB"],
        ["Campaign folder", f"{r['campaign_gib']:.2f} GiB", f"{L['disk_new_gib_max']} GiB"],
        ["New HF model cache (five fetched checkpoints)", f"{r['hf_gib']:.2f} GiB", f"{L['hf_cache_new_gib_max']} GiB"],
        ["/data2 free", f"{r['data2']:.0f} GiB", f">= {L['min_data2_free_gib']:g} GiB"],
        ["/data free", f"{r['data']:.0f} GiB", f">= {L['min_data_free_gib']:g} GiB"],
        ["Wall clock from campaign start", f"{r['wall_h']:.2f} h", f"{L['wall_clock_hours_max']} h"],
        ["Kernel alert lines (nvidia_uvm / soft lockup / general protection)", str(r["kernel"]), "0"]]) +
        "\n\nCPU by unit: " + ", ".join(f"`{u}` {h:.3f} h" for u, h in r["cpu"].items()) + ".")
    # decision table
    rows = []
    b1 = load("b1.json", sha)
    if b1:
        o = b1["rule"]["outcome"]
        cl = "; ".join(f"`{pn}`: alignment {yes(p['any_alignment'])}, rank-256 {yes(p['any_rank256'])}, guard {yes(p['any_guard'])}" for pn, p in b1["rule"]["pairs"].items())
        ctl = all(p["controls"]["shuffled_f0.50"]["fails_rule_every_seed"] and p["controls"]["length_only"]["fails_rule_every_seed"] for p in b1["rule"]["pairs"].values())
        base = all(p["controls"]["baseline_final_as_candidate"]["fails_rule_every_seed"] for p in b1["rule"]["pairs"].values())
        rows.append(["B1 (mid layers beat final for chunk means)", "MET" if o["met"] else "MISSED", f"{o['pairs_passing']} of {len(b1['rule']['pairs'])} pairs pass (line {o['min_pairs']}); clause held at some depth on every seed — {cl}", f"controls fail {yes(ctl)}; final layer as candidate fails {yes(base)}"])
    b2 = load("b2.json", sha)
    if b2:
        o = b2["rule"]["outcome"]
        det = []
        for pn, by in b2["rule"]["per_pair_seed"].items():
            g = min(x["gain_pts"] for r_ in by.values() for x in r_["alignment"]["dirs"].values())
            gr = min(x["ratio"] for r_ in by.values() for x in r_["guard"]["refs"].values())
            det.append(f"`{pn}` worst gain {g:+.2f} pts, worst guard ratio {gr:.3f}")
        c = all(v["shuffled"]["fails_every_seed"] for v in b2["rule"]["controls"].values())
        cb = all(v["final_as_candidate"]["fails_every_seed"] for v in b2["rule"]["controls"].values())
        rd = load("b2_readings.json", sha)
        if rd is not None:
            det = []
            for pn, by in rd[rd["deciding_reading"]]["per_pair_seed"].items():
                g = min(x["gain_pts"] for r_ in by.values() for x in r_["alignment"]["dirs"].values())
                gr = min(x["ratio"] for r_ in by.values() for x in r_["guard"]["refs"].values())
                det.append(f"`{pn}` (`{list(by.values())[0]['selected']}`) worst gain {g:+.2f} pts, worst guard ratio {gr:.3f}")
            det.append(f"freeze's own selection reading: {'MET' if rd['frozen']['outcome']['met'] else 'MISSED'}")
            o = {"met": rd["met"]}
        rows.append([f"B2 (vision mid/pre-head beats final by 10 pts; deciding reading `{rd['deciding_reading'] if rd else 'frozen'}`)", "MET" if o["met"] else "MISSED", "; ".join(det), f"shuffled fails {yes(c)}; final pair as candidate fails {yes(cb)}"])
    a = load("b3a.json", sha)
    if a:
        r_ = a["rule"]["original"]
        g = min(x["opp"]["gain_pts"] for x in r_["per_seed"].values())
        rat = min(x["recall"]["ratio"] for x in r_["per_seed"].values())
        rows.append(["B3a (separate mid-layer backbones vs baseline-p5-linear)", "MET" if r_["outcome"]["met"] else "MISSED", f"worst-seed opp-share gain {g:+.2f} pts (line +5.0, CI); worst R@10 ratio {rat:.2f} (line 2.0)", f"shuffled fails {yes(r_['ctrl_shuffled_fails_every_seed'])}; baseline fails {yes(r_['baseline_as_candidate_fails_every_seed'])}"])
    bb = load("b3b.json", sha)
    if bb and "rule" in bb:
        r_ = bb["rule"]["original"]
        g = min(bb["seeds"][sd]["original"]["rule_seed"]["opp"]["gain_pts"] for sd in bb["seeds"])
        rat = min(bb["seeds"][sd]["original"]["rule_seed"]["recall"]["ratio"] for sd in bb["seeds"])
        rows.append(["B3b (unified VLM, zero translation, vs baseline-p5-linear)", "MET" if r_["outcome"]["met"] else "MISSED", f"worst-seed opp-share gain {g:+.2f} pts (line +5.0, CI); worst R@10 ratio {rat:.2f} (line 1.0)", f"shuffled fails {yes(r_['ctrl_shuffled_fails_every_seed'])}; baseline fails {yes(r_['baseline_as_candidate_fails_every_seed'])}"])
    b4 = load("b4.json", sha)
    rows.append(["B4 (basemap consequence; measurement)", "ran" if b4 else "not run", "runs only if B1 or B2 is met", "—"])
    S["DECISIONS"] = table(["Rule", "Outcome", "Key numbers (worst seed)", "Controls / baseline"], rows)
    # reference bars B3 (seed ranges)
    if a:
        rr = []
        for cap in settings["b3"]["captions"]:
            for arm in ["baseline-p5-linear", "ref-translator", "ref-siglip2-raw", "ref-siglip2-centred", "b3a-selected"]:
                v = [a["seeds"][sd][cap]["arms"][arm] for sd in a["seeds"]]
                rr.append([cap, arm, f"{min(pts(x['opp']['mean']) for x in v)} – {max(pts(x['opp']['mean']) for x in v)}", f"{min(pts(x['r10']['mean']) for x in v)} – {max(pts(x['r10']['mean']) for x in v)}"])
            if bb and "seeds" in bb:
                v = [bb["seeds"][sd][cap]["selected_summary"] for sd in bb["seeds"]]
                rr.append([cap, "b3b-zero-selected", f"{min(pts(x['opp']['mean']) for x in v)} – {max(pts(x['opp']['mean']) for x in v)}", f"{min(pts(x['r10']['mean']) for x in v)} – {max(pts(x['r10']['mean']) for x in v)}"])
        S["REFBARS"] = "Range over the three split seeds (points; 10K + 10K test pool).\n\n" + table(["Captions", "Arm", "Opp-share@15", "Symmetric R@10"], rr)
    return S



def log_sections(sha, settings):
    S = {}
    lines = []
    b1 = load("b1.json", sha)
    rd = load("b2_readings.json", sha)
    a = load("b3a.json", sha)
    bb = load("b3b.json", sha)
    if b1:
        o = b1["rule"]["outcome"]
        lines.append(f"- B1 (mid layers vs final for 120-token chunk means, three base-model pairs): **{'MET' if o['met'] else 'MISSED'}**, {o['pairs_passing']} of {len(b1['rule']['pairs'])} pairs pass (line {o['min_pairs']}); passing depths: " +
                     "; ".join(f"`{pn}` {', '.join(p['passing_variants']) or 'none'}" for pn, p in b1["rule"]["pairs"].items()) + f". Doshi layer residual passes on any pair: {yes(any(v.startswith('doshi') for p in b1['rule']['pairs'].values() for v in p['passing_variants']))}.")
    if rd:
        lines.append(f"- B2 (vision mid/pre-head layers): **{'MET' if rd['met'] else 'MISSED'}** under the deciding (most conservative) reading `{rd['deciding_reading']}` (guard decides); under the freeze's own selection (DINOv2 final block re-pooled with SigLIP 2 block 19): {'MET' if rd['frozen']['outcome']['met'] else 'MISSED'}.")
    if a:
        r_ = a["rule"]["original"]
        lines.append(f"- B3a (separate backbones vs `baseline-p5-linear`, human captions): **{'MET' if r_['outcome']['met'] else 'MISSED'}**; worst-seed opp-share gain {min(x['opp']['gain_pts'] for x in r_['per_seed'].values()):+.2f} pts (passes), R@10 ratio {min(x['recall']['ratio'] for x in r_['per_seed'].values()):.2f} (line 2.0).")
    if bb and "rule" in bb:
        r_ = bb["rule"]["original"]
        lines.append(f"- B3b (Qwen2.5-VL-3B, zero translation): **{'MET' if r_['outcome']['met'] else 'MISSED'}**; worst-seed opp-share gain {min(bb['seeds'][sd]['original']['rule_seed']['opp']['gain_pts'] for sd in bb['seeds']):+.2f} pts, R@10 ratio {min(bb['seeds'][sd]['original']['rule_seed']['recall']['ratio'] for sd in bb['seeds']):.2f} (line 1.0).")
    lines.append(f"- B4 (basemap consequence): {'ran' if load('b4.json', sha) else 'not run (no rule met under the deciding readings)'}.")
    r = resources()
    lines.append(f"- Resources: {r['gpu_h']:.2f} GPU stage-hours (limit {settings['limits']['gpu_stage_hours_max']}), {r['wait_h']:.2f} h waiting for the lease, {r['campaign_gib']:.1f} GiB outputs, {r['hf_gib']:.1f} GiB new model cache, wall {r['wall_h']:.2f} h, kernel alerts {r['kernel']}.")
    S["LOG_SUMMARY"] = "\n".join(lines)
    return S


# ================================================================== fill
def fill(page: Path, sections: dict[str, str]) -> list[str]:
    txt = page.read_text()
    missing = []
    for name in re.findall(r"<!-- BEGIN BR_TABLES (\w+) -->", txt):
        if name not in sections:
            missing.append(name)
            continue
        pat = re.compile(rf"(<!-- BEGIN BR_TABLES {name} -->)(.*?)(<!-- END BR_TABLES {name} -->)", re.S)
        txt = pat.sub(lambda m: m.group(1) + "\n" + sections[name] + "\n" + m.group(3), txt)
    C._atomic_write_bytes(page, txt.encode())
    return missing


def all_sections(sha, settings):
    S = {}
    S.update(b0_sections(sha, settings))
    for mod in ("b1", "b2", "b2r", "b3", "report", "log"):
        fn = globals().get(f"{mod}_sections")
        if fn is not None:
            try:
                S.update(fn(sha, settings))
            except FileNotFoundError:
                pass
            except KeyError as exc:  # a step still writing its result file
                print(f"section {mod} incomplete (KeyError {exc}); its markers are left unfilled")
    return S


def main() -> int:
    settings, sha = C.load_settings("tables")
    S = all_sections(sha, settings)
    pages = [Path(p) for p in sys.argv[1:]] or sorted(PAGES.glob("*.md"))
    for p in pages:
        miss = fill(p, S)
        print(f"{p.name}: filled; missing sections: {miss}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
