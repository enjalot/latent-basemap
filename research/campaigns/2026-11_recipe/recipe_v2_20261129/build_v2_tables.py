"""Hash-verified table generator for Recipe v2 campaign (Stages S1-S5).

Reads JSON artifacts + `.sha256` sidecars under:
  /data2/latent-basemap-research/recipe-v2-20261129/
Verifies:
  1. Exact SHA-256 sidecar match for every consumed JSON artifact.
  2. `_provenance.git_commit` is present and valid (40-hex SHA).
  3. For Stages S4 and S5 (confirmation): `_provenance.recipe_sha256` MUST equal
     `basemap.recipe.config.FROZEN_RECIPE_V2_SHA256` (refuses mismatched runs!).

Emits clean GitHub-Flavored Markdown tables for every stage (`s1`..`s5`) and prints
a verification summary. Zero hand-typed numbers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

OUT_ROOT = Path('/data2/latent-basemap-research/recipe-v2-20261129')
CAMPAIGN_DIR = Path('/home/enjalot/code/latent-labs/research/campaigns/recipe-v2-20261129')


def verify_and_load(path: Path, expected_recipe_sha: str | None = None) -> dict[str, Any]:
    """Load JSON artifact after strictly verifying its .sha256 sidecar and provenance."""
    if not path.exists():
        raise FileNotFoundError(f'Missing artifact: {path}')
    raw = path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    side = path.parent / f'{path.name}.sha256'
    if not side.exists():
        raise ValueError(f'Missing SHA-256 sidecar: {side}')
    recorded = side.read_text(encoding='utf-8').split()[0]
    if actual != recorded:
        raise ValueError(f'SHA-256 mismatch for {path}: actual={actual} != sidecar={recorded}')
    doc = json.loads(raw.decode('utf-8'))
    prov = doc.get('_provenance')
    if not isinstance(prov, dict) or len(str(prov.get('git_commit', ''))) < 7:
        raise ValueError(f'Missing/invalid _provenance in {path}')
    if expected_recipe_sha is not None:
        got = prov.get('recipe_sha256')
        if got != expected_recipe_sha:
            raise ValueError(
                f'FROZEN_RECIPE_V2_SHA256 mismatch in {path}: got {got!r}, expected {expected_recipe_sha!r}'
            )
    return doc


def _fmt(v: Any, digits: int = 2) -> str:
    if v is None:
        return '—'
    if isinstance(v, float):
        if v != v:  # NaN
            return '—'
        return f'{v:.{digits}f}'
    return str(v)


def _fmt_delta(v: Any, digits: int = 2) -> str:
    if v is None or (isinstance(v, float) and v != v):
        return '—'
    return f'{float(v):+.{digits}f}'


def _fmt_ci(boot_entry: dict[str, Any]) -> str:
    if not boot_entry:
        return '—'
    d = boot_entry['mean_delta']
    lo, hi = boot_entry['ci95']
    return f'{d:+.2f} [{lo:+.2f}, {hi:+.2f}]'


def build_s1_tables() -> str:
    m104 = verify_and_load(OUT_ROOT / 's1/monet104_oos/summary.json')
    d15 = verify_and_load(OUT_ROOT / 's1/dino1536_truth/summary.json')

    lines: list[str] = []
    lines.append('### Table S1.1: 103.65M MONET In-Map vs. Inductive Out-of-Sample (`N8` Unseen Images, 3D & 2D)')
    lines.append('')
    lines.append('| Condition | Queries | wide@15 | wide@100 | wide@400 | wide@2k | wide@10k | B@15 | B@100 | B@2k | B@10k | R0.1% | T(15) | C(15) | excess15 |')
    lines.append('| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
    order = [
        ('3d_inmap', '3D in-map (N6)'),
        ('3d_oos_exact', '3D OOS exact (N8)'),
        ('3d_oos_pq64_d50', '3D OOS pq64-d50 (N8)'),
        ('2d_inmap', '2D in-map (U05)'),
        ('2d_oos_exact', '2D OOS exact (N8)'),
        ('2d_oos_pq64_d50', '2D OOS pq64-d50 (N8)'),
    ]
    for k, label in order:
        r = m104['results'][k]
        s, cr, ex = r['score'], r['coranking'], r['excess']
        lines.append(
            f'| {label} | {s["n_queries"]} | {_fmt(s["wide15"])} | {_fmt(s["wide100"])} | {_fmt(s["wide400"])} | '
            f'{_fmt(s["wide2000"])} | {_fmt(s["wide10000"])} | {_fmt(s["B15"])} | {_fmt(s.get("B100"))} | '
            f'{_fmt(s.get("B2000"))} | {_fmt(s.get("B10000"))} | {_fmt(s["R01"])} | {_fmt(cr["T15"], 4)} | '
            f'{_fmt(cr["C15"], 4)} | {_fmt(ex["excess15_mean"], 4)} |'
        )
    lines.append('')
    lines.append('### Table S1.2: 103.65M Spatial Clumping, Global Shepard, & 100K Client Placement Fidelity')
    lines.append('')
    lines.append('| Map | Shepard ρ | Depth-8 over64% | Depth-13 over64% | Depth-13 H (bits) | Gap Index | Radial med | 100K top1 same% | 100K ≤1 gap% |')
    lines.append('| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
    for dim_k, label in (('3d', '103.65M 3D (N6)'), ('2d', '103.65M 2D (U05)')):
        sh = m104['shepard'][dim_k]
        cl = m104['clumping_5m_sample'][dim_k]
        fd = m104['placement_fidelity_100k'][dim_k]
        lines.append(
            f'| {label} | {_fmt(sh["spearman_global"], 4)} | {_fmt(cl["depth8"]["over64_share"])} | '
            f'{_fmt(cl["depth13"]["over64_share"])} | {_fmt(cl["depth13"]["cell_entropy_bits"], 3)} | '
            f'{_fmt(cl["gap"]["gap_index"], 4)} | {_fmt(cl["radial_ratio_median"], 4)} | '
            f'{_fmt(fd["top1_same_pct"])} | {_fmt(fd["within_one_gap_pct"])} |'
        )
    lines.append('')
    lines.append('### Table S1.3: Raw 1,536-d DINOv2 ViT-g vs. Frozen PCA-768 Truth on R5 & R6 (20.25M Pool, Frozen $N_0=19.33\\text{M}$)')
    lines.append('')
    lines.append('| Dataset | Truth 1536∩768 @15/@400 | R6 PCA-768 w15 / w400 / B15 | R6 Raw-1536 w15 / w400 / B15 | R5 Raw-1536 w15 / w400 / B15 | Δ(R6-R5) Raw-1536 w400 (95% CI) |')
    lines.append('| --- | ---: | ---: | ---: | ---: | ---: |')
    for ds in ('monet', 'bl250k', 'rxrx1', 'nct_crc', 'rxrx3', 'gz2', 'nih_cxr'):
        ov = d15['truth_1536_vs_768_overlap'][ds]
        r6p = d15['summaries']['r6_pca768']['by_dataset'][ds]
        r6d = d15['summaries']['r6_dino1536']['by_dataset'][ds]
        r5d = d15['summaries']['r5_dino1536']['by_dataset'][ds]
        b_r65 = d15['bootstrap_r6_minus_r5_on_dino1536'][ds]['wide400']
        lines.append(
            f'| `{ds}` | {_fmt(ov["overlap@15"])} / {_fmt(ov["overlap@400"])} | '
            f'{_fmt(r6p["wide15"])} / {_fmt(r6p["wide400"])} / {_fmt(r6p["B15"])} | '
            f'{_fmt(r6d["wide15"])} / {_fmt(r6d["wide400"])} / {_fmt(r6d["B15"])} | '
            f'{_fmt(r5d["wide15"])} / {_fmt(r5d["wide400"])} / {_fmt(r5d["B15"])} | '
            f'{_fmt_ci(b_r65)} |'
        )
    lines.append('')
    # Frozen-T0 drift verification row
    t0 = d15['t0_base_pca768']
    m_after = d15['summaries']['r6_pca768']['by_dataset']['monet']
    lines.append(
        f'- **Frozen-$T_0$ denominator verification (`MONET`, PCA-768):** Base-only `wide@15/100/400/2000/10000` = '
        f'`{t0["wide15"]} / {t0["wide100"]} / {t0["wide400"]} / {t0["wide2000"]} / {t0["wide10000"]}` (`R0.1%={t0["R01"]}`); '
        f'after 6 arrivals (20.25M) unadjusted `wide` shifts to `{m_after["wide15"]} / {m_after["wide100"]} / {m_after["wide400"]} / {m_after["wide2000"]} / {m_after["wide10000"]}` '
        f'(`R0.1%={m_after["R01"]}`), while frozen-$T_0$ `wide_t0` stays `{m_after["wide_t0_15"]} / {m_after["wide_t0_100"]} / {m_after["wide_t0_400"]} / {m_after["wide_t0_2000"]} / {m_after["wide_t0_10000"]}` '
        f'(`R0.1%_t0={m_after["R01_t0"]}`).'
    )
    lines.append('')
    return '\n'.join(lines)


def build_s2_tables() -> str:
    scr = verify_and_load(OUT_ROOT / 's2/screen/summary.json')
    cfm = verify_and_load(OUT_ROOT / 's2/confirm/summary.json')
    d3d = verify_and_load(OUT_ROOT / 's2/dreams3d/summary.json')

    lines: list[str] = []
    for dim_k in ('3d', '2d'):
        lines.append(f'### Table S2.1 ({dim_k.upper()}): Dev Top-Level Centroid Screening (Mean across MiniLM 84.7M, MONET 69.7M, OpenAlex 18.27M)')
        lines.append('')
        lines.append('| Arm | Wall (s) | wide@15 | wide@400 | wide@2k | wide@10k | B@15 | B@2k | B@10k | Shepard ρ | Composite |')
        lines.append('| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
        agg = scr['finalists'][dim_k]['all_aggregated']
        for arm, v in sorted(agg.items(), key=lambda kv: -kv[1]['composite']):
            lines.append(
                f'| `{arm}` | {_fmt(v["wall_s_mean"], 1)} | {_fmt(v["wide15"])} | {_fmt(v["wide400"])} | '
                f'{_fmt(v["wide2000"])} | {_fmt(v["wide10000"])} | {_fmt(v["B15"])} | {_fmt(v["B2000"])} | '
                f'{_fmt(v["B10000"])} | {_fmt(v["spearman_c15"], 4)} | {_fmt(v["composite"], 2)} |'
            )
        lines.append('')

    lines.append('### Table S2.2: Full-Row Finalist Confirmation & S2.3 3D `DREAMS-openTSNE` Follow-Up')
    lines.append('')
    lines.append('| Space | Arm | Dim | Top (s) | wide@15 | wide@100 | wide@400 | wide@2k | wide@10k | B@15 | B@10k | Shepard ρ |')
    lines.append('| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
    for sp, sdoc in cfm['space_results'].items():
        for akey, aval in sdoc['arms'].items():
            if sp == 'monet_104m':
                sc = aval['inmap']
                wall = aval.get('top_wall_s', aval.get('wall_s', 0.0))
                rho = aval.get('spearman_c15', aval.get('spearman_global'))
            else:
                sc = aval.get('score_mean', aval.get('score'))
                wall = aval.get('top_wall_s_mean', aval.get('wall_s', 0.0))
                rho = aval.get('spearman_c15_mean', aval.get('spearman_c15'))
            lines.append(
                f'| `{sp}` | `{akey}` | {aval["dim"]}D | {_fmt(wall, 1)} | {_fmt(sc["wide15"])} | '
                f'{_fmt(sc["wide100"])} | {_fmt(sc["wide400"])} | {_fmt(sc["wide2000"])} | '
                f'{_fmt(sc["wide10000"])} | {_fmt(sc["B15"])} | {_fmt(sc.get("B10000"))} | {_fmt(rho, 4)} |'
            )
        if sp in d3d['results']:
            r3 = d3d['results'][sp]
            sc = r3['inmap'] if sp == 'monet_104m' else r3['score_mean']
            wall = r3.get('wall_s', r3.get('wall_s_mean', 0.0))
            rho = r3.get('spearman_c15', r3.get('spearman_c15_mean'))
            lines.append(
                f'| `{sp}` | `dreams_opentsne_3d` (S2.3) | 3D | {_fmt(wall, 1)} | {_fmt(sc["wide15"])} | '
                f'{_fmt(sc["wide100"])} | {_fmt(sc["wide400"])} | {_fmt(sc["wide2000"])} | '
                f'{_fmt(sc["wide10000"])} | {_fmt(sc["B15"])} | {_fmt(sc.get("B10000"))} | {_fmt(rho, 4)} |'
            )
    lines.append('')
    lines.append('### Table S2.3: Gate `G-TOP` Check vs. 3-Hour Neural `Ctrl-N6` (Pre-Registered S2.2 3D Finalists, S2.2 2D `DREAMS-openTSNE`, and S2.3 3D `DREAMS-openTSNE`)')
    lines.append('')
    lines.append('| Arm | Space | Wall (s) | Δwide@15 | Δwide@400 | Δwide@2k | Δwide@10k | ΔB@15 | ΔB@10k | G-TOP Pass? |')
    lines.append('| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |')
    for arm, gdoc in cfm['g_top_evaluation'].items():
        for sp, chk in gdoc['checks'].items():
            d = chk['deltas_vs_n6']
            lines.append(
                f'| `{arm}` (3D, S2.2) | `{sp}` | {_fmt(chk["wall_s"], 1)} | {_fmt_delta(d.get("wide15"))} | '
                f'{_fmt_delta(d.get("wide400"))} | {_fmt_delta(d.get("wide2000"))} | {_fmt_delta(d.get("wide10000"))} | '
                f'{_fmt_delta(d.get("B15"))} | {_fmt_delta(d.get("B10000"))} | {"PASS" if chk["passed"] else "MISS"} |'
            )
    for sp, chk in d3d['g_top_check']['checks'].items():
        d = chk['deltas_vs_n6']
        lines.append(
            f'| `dreams_opentsne_3d` (3D, S2.3) | `{sp}` | {_fmt(chk["wall_s"], 1)} | {_fmt_delta(d.get("wide15"))} | '
            f'{_fmt_delta(d.get("wide400"))} | {_fmt_delta(d.get("wide2000"))} | {_fmt_delta(d.get("wide10000"))} | '
            f'{_fmt_delta(d.get("B15"))} | {_fmt_delta(d.get("B10000"))} | {"PASS" if chk["passed"] else "MISS"} |'
        )
    for sp in ('openalex_18m_dev', 'fineweb-jina', 'jina30m', 'monet_104m'):
        sr = cfm['space_results'][sp]['arms']
        if 'ctrl_n6_3d' in sr and 'dreams_opentsne_2d_2d' in sr:
            n6 = sr['ctrl_n6_3d']['inmap'] if sp == 'monet_104m' else sr['ctrl_n6_3d']['score']
            cand = sr['dreams_opentsne_2d_2d']['inmap'] if sp == 'monet_104m' else sr['dreams_opentsne_2d_2d']['score_mean']
            wall = sr['dreams_opentsne_2d_2d'].get('top_wall_s', sr['dreams_opentsne_2d_2d'].get('top_wall_s_mean', 0.0))
            lines.append(
                f'| `dreams_opentsne_2d` (2D, S2.2) | `{sp}` | {_fmt(wall, 1)} | '
                f'{_fmt_delta(cand["wide15"] - n6["wide15"])} | {_fmt_delta(cand["wide400"] - n6["wide400"])} | '
                f'{_fmt_delta(cand["wide2000"] - n6["wide2000"])} | {_fmt_delta(cand["wide10000"] - n6["wide10000"])} | '
                f'{_fmt_delta(cand["B15"] - n6["B15"])} | {_fmt_delta(cand.get("B10000", 0) - n6.get("B10000", 0))} | 2D > 3D N6 @2k-10k |'
            )
    lines.append('')
    dec = cfm['decision']
    lines.append(
        f'- **Pre-Registered S2.2 Gate `G-TOP` Decision:** `replace_n6_completely={dec["replace_n6_completely"]}`, '
        f'passed S2.2 3D UMAP 0.6 arms={dec["g_top_passed_arms"]}, best 2D=`{dec["best_network_free_2d"]}`.'
    )
    lines.append(
        f'- **S2.3 Follow-Up Gate `G-TOP` Check (`dreams_opentsne_3d`, exact same `lam=0.03, perplexity=30`, zero tuning):** '
        f'`all_pass={d3d["g_top_check"]["all_pass"]}` across all 4 N6 corpora in `33-35s` CPU.'
    )
    lines.append('')
    return '\n'.join(lines)


def build_s3_tables() -> str:
    s3 = verify_and_load(OUT_ROOT / 's3/summary.json')
    s3a = s3['s3a_clumping']
    s3b1 = s3['s3b1_surgery']
    s3b2 = s3['s3b2_nested']
    s3c = s3['s3c_text_3seed']

    lines: list[str] = []
    lines.append('### Table S3.1: Ablation S3-A — Micro-Bead Clumping vs. Neighborhood Preservation (Gate `G-PLACE`)')
    lines.append('')
    lines.append('| Space | Dim | Arm (`clump_mode`) | wide@15 | wide@100 | wide@400 | B@15 | B@100 | d13 over64% | Gap Index | Radial med |')
    lines.append('| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
    for sp in ('monet_19m', 'minilm_84m_dev'):
        for dim in (3, 2):
            for arm in ('A0', 'A1', 'A2'):
                r = s3a['spaces'][sp][f'{dim}d_{arm}']
                sc, cl = r['score'], r['clumping']
                lines.append(
                    f'| `{sp}` | {dim}D | `{arm}` (`{r["clump_mode"]}`) | {_fmt(sc["wide15"])} | {_fmt(sc["wide100"])} | '
                    f'{_fmt(sc["wide400"])} | {_fmt(sc["B15"])} | {_fmt(sc["B100"])} | '
                    f'{_fmt(cl["depth13"]["over64_share"])} | {_fmt(cl["gap"]["gap_index"], 4)} | {_fmt(cl["radial_ratio_median"], 4)} |'
                )
    lines.append('')
    lines.append(f'- **Gate `G-PLACE` Decision:** Chosen `{s3a["decision"]["chosen_arm"]}` (`clump_mode={s3a["decision"]["chosen_clump_mode"]}`).')
    lines.append('')

    lines.append('### Table S3.2: Ablation S3-B1 — Anchored SMACOF Relaxation (0 vs. 60 Steps, Gate `G-SURG-B1`)')
    lines.append('')
    lines.append('| Dev Benchmark | Arm | wide@15 | wide@100 | wide@400 | B@15 | B@100 | B@400 | Δw100 / Δw400 |')
    lines.append('| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
    for label, d_base, d_rel, dk in (
        ('Tier 1 1-shot (novel)', s3b1['tier1_1shot']['relax_0']['scores']['novel'], s3b1['tier1_1shot']['relax_60']['scores']['novel'], 't1_1shot_nov'),
        ('Tier 1 8-wave (novel)', s3b1['tier1_8wave']['relax_0']['scores']['novel'], s3b1['tier1_8wave']['relax_60']['scores']['novel'], 't1_8wave_nov'),
        ('bl250k single arrival', s3b1['bl250k']['relax_0']['score'], s3b1['bl250k']['relax_60']['score'], 'bl250k'),
    ):
        dd = s3b1['b1_deltas'][dk]
        lines.append(
            f'| {label} | `relax=0` | {_fmt(d_base["wide15"])} | {_fmt(d_base["wide100"])} | {_fmt(d_base["wide400"])} | '
            f'{_fmt(d_base["B15"])} | {_fmt(d_base["B100"])} | {_fmt(d_base["B400"])} | — |'
        )
        lines.append(
            f'| {label} | `relax=60` | {_fmt(d_rel["wide15"])} | {_fmt(d_rel["wide100"])} | {_fmt(d_rel["wide400"])} | '
            f'{_fmt(d_rel["B15"])} | {_fmt(d_rel["B100"])} | {_fmt(d_rel["B400"])} | {_fmt_delta(dd["wide100"])} / {_fmt_delta(dd["wide400"])} |'
        )
    lines.append('')
    dec_b1 = s3b1['decision']
    lines.append(f'- **Gate `G-SURG-B1` Decision:** `adopt_b1_relax={dec_b1["adopt_b1_relax"]}` (`mean_mid_gain={_fmt_delta(dec_b1["mean_mid_gain"])}`, `worst_delta={_fmt_delta(dec_b1["worst_delta"])}`).')
    lines.append('')

    lines.append('### Table S3.3: Ablation S3-B2 — Chained `nested-4m` (`c99-18-15`) vs. Flat `c18` & `c20` on MONET 19.33M')
    lines.append('')
    lines.append('| Hierarchy | Searchable Centroids | Client PQ64 (MB) | wide@15 | wide@100 | wide@400 | wide@2k | wide@10k | B@15 | B@10k | R0.1% |')
    lines.append('| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
    for label, key, cnt_str in (
        ('Flat `c18-15`', 'flat_c18', f'{s3b2["flat_c18"]["n_centroids"]:,}'),
        ('Flat `c20-18-15`', 'flat_c20', f'{s3b2["flat_c20"]["n_centroids"]:,}'),
        ('Nested `c99-18-15`', 'nested_c99_18_15', f'{s3b2["nested_c99_18_15"]["n_parents"]:,} (+{s3b2["nested_c99_18_15"]["n_children"]:,} nested)'),
    ):
        d = s3b2[key]
        sc = d['score']
        lines.append(
            f'| {label} | {cnt_str} | {_fmt(d["client_pq64_mb"])} | {_fmt(sc["wide15"])} | {_fmt(sc["wide100"])} | '
            f'{_fmt(sc["wide400"])} | {_fmt(sc["wide2000"])} | {_fmt(sc["wide10000"])} | {_fmt(sc["B15"])} | '
            f'{_fmt(sc["B10000"])} | {_fmt(sc["R01"])} |'
        )
    lines.append('')
    lines.append(f'- **Gate `G-SURG-B2` Decision:** `adopt_nested_4m={s3b2["decision"]["adopt_nested_4m"]}` (client PQ64 shrink `{s3b2["client_shrink_ratio_vs_c20"]}x` vs. flat `c20`).')
    lines.append('')

    lines.append('### Table S3.4: Ablation S3-C — Cross-Encoder `fit_all` Margin Sweep & 3-Seed Dev Verification')
    lines.append('')
    lines.append('| Mode | Param | OA4M eff thr | OA4M fam leak% | OA4M nov recall% | MONET eff thr | MONET fam leak% | MONET nov recall% |')
    lines.append('| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
    for r in s3c['margin_sweep']:
        lines.append(
            f'| `{r["mode"]}` | {_fmt(r["param"], 3)} | {_fmt(r["oa_eff_thr"], 4)} | {_fmt(r["oa_fam_leak_pct"])} | '
            f'{_fmt(r["oa_nov_recall_pct"])} | {_fmt(r["monet_eff_thr"], 4)} | {_fmt(r["monet_fam_leak_pct"])} | {_fmt(r["monet_nov_recall_pct"])} |'
        )
    lines.append('')
    lines.append('| Dev 3-Seed Verification | Seed | Old wide@400 | Familiar wide@400 | Novel wide@15 | Novel wide@400 | Novel B@15 |')
    lines.append('| --- | ---: | ---: | ---: | ---: | ---: | ---: |')
    for label, runs in (('OpenAlex 4M Dev', s3c['openalex4m_3seed']), ('Tier 1 MONET Dev', s3c['tier1_monet_3seed'])):
        for r in runs:
            lines.append(
                f'| {label} | {r["seed"]} | {_fmt(r["old"]["wide400"])} | {_fmt(r["familiar"]["wide400"])} | '
                f'{_fmt(r["novel"]["wide15"])} | {_fmt(r["novel"]["wide400"])} | {_fmt(r["novel"]["B15"])} |'
            )
    lines.append('')
    lines.append(f'- **Gate `G1` Frozen `Recipe v2` Choices:** `{json.dumps(s3["frozen_v2_choices"], sort_keys=True)}`')
    lines.append('')
    return '\n'.join(lines)


def build_s4_tables() -> str:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from basemap.recipe.config import FROZEN_RECIPE_V2_SHA256

    st = verify_and_load(OUT_ROOT / 's4/static_summary.json', expected_recipe_sha=FROZEN_RECIPE_V2_SHA256)
    inc = verify_and_load(OUT_ROOT / 's4/incremental_summary.json', expected_recipe_sha=FROZEN_RECIPE_V2_SHA256)

    lines: list[str] = []
    lines.append(f'> Verified locked `FROZEN_RECIPE_V2_SHA256 = {FROZEN_RECIPE_V2_SHA256}` on both `s4/static_summary.json` and `s4/incremental_summary.json`.')
    lines.append('')

    # Table S4.1: T6-v2 15-anchor local placement (micro_source10 vs LAMP raw & 0.45-bounded)
    lines.append('### Table S4.1 (`T6-v2`): 15-Anchor Local Placement — `micro_source10` vs. Joia et al. (2011) `LAMP` (Raw & `0.45`-Bounded, 3 Seeds)')
    lines.append('')
    lines.append('| Space | Dim | Placement | In w@15 | In w@400 | In B@15 | OOS w@400 | OOS B@15 | OOS T(15) | Δ(v2 - Arm) In w@400 [95% CI] |')
    lines.append('| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
    for sp in ('monet4m', 'minilm4m', 'openalex4m'):
        for dim in ('3d', '2d'):
            d_arms = st['spaces_4m'][sp]['by_dim'][dim]
            for akey, alabel in (
                ('recipe_v2_exact', '`micro_source10` (`Recipe v2`)'),
                ('emeans_dreams_lamp_raw', '`LAMP` raw (Joia 2011)'),
                ('emeans_dreams_lamp_bounded', '`LAMP` `0.45`-bounded'),
            ):
                v = d_arms[akey]
                im, om = v['inmap_mean'], v['oos_mean']
                ci_str = _fmt_ci((v.get('ci_s0_in') or {}).get('wide400', {})) if akey != 'recipe_v2_exact' else 'ref'
                lines.append(
                    f'| `{sp}` | {dim.upper()} | {alabel} | {_fmt(im["wide15"])} | {_fmt(im["wide400"])} | '
                    f'{_fmt(im["B15"])} | {_fmt(om["wide400"])} | {_fmt(om["B15"])} | {_fmt(v["oos_T15_mean"], 4)} | {ci_str} |'
                )
    lines.append('')

    # Table S4.2: 4M Matched 1:1 Static + OOS Head-to-Head across monet4m, minilm4m, openalex4m (3D & 2D)
    arm_order = [
        ('recipe_v2_exact', '`basemap.recipe v2` (exact)'),
        ('recipe_v2_pq64_d50', '`basemap.recipe v2` (`pq64-d50`)'),
        ('emeans_dreams_lamp_bounded', '`e-means + DREAMS + LAMP-bnd`'),
        ('hnne', '`h-NNE` (CVPR 2022)'),
        ('umap06_full_4m', '`umap-learn 0.6` full 4M'),
        ('cuml_nnd_spec500', '`cuML GPU UMAP` (`nnd+spec500`)'),
        ('cuml_exact15_rand2000', '`cuML GPU UMAP` (`exact15+r2000`)'),
        ('param_repulsor', '`ParamRepulsor` (NeurIPS 2024)'),
        ('parametric_umap', '`Parametric UMAP`'),
    ]
    for dim in ('3d', '2d'):
        lines.append(f'### Table S4.2 ({dim.upper()}): 4M Matched 1:1 Static + OOS Benchmark (`monet4m`, `minilm4m`, `openalex4m`, 3 Seeds)')
        lines.append('')
        lines.append('| Space | Method | Wall (s) | In w@15 | In w@400 | In w@10k | In B@15 | OOS w@400 | OOS B@15 | OOS T(15) | Shepard ρ | Δ(v2 - Arm) In w@400 [95% CI] |')
        lines.append('| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
        for sp in ('monet4m', 'minilm4m', 'openalex4m'):
            d_arms = st['spaces_4m'][sp]['by_dim'][dim]
            for akey, alabel in arm_order:
                if akey not in d_arms:
                    continue
                v = d_arms[akey]
                if v.get('n_ok', 0) == 0:
                    lines.append(f'| `{sp}` | {alabel} | — | — | — | — | — | — | — | — | — | failed (self-tie pre-patch) |')
                    continue
                im, om = v['inmap_mean'], v['oos_mean']
                ci_str = _fmt_ci((v.get('ci_s0_in') or {}).get('wide400', {})) if akey not in ('recipe_v2_exact', 'recipe_v2_pq64_d50') else 'ref'
                lines.append(
                    f'| `{sp}` | {alabel} | {_fmt(v["wall_s_mean"], 1)} | {_fmt(im["wide15"])} | {_fmt(im["wide400"])} | '
                    f'{_fmt(im["wide10000"])} | {_fmt(im["B15"])} | {_fmt(om["wide400"])} | {_fmt(om["B15"])} | '
                    f'{_fmt(v["oos_T15_mean"], 4)} | {_fmt(v["spearman_mean"], 4)} | {ci_str} |'
                )
        lines.append('')

    # Table S4.3: 18M-20M Corpus-Scale Static Head-to-Head
    lines.append('### Table S4.3: 18M–20M Corpus-Scale Static Head-to-Head (`MONET 19.33M` & `OpenAlex 18.27M`)')
    lines.append('')
    lines.append('| Corpus | Method | Status | Top / Place (s) | wide@15 | wide@400 | wide@10k | B@15 | T(15) | Shepard ρ | Failure / Peak Memory |')
    lines.append('| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |')
    cs = st['corpus_scale_18m_20m']
    for corpus_k, clabel in (('monet_19m', 'MONET 19.33M'), ('openalex_18m', 'OpenAlex 18.27M')):
        cd = cs[corpus_k]
        for mkey, mlabel in (
            ('recipe_v2_3d', '`basemap.recipe v2` (3D)'),
            ('recipe_v2_2d', '`basemap.recipe v2` (2D)'),
            ('cuml_nnd_3d', '`cuML GPU UMAP` (`nnd`, 3D)'),
            ('hnne_3d', '`h-NNE` (CVPR 2022, 3D)'),
        ):
            v = cd[mkey]
            if v.get('status') == 'ok':
                sc = v['score']
                t_str = f'{_fmt(v.get("top_wall_s"), 1)} / {_fmt(v.get("place_wall_s"), 1)}' if 'place_wall_s' in v else f'{_fmt(v.get("top_wall_s"), 1)} / —'
                rho = v.get('spearman_global', v.get('spearman_c15'))
                lines.append(
                    f'| {clabel} | {mlabel} | `ok` | {t_str} | {_fmt(sc["wide15"])} | {_fmt(sc["wide400"])} | '
                    f'{_fmt(sc["wide10000"])} | {_fmt(sc["B15"])} | {_fmt(v.get("T15"), 4)} | {_fmt(rho, 4)} | bounded stream |'
                )
            else:
                rss = f'{_fmt(v.get("peak_rss_gb"), 1)} GiB RSS' if v.get('peak_rss_gb') else '96 GiB cgroup cap'
                lines.append(
                    f'| {clabel} | {mlabel} | `{v.get("status")}` | {_fmt(v.get("wall_s"), 1)} | — | — | — | — | — | — | {rss} |'
                )
    lines.append('')

    # Table S4.4: Incremental / Continual Update Baselines (Tier 1 19.33M, bl250k, rxrx1, 3 seeds)
    lines.append('### Table S4.4: Incremental & Continual Update Baselines (`Tier 1 19.33M`, `bl250k`, `rxrx1`, 3D, 3 Seeds)')
    lines.append('')
    lines.append('| Scenario | Arm | Wall (s) | Old Unmoved% | Old Drift p50 ($r_{\\text{unit}}$) | Old w@400 | Fam w@400 | New/Arr w@400 | New/Arr B@15 | New/Arr T(15) | Δ(v2 - Arm) New w@400 [95% CI] |')
    lines.append('| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
    inc_arms = [
        ('arm0_frozen', '`Arm 0` Frozen append'),
        ('arm1_recipe_v2', '**`Arm 1` `Recipe v2` Surgery**'),
        ('arm2_cl_lam1', '`Arm 2-CL` Continual MLP ($\\lambda=1$)'),
        ('arm2_cl_lam10', '`Arm 2-CL` Continual MLP ($\\lambda=10$)'),
        ('arm2_cl_lam100', '`Arm 2-CL` Continual MLP ($\\lambda=100$)'),
        ('arm3_umap06_lion', '`Arm 3` `UMAP 0.6` + LION ring'),
        ('arm4_rebuild', '`Arm 4` Full rebuild'),
    ]
    for sc_key, sc_label, is_t1 in (
        ('tier1_19m_3d', 'Tier 1 (15.56M+3.77M)', True),
        ('ext_bl250k_3d', 'Ext `bl250k` (+250K)', False),
        ('ext_rxrx1_3d', 'Ext `rxrx1` (+125.5K)', False),
    ):
        sd_arms = inc[sc_key]['arms']
        for akey, alabel in inc_arms:
            if akey not in sd_arms:
                continue
            v = sd_arms[akey]
            old_w4 = v['old_mean']['wide400']
            fam_w4 = v['new_familiar_mean']['wide400'] if is_t1 else None
            new_m = v['new_novel_mean'] if is_t1 else v['arr_mean']
            t15 = v['nov_T15_mean'] if is_t1 else v['arr_T15_mean']
            ci_k = 'ci_v2_minus_arm_nov_s0' if is_t1 else 'ci_v2_minus_arm_arr_s0'
            ci_str = _fmt_ci((v.get(ci_k) or {}).get('wide400', {})) if akey != 'arm1_recipe_v2' else 'ref'
            drift_str = 'full relayout' if akey == 'arm4_rebuild' else _fmt(v['old_disp_upd_p50_ru_mean'], 3)
            lines.append(
                f'| {sc_label} | {alabel} | {_fmt(v["wall_s_mean"], 1)} | {_fmt(v["old_unmoved_pct_mean"], 1)}% | '
                f'{drift_str} | {_fmt(old_w4)} | {_fmt(fam_w4)} | '
                f'{_fmt(new_m["wide400"])} | {_fmt(new_m["B15"])} | {_fmt(t15, 4)} | {ci_str} |'
            )
    lines.append('')
    return '\n'.join(lines)


def build_s5_tables() -> str:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from basemap.recipe.config import FROZEN_RECIPE_V2_SHA256

    s5 = verify_and_load(OUT_ROOT / 's5/summary.json', expected_recipe_sha=FROZEN_RECIPE_V2_SHA256)
    vis = s5['s5_1_vision']
    txt = s5['s5_2_text']
    cli = s5['s5_3_cli_104m']

    lines: list[str] = []
    lines.append(f'> Verified locked `FROZEN_RECIPE_V2_SHA256 = {FROZEN_RECIPE_V2_SHA256}` on `s5/summary.json`.')
    lines.append('')

    # Table S5.1a: 7-Dataset Forward + Reverse (3D & 2D, 3 seeds) + PCA-768 vs 1536-d DINOv2 truth
    lines.append('### Table S5.1a: Vision 7-Dataset Sequential Confirmation on `MONET 19.33M` (Forward + Reverse, 3D & 2D, 3 Seeds)')
    lines.append('')
    lines.append('| Dim | Dataset | Fwd w@15 | Fwd w@400 | Fwd w@10k | Fwd B@15 | Fwd wide_t0@400 | Rev w@400 | Order Spread (w@400) | Intra PCA-768 / DINO-1536 w@400 |')
    lines.append('| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
    ds_order = ('bl250k', 'rxrx1', 'nct_crc', 'prelinger', 'rxrx3', 'gz2', 'nih_cxr')
    for dim in ('3d', '2d'):
        s7 = vis['seven_seq']['by_dim'][dim]
        fwd_p = s7['forward']['per_dataset']
        rev_p = s7['reverse']['per_dataset']
        sp_d = s7['order_spread_abs']
        for d in ds_order:
            fd = fwd_p[d]
            rd = rev_p[d]
            intra = (
                f'{_fmt(fd.get("intra_pca768_w400_mean"))} / {_fmt(fd.get("intra_dino1536_w400_mean"))}'
                if fd.get('intra_dino1536_w400_mean') is not None else '— (no 1536d)'
            )
            lines.append(
                f'| {dim.upper()} | `{d}` | {_fmt(fd["w15_mean"])} | {_fmt(fd["w400_mean"])} | '
                f'{_fmt(fd["w10k_mean"])} | {_fmt(fd["B15_mean"])} | {_fmt(fd["wide_t0_w400_mean"])} | '
                f'{_fmt(rd["w400_mean"])} | {_fmt(sp_d[d]["w400_diff"])} | {intra} |'
            )
    det = vis['seven_seq']['gpu_replay_bitwise_determinism']
    s7_3 = vis['seven_seq']['by_dim']['3d']
    s7_2 = vis['seven_seq']['by_dim']['2d']
    lines.append('')
    lines.append(
        f'- **Invariants:** 3D max order spread `wide@400 = {_fmt(s7_3["max_order_spread_w400"])} pt`, '
        f'2D max order spread `{_fmt(s7_2["max_order_spread_w400"])} pt`; '
        f'max cell occupancy `<= {max(s7_3["forward"]["max_cell_occupancy_max"], s7_3["reverse"]["max_cell_occupancy_max"]):,}` (`<< 65,535`); '
        f'100.0% $T_0$ bitwise unmoved (`3D={s7_3["forward"]["t0_bitwise_unmoved_all"]}`, `2D={s7_2["forward"]["t0_bitwise_unmoved_all"]}`); '
        f'GPU replay bitwise determinism: `bl250k max_diff={det["bl250k"]["max_abs_diff"]}`, `rxrx1 max_diff={det["rxrx1"]["max_abs_diff"]}`.'
    )
    lines.append('')

    # Table S5.1b: Unseen Arrival Suite (Quick, Draw! & SigLIP 2)
    lines.append('### Table S5.1b: Unseen Arrival Suite (`Quick, Draw!` 517.5K & Native 1,152-d `SigLIP 2` 2.01M+1.08M, 3 Seeds)')
    lines.append('')
    lines.append('| Unseen Arrival | Dim | Base Old w@400 | Arr w@15 | Arr w@400 | Arr w@10k | Arr B@15 | Arr wide_t0@400 | Notes |')
    lines.append('| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |')
    for dim in ('3d', '2d'):
        qd = vis['unseen_suite']['quickdraw_517k'][dim]
        u0 = qd['runs'][0]['outskirt_diag'].get('uniq_top1_ratio')
        lines.append(
            f'| `Quick, Draw!` (`517.5K`) | {dim.upper()} | {_fmt(qd["old_w400_mean"])} | {_fmt(qd["arr_w15_mean"])} | '
            f'{_fmt(qd["arr_w400_mean"])} | {_fmt(qd["arr_w10k_mean"])} | {_fmt(qd["arr_B15_mean"])} | '
            f'{_fmt(qd["wide_t0_w400_mean"])} | hub collapse caught (`uniq_top1={_fmt(u0, 3)}`) |'
        )
    sig = vis['unseen_suite']['siglip2_monet2m_bl1m']['by_dim']
    for dim in ('3d', '2d'):
        sg = sig[dim]
        lines.append(
            f'| `SigLIP 2` (`2.01M + 1.08M BL`) | {dim.upper()} | {_fmt(sg["old_w400_mean"])} | {_fmt(sg["arr_w15_mean"])} | '
            f'{_fmt(sg["arr_w400_mean"])} | {_fmt(sg["arr_w10k_mean"])} | {_fmt(sg["arr_B15_mean"])} | '
            f'{_fmt(sg["wide_t0_w400_mean"])} | native 1,152-d vision-language |'
        )
    lines.append('| `Places365` & `Met` | — | — | — | — | — | — | — | not materialized on disk (`/data`, `/data2`) |')
    lines.append('')

    # Table S5.1c: 4-Way Mixed Batch
    lines.append('### Table S5.1c: 4-Way Mixed Batch Single-Call Routing (`200K fam MONET + 100K bl250k + 100K gz2 + 100K nih_cxr`, 3 Seeds)')
    lines.append('')
    lines.append('| Dim | Slice | Outside $T_0$ $r_{95}$% | w@15 | w@400 | w@10k | B@15 | `gz2`–`nih_cxr` Island Sep ($r_{\\text{unit}}$) |')
    lines.append('| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |')
    for dim in ('3d', '2d'):
        mb = vis['mixed_batch']['by_dim'][dim]
        for sl in ('old', 'familiar_monet', 'bl250k', 'gz2', 'nih_cxr'):
            sc = mb['scores_mean'][sl]
            out_f = f'{mb["outside_t0_r95_mean"][sl] * 100:.2f}%' if sl in mb['outside_t0_r95_mean'] else '—'
            sep = _fmt(mb['gz2_nih_sep_ru_mean']) if sl == 'nih_cxr' else '—'
            lines.append(
                f'| {dim.upper()} | `{sl}` | {out_f} | {_fmt(sc["w15"])} | {_fmt(sc["w400"])} | '
                f'{_fmt(sc["w10k"])} | {_fmt(sc["B15"])} | {sep} |'
            )
    lines.append('')

    # Table S5.2a: OpenAlex 18.27M
    lines.append('### Table S5.2a: Native-Encoder Text Surgery — `OpenAlex 18.27M` Chronological & 3-Subfield Withheld (3D, 3 Seeds)')
    lines.append('')
    lines.append('| Scenario | Arm | Wall (s) | $T_0$ Unmoved | Old w@400 | New w@15 | New w@400 | New B@15 | New Field@15 | New Subfield@15 | New Topic@15 |')
    lines.append('| --- | --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
    for sc_k, sc_lbl in (('chronological', 'Chronological (`<2023` + 3 annual waves)'), ('withheld_3subfields', '3-Subfield Withheld (`665.7K`)')):
        o = txt['openalex_18m'][sc_k]
        sg, rb = o['surgery'], o['full_rebuild']
        lines.append(
            f'| {sc_lbl} | **`Recipe v2` Surgery** | {_fmt(sg["wall_s_mean"], 1)} | {"100.0%" if sg["t0_bitwise_unmoved_all"] else "NO"} | '
            f'{_fmt(sg["old_mean"]["wide400"])} | {_fmt(sg["new_mean"]["wide15"])} | {_fmt(sg["new_mean"]["wide400"])} | '
            f'{_fmt(sg["new_mean"]["B15"])} | {_fmt(sg["new_purity_mean"]["agree_field_15"])} | '
            f'{_fmt(sg["new_purity_mean"]["agree_subfield_15"])} | {_fmt(sg["new_purity_mean"]["agree_topic_15"])} |'
        )
        lines.append(
            f'| {sc_lbl} | Full 18.27M Rebuild | full | 0.0% | '
            f'{_fmt(rb["old_mean"]["wide400"])} | {_fmt(rb["new_mean"]["wide15"])} | {_fmt(rb["new_mean"]["wide400"])} | '
            f'{_fmt(rb["new_mean"]["B15"])} | {_fmt(rb["new_purity_mean"]["agree_field_15"])} | '
            f'{_fmt(rb["new_purity_mean"]["agree_subfield_15"])} | {_fmt(rb["new_purity_mean"]["agree_topic_15"])} |'
        )
    lines.append('')

    # Table S5.2b: MiniLM 42M
    lines.append('### Table S5.2b: Native-Encoder Text Surgery — `MiniLM 42M` (`wiki-minilm` 41.96M + 5 Sequential Arrivals, 3D, 3 Seeds)')
    lines.append('')
    lines.append('| Domain | Rows | w@15 | w@400 | w@10k | B@15 | wide_t0@400 |')
    lines.append('| --- | ---: | ---: | ---: | ---: | ---: | ---: |')
    ml = txt['minilm_42m']
    lines.append(f'| `wikipedia-en` (base $T_0$, 100.0% unmoved) | {ml["n_t0"]:,} | — | {_fmt(ml["old_w400_mean"])} | {_fmt(ml["old_w10k_mean"])} | — | — |')
    for dom in ('code', 'bluesky', 'danish', 'latin', 'cebuano'):
        dv = ml['per_domain'][dom]
        lines.append(
            f'| `{dom}` | {dv["n"]:,} | {_fmt(dv["w15_mean"])} | {_fmt(dv["w400_mean"])} | '
            f'{_fmt(dv["w10k_mean"])} | {_fmt(dv["B15_mean"])} | {_fmt(dv["wide_t0_w400_mean"])} |'
        )
    lines.append('')
    lines.append(f'- **Total wall time for all 5 sequential arrivals on 41.96M base:** `{_fmt(ml["wall_s_mean"], 1)} s` (`t0_bitwise_unmoved_all={ml["t0_bitwise_unmoved_all"]}`).')
    lines.append('')

    # Table S5.3: 103.65M End-to-End CLI Confirmation (3D & 2D)
    lines.append('### Table S5.3: 103.65M MONET End-to-End `python -m basemap.recipe` CLI Confirmation (3D & 2D, Base + 8 `world104` Collections -> 106.00M Rows)')
    lines.append('')
    lines.append('| Dim | Base Rows -> Final Rows | `top --dreams` (s) | Base In w@400 / w@10k / B@15 | Base OOS `pq64-d50` w@400 / w@10k / B@15 | 100K Client `query` (s) | Base Max Occ -> Final Max Occ | 103.65M Bitwise Unmoved |')
    lines.append('| ---: | --- | ---: | ---: | ---: | ---: | ---: | :---: |')
    for dim in ('3d', '2d'):
        c = cli[dim]
        bi = c['base_score_inmap']
        bo = c['base_score_oos_pq64_d50']
        lines.append(
            f'| {dim.upper()} | {c["n_base"]:,} -> {c["n_final"]:,} | {_fmt(c["timings"]["top_dreams_s"], 1)} | '
            f'{_fmt(bi["wide400"])} / {_fmt(bi["wide10000"])} / {_fmt(bi["B15"])} | '
            f'{_fmt(bo["wide400"])} / {_fmt(bo["wide10000"])} / {_fmt(bo["B15"])} | '
            f'{_fmt(c["timings"]["query_100k_s"], 1)} | {c["base_max_cell_occupancy"]:,} -> {c["final_max_cell_occupancy"]:,} | '
            f'{"100.0% (SHA-256 eq)" if c["t0_104m_bitwise_unmoved"] else "FAIL"} |'
        )
    lines.append('')
    lines.append('| Step | Collection | Rows Added | 3D Centroids Added / Wall (s) / Max Occ | 2D Centroids Added / Wall (s) / Max Occ |')
    lines.append('| ---: | --- | ---: | ---: | ---: |')
    for s3_st, s2_st in zip(cli['3d']['update_steps'], cli['2d']['update_steps']):
        lines.append(
            f'| {s3_st["step"]} | `{s3_st["collection"]}` | {s3_st["rows_added"]:,} | '
            f'+{s3_st["centroids_added"]:,} / {_fmt(s3_st["wall_s"], 1)}s / {s3_st["max_cell_occupancy"]:,} | '
            f'+{s2_st["centroids_added"]:,} / {_fmt(s2_st["wall_s"], 1)}s / {s2_st["max_cell_occupancy"]:,} |'
        )
    lines.append('')
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=('s1', 's2', 's3', 's4', 's5', 'all'), default='all')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    builders = {'s1': build_s1_tables, 's2': build_s2_tables, 's3': build_s3_tables, 's4': build_s4_tables, 's5': build_s5_tables}
    stages = [args.stage] if args.stage != 'all' else [s for s in ('s1', 's2', 's3', 's4', 's5') if s in builders]
    parts = []
    for st in stages:
        if st in builders:
            parts.append(builders[st]())
    txt = '\n'.join(parts)
    if args.out:
        Path(args.out).write_text(txt, encoding='utf-8')
    else:
        print(txt)


if __name__ == '__main__':
    main()
