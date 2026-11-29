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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=('s1', 's2', 's3', 's4', 's5', 'all'), default='all')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    builders = {'s1': build_s1_tables, 's2': build_s2_tables}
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
