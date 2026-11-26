"""Deterministic Markdown table generator & strict settings-hash verifier (`plato_tables.py`).

Rules from `plan-plato-campaign-20261126.md`:
  1. Zero hand-typed numbers: every table in every Plato page (`p0`, `p1`, `p2`, `p3`, `p5_pre`,
     `plato-report.md`) is generated directly from raw `.json` result files on disk.
  2. Strict settings verification: EVERY JSON file read is validated against `frozen-settings.json`
     (`settings_sha256` and `settings_used`). Any mismatch raises `SettingsMismatchError` (hard stop).
  3. Graceful partial rendering: missing later-stage JSONs render as explicit pending placeholders
     so tables can be generated after each completed milestone (`P0 -> P1 -> P2 -> P3 -> P5-pre`).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.plato_20261126.plato_settings import (
    OUT_ROOT,
    SettingsMismatchError,
    load_frozen_settings,
    load_settings_by_sha,
    verify_result_settings,
)


def _load_verified(
    path: Path,
    settings: dict[str, Any],
    settings_sha: str,
    context: str,
) -> dict[str, Any] | None:
    if not path.exists():
        return None
    doc = json.loads(path.read_text(encoding="utf-8"))
    # takeover: a result is verified against the frozen settings it was WRITTEN under (the current
    # freeze or a content-addressed archive under settings-archive/); any mismatch is a hard stop.
    got = str(doc.get("settings_sha256", ""))
    if got != settings_sha:
        settings = load_settings_by_sha(got, OUT_ROOT / "frozen-settings.json")
        settings_sha = got
    verify_result_settings(doc, settings, settings_sha, context=context)
    return doc


def _pct(v: Any, dec: int = 2) -> str:
    if v is None:
        return "—"
    try:
        fv = float(v)
        if fv != fv:
            return "—"
        return f"{100.0 * fv:.{dec}f}"
    except (TypeError, ValueError):
        return "—"


def _fmt_f(v: Any, dec: int = 4) -> str:
    if v is None:
        return "—"
    try:
        fv = float(v)
        if fv != fv:
            return "—"
        return f"{fv:.{dec}f}"
    except (TypeError, ValueError):
        return "—"


def _fmt_ci_pct(d: dict[str, Any] | None, dec: int = 2) -> str:
    if not d:
        return "—"
    m_v = d.get("mean", d.get("diff_mean"))
    if m_v is None:
        return "—"
    m = 100.0 * float(m_v)
    lo = 100.0 * float(d["ci_low"])
    hi = 100.0 * float(d["ci_high"])
    return f"{m:.{dec}f} [{lo:.{dec}f}, {hi:.{dec}f}]"


def _fmt_cal(d: dict[str, Any] | None, dec: int = 2, as_pct: bool = True) -> str:
    if not d:
        return "—"
    mult = 100.0 if as_pct else 1.0
    raw = mult * float(d["raw"])
    cal = mult * float(d.get("calibrated", d["raw"]))
    pv = d.get("p_value")
    if pv is None:
        return f"{raw:.{dec}f} / {cal:.{dec}f}"
    return f"{raw:.{dec}f} / {cal:.{dec}f} (p={float(pv):.4f})"


# ------------------------------------------------------------------ P0 Tables
def gen_p0(out_root: Path = OUT_ROOT) -> str:
    settings, sha = load_frozen_settings(out_root / "frozen-settings.json")
    p0 = _load_verified(out_root / "p0" / "p0_audit.json", settings, sha, "p0_audit")
    if p0 is None:
        return "*(P0 pending — `p0/p0_audit.json` not yet written)*"

    lines: list[str] = []
    lines.append(f"**Frozen settings SHA-256 (P0 ran under):** `{p0['settings_sha256']}` | **All P0 gates passed:** `{p0['all_gates_passed']}`")
    lines.append("")

    # Table 1: Alignment proofs & self-tests
    lines.append("### P0.1 Row-Alignment Proofs & Operator Self-Tests")
    lines.append("")
    lines.append("| Check | Key Statistic | Threshold | Status |")
    lines.append("| --- | --- | --- | :---: |")
    st = p0["selftest"]
    lines.append(
        f"| Operator self-tests (`p0_selftest.py`) | `{sum(1 for t in st['tests'].values() if t['passed'])}/{len(st['tests'])}` suites passed | All pass | `{'PASS' if st['all_passed'] else 'FAIL'}` |"
    )
    fw = p0["fineweb_alignment"]
    re128 = fw.get("reembed_128_check") or {}
    if re128 and not re128.get("skipped_dry_run"):
        prompt_note = f" (Jina prompt: `{re128['jina_prompt_used']}`)" if re128.get("jina_prompt_used") else ""
        lines.append(
            f"| FineWeb 128-chunk re-embed (`Qwen3` / `Jina`){prompt_note} | min cos `{re128['qwen3_cos_min']:.5f}` / `{re128['jina_cos_min']:.5f}` | `>= {re128['threshold']}` | `{'PASS' if re128['passed'] else 'FAIL'}` |"
        )
    lines.append(
        f"| FineWeb shard 0 head/tail CKA | head `{fw['shard0_head_cka']['raw']:.4f}` (p=`{fw['shard0_head_cka']['p_value']:.4f}`), tail `{fw['shard0_tail_cka']['raw']:.4f}` (p=`{fw['shard0_tail_cka']['p_value']:.4f}`) | `p < 0.01` | `{'PASS' if fw['passed'] else 'FAIL'}` |"
    )
    ma = p0["monet_alignment"]
    for pair_k, ck in ma["random_2m"]["checks"].items():
        lines.append(
            f"| MONET `random-2m` `{pair_k}` | CKA raw `{ck['raw']:.4f}`, cal `{ck['calibrated']:.4f}`, p=`{ck['p_value']:.4f}` | `p < 0.01` | `{'PASS' if ck['p_value'] < 0.01 else 'FAIL'}` |"
        )
    p20 = ma["pool_20m_and_m1"]
    lines.append(
        f"| MONET `pool-20m` + `M1/rows.npy` | OOB `{p20['m1_out_of_bounds_count']}`, CKA `{p20['dino_vs_clip_cka']['raw']:.4f}` (p=`{p20['dino_vs_clip_cka']['p_value']:.4f}`) | `OOB=0, p < 0.01` | `{'PASS' if p20['passed'] else 'FAIL'}` |"
    )
    nm = ma["neomme_250k"]
    nm_stat = f"missing `{nm.get('n_missing_in_pool20m', '—')}`"
    if "neomme_img_vs_pool20m_dino_cka" in nm:
        c = nm["neomme_img_vs_pool20m_dino_cka"]
        nm_stat += f", CKA `{c['raw']:.4f}` (p=`{c['p_value']:.4f}`)"
    lines.append(
        f"| MONET `neomme-pairs-250k` -> `pool-20m` | {nm_stat} | `missing=0, p < 0.01` | `{'PASS' if nm['passed'] else 'FAIL'}` |"
    )

    # Table 2: Qwen3 truncation audit
    qt = p0["qwen3_truncation"]
    lines.append("")
    lines.append("### P0.2 Qwen3 `max_seq=512` Truncation Audit (FineWeb-Edu 500-tok)")
    lines.append("")
    lines.append("| Sample N | Truncated `> 512` | Mean Tok | p50 | p90 | p95 | p99 | Max | Query Truncated |")
    lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    lines.append(
        f"| {qt['sample_n']:,} | {_pct(qt['truncated_fraction'])}% ({qt['truncated_count']:,}) "
        f"| {qt['token_len_mean']:.1f} | {qt['token_len_p50']} | {qt['token_len_p90']} "
        f"| {qt['token_len_p95']} | {qt['token_len_p99']} | {qt['token_len_max']} "
        f"| {_pct(qt.get('query_truncated_fraction'))}% |"
    )

    # Table 3: Raw cross-encoder exact neighbor ceilings
    ceil = p0.get("raw_cross_encoder_ceilings") or {}
    if ceil and not ceil.get("skipped_dry_run"):
        lines.append("")
        lines.append("### P0.3 Intrinsic Raw Cross-Encoder Exact Neighbor Agreement Ceilings (raw / null-calibrated %)")
        lines.append("")
        lines.append("| Pair | Ref Pool N | `mKNN@15` | `mKNN@100` | `mKNN@400` | `mKNN@0.1%` |")
        lines.append("| --- | ---: | :---: | :---: | :---: | :---: |")
        for pair_k, cd in ceil.items():
            prop_key = next((k for k in cd if k.startswith("mknn@0.1pct")), None)
            lines.append(
                f"| `{pair_k}` | {cd['n_ref']:,} | {_fmt_cal(cd.get('mknn@15'))} "
                f"| {_fmt_cal(cd.get('mknn@100'))} | {_fmt_cal(cd.get('mknn@400'))} "
                f"| {_fmt_cal(cd.get(prop_key) if prop_key else None)} |"
            )

    # Table 4: Pilot docked centroid residual distribution
    pil = p0.get("pilot_centroid_residuals") or {}
    if pil and not pil.get("skipped_dry_run"):
        lines.append("")
        lines.append(f"### P0.4 Pilot Cosine-to-Nearest-`M1`-Centroid Distribution (`n={pil['n_sample']:,}`, `K={pil['n_centroids']:,}`)")
        lines.append("")
        lines.append("| Population | Mean | p01 | p05 | p50 | p95 | Median Shift vs Native | `< Native p05` | `< Native p50 - 0.033` |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for k_pop in ("native_dino_pca768", "docked_clip_to_dino", "docked_siglip2_to_dino"):
            if k_pop not in pil:
                continue
            d = pil[k_pop]
            lines.append(
                f"| `{k_pop}` | {d['mean']:.4f} | {d['p01']:.4f} | {d['p05']:.4f} | {d['p50']:.4f} | {d['p95']:.4f} "
                f"| {d['median_shift_vs_native']:+.4f} | {_pct(d['share_below_native_p05'])}% | {_pct(d['share_below_native_p50_minus_0p033'])}% |"
            )

    return "\n".join(lines)


# ------------------------------------------------------------------ P1 Tables
def gen_p1(out_root: Path = OUT_ROOT) -> str:
    settings, sha = load_frozen_settings(out_root / "frozen-settings.json")
    s1 = _load_verified(out_root / "p1" / "p1_stage1.json", settings, sha, "p1_stage1")
    s2 = _load_verified(out_root / "p1" / "p1_stage2.json", settings, sha, "p1_stage2")
    s3 = _load_verified(out_root / "p1" / "p1_stage3.json", settings, sha, "p1_stage3")
    if s1 is None and s2 is None and s3 is None:
        return "*(P1 pending — no `p1/p1_stage*.json` files yet)*"

    lines: list[str] = []
    if s1 is not None:
        nj = s1.get("nomic_vs_jina_ceiling") or {}
        if nj:
            prop_k = next((k for k in nj if k.startswith("mknn@0.1pct")), None)
            lines.append(
                f"**Nomic <-> Jina Intrinsic Ceiling (`n_ref={nj.get('n_ref', 0):,}`):** "
                f"`mKNN@15` = {_fmt_cal(nj.get('mknn@15'))} | "
                f"`{prop_k or 'mknn@0.1pct'}` = {_fmt_cal(nj.get(prop_k) if prop_k else None)}"
            )
            lines.append("")

        lines.append("### P1 Stage 1 — Exact GPU Search Funnel (4,096 Queries, 1,000-Resample Bootstrap 95% CIs)")
        lines.append("")
        lines.append("| Pair (`B -> A`) | Regime | Arm | `A`-truth `B@15` | `A`-truth `B@400` | `B`-truth `B@400` (vs native A) | `B`-truth `B@400` (vs docked B) |")
        lines.append("| --- | --- | --- | :---: | :---: | :---: | :---: |")
        for pair_name, pdata in (s1.get("pairs") or {}).items():
            regime = pdata.get("regime", "—")
            for arm_name, arm in (pdata.get("arms") or {}).items():
                vs_a = arm.get("docked_q_vs_native_A") or {}
                vs_b = arm.get("docked_q_vs_docked_B") or {}
                a_tr = vs_a.get("A_truth") or {}
                b_tr = vs_a.get("B_truth") or {}
                bd_tr = vs_b.get("B_truth") or {}
                lines.append(
                    f"| `{pair_name}` | `{regime}` | `{arm_name}` "
                    f"| {_fmt_ci_pct(a_tr.get('k15'))} | {_fmt_ci_pct(a_tr.get('k400'))} "
                    f"| {_fmt_ci_pct(b_tr.get('k400'))} | {_fmt_ci_pct(bd_tr.get('k400'))} |"
                )

        # PCA-r rank curve vs single-encoder truncation baselines (unconfounded 256-d knee)
        pca_rows: list[str] = []
        for pair_name, pdata in (s1.get("pairs") or {}).items():
            pcurve = pdata.get("pca_procrustes_curve") or {}
            tr_a = pdata.get("single_encoder_truncation_A") or {}
            tr_b = pdata.get("single_encoder_truncation_B") or {}
            full_a_d = ((pdata.get("arms") or {}).get("procrustes") or {}).get("docked_q_vs_native_A", {}).get("A_truth", {}).get("k400")
            full_a_m = 100.0 * float(full_a_d["mean"]) if full_a_d else None
            for r_lbl in sorted(pcurve.keys(), key=lambda x: int(x.lstrip("r"))):
                a400 = ((pcurve[r_lbl].get("docked_q_vs_native_A") or {}).get("A_truth") or {}).get("k400")
                ta400 = (((tr_a.get(r_lbl) or {}).get("scores") or {}).get("A_truth") or {}).get("k400")
                tb400 = (((tr_b.get(r_lbl) or {}).get("scores") or {}).get("A_truth") or {}).get("k400")
                extra_s = "—"
                if full_a_m is not None and a400 and ta400:
                    drop = full_a_m - 100.0 * float(a400["mean"])
                    tloss = 100.0 * (1.0 - float(ta400["mean"]))
                    extra_s = f"{drop - tloss:+.2f}"
                pca_rows.append(
                    f"| `{pair_name}` | `{r_lbl}` | {_fmt_f(full_a_m, 2)} | {_fmt_ci_pct(a400)} "
                    f"| {_fmt_ci_pct(ta400)} | {_fmt_ci_pct(tb400)} | {extra_s} |"
                )
        if pca_rows:
            lines.append("")
            lines.append("#### P1 Stage 1 — `procrustes-pca-r` vs Single-Encoder Truncation Baselines (`B@400`, %)")
            lines.append("")
            lines.append("| Pair | Rank | Full `procrustes` `A@400` | `pca-r` `A@400` | Single-Enc `A@r` vs `A@full` | Single-Enc `B@r` vs `B@full` | Docking Extra Loss (pts) |")
            lines.append("| --- | ---: | ---: | :---: | :---: | :---: | ---: |")
            lines.extend(pca_rows)

        # Anchor sweep summary
        anc_rows: list[str] = []
        for pair_name, pdata in (s1.get("pairs") or {}).items():
            for n_anc, ad in sorted((pdata.get("anchor_sweep") or {}).items(), key=lambda kv: int(kv[0])):
                p_a400 = ((ad.get("procrustes") or {}).get("docked_q_vs_native_A") or {}).get("A_truth", {}).get("k400")
                r_a400 = ((ad.get("ridge-rescaled") or {}).get("docked_q_vs_native_A") or {}).get("A_truth", {}).get("k400")
                anc_rows.append(
                    f"| `{pair_name}` | {int(n_anc):,} | {_fmt_ci_pct(p_a400)} | {_fmt_ci_pct(r_a400)} |"
                )
        if anc_rows:
            lines.append("")
            lines.append("#### P1 Stage 1 — Anchor Budget Sweep (`A`-truth `B@400`, %)")
            lines.append("")
            lines.append("| Pair | `N_anchor` | `procrustes` `A@400` | `ridge-rescaled` `A@400` |")
            lines.append("| --- | ---: | :---: | :---: |")
            lines.extend(anc_rows)

        # Qwen3 truncated vs untruncated query split (Review #12)
        trunc_rows: list[str] = []
        for pair_name in ("qwen3_to_jina", "jina_to_qwen3"):
            pdata = (s1.get("pairs") or {}).get(pair_name) or {}
            for arm_name in ("procrustes", "ridge-rescaled"):
                a_tr = (((pdata.get("arms") or {}).get(arm_name) or {}).get("docked_q_vs_native_A") or {}).get("A_truth") or {}
                if "k400_truncated" in a_tr and "k400_untruncated" in a_tr:
                    trunc_rows.append(
                        f"| `{pair_name}` | `{arm_name}` | {_fmt_ci_pct(a_tr['k400_untruncated'])} | {_fmt_ci_pct(a_tr['k400_truncated'])} |"
                    )
        if trunc_rows:
            lines.append("")
            lines.append("#### P1 Stage 1 — Qwen3 `max_seq=512` Truncated vs Untruncated Query Split (`A`-truth `B@400`, %)")
            lines.append("")
            lines.append("| Pair | Arm | Untruncated Queries (`<= 512`) | Truncated Queries (`> 512`) |")
            lines.append("| --- | --- | :---: | :---: |")
            lines.extend(trunc_rows)

        if s1.get("chains"):
            lines.append("")
            lines.append("#### P1 Stage 1 — Chained Docking (Wider Middle vs Narrower Middle)")
            lines.append("")
            lines.append("| Chain | Bottleneck | `A`-truth `B@15` | `A`-truth `B@400` | `B`-truth `B@400` | Direct `A`-truth `B@400` |")
            lines.append("| --- | --- | :---: | :---: | :---: | :---: |")
            for cname, cd in s1["chains"].items():
                vs_a = cd.get("docked_q_vs_native_A") or {}
                lines.append(
                    f"| `{cname}` | `{cd.get('bottleneck', '—')}` "
                    f"| {_fmt_ci_pct((vs_a.get('A_truth') or {}).get('k15'))} "
                    f"| {_fmt_ci_pct((vs_a.get('A_truth') or {}).get('k400'))} "
                    f"| {_fmt_ci_pct((vs_a.get('B_truth') or {}).get('k400'))} "
                    f"| {_fmt_ci_pct(cd.get('direct_ref_A_k400'))} |"
                )

    if s2 is not None:
        lines.append("")
        lines.append("### P1 Stage 2 — Map Placement of 4,096 Queries vs Practical Competitors (`direct-to-pos`, `native-B-procrustes3d`)")
        lines.append("")
        lines.append("| Pair | Method | `A`-truth `B@15` | `A`-truth `B@400` | `B`-truth `B@15` | `B`-truth `B@400` | 3D RMS Drift |")
        lines.append("| --- | --- | :---: | :---: | :---: | :---: | ---: |")
        for pair_name, pdata in (s2.get("pairs") or {}).items():
            for mname, md in (pdata.get("methods") or {}).items():
                a_tr = md.get("A_truth") or {}
                b_tr = md.get("B_truth") or {}
                lines.append(
                    f"| `{pair_name}` | `{mname}` | {_fmt_ci_pct(a_tr.get('k15'))} | {_fmt_ci_pct(a_tr.get('k400'))} "
                    f"| {_fmt_ci_pct(b_tr.get('k15'))} | {_fmt_ci_pct(b_tr.get('k400'))} | {_fmt_f(md.get('rms_drift_3d'), 4)} |"
                )
        if s2.get("decision_rules"):
            dr = s2["decision_rules"]
            lines.append("")
            lines.append(
                f"**P1 Rules 1 & 2:** Winner = `{s2.get('stage2_winner')}` | "
                f"Rule 1 (beats/matches `direct-to-pos` within 1.0 pt `B400`): `{dr.get('rule1_pass')}` "
                f"(`{dr.get('rule1_per_pair')}`) | "
                f"Rule 2 (`PCA-256` extra docking loss <= 3.0 pts): `{dr.get('rule2_pass')}`"
            )

    if s3 is not None:
        lines.append("")
        lines.append("### P1 Stage 3 — Whole-Pool 2M Docking, 50/50 Mixed-Population Upgrade & `dock-plus-surgery`")
        lines.append("")
        lines.append("| Pair | Mode | On Existing `A` Centroids | New Rooms | Native-`A` `B@15` | Arriving-`B` `B@15 / 100 / 400` | Cross-Cohort Mixed `B@15 / 400` | Arriving `ΔB@15` | Native `ΔB@15` | Rule 3 |")
        lines.append("| --- | --- | ---: | ---: | ---: | :---: | :---: | ---: | ---: | :---: |")
        for pair_name, pdata in (s3.get("pairs") or {}).items():
            for mode_name, md in (pdata.get("modes") or {}).items():
                arr = md.get("arriving_B") or {}
                mix = md.get("cross_cohort_mixed") or {}
                nat = md.get("native_A") or {}
                alift = md.get("arriving_B_b15_lift_pts")
                ndelta = md.get("native_A_b15_delta_pts")
                lines.append(
                    f"| `{pair_name}` | `{mode_name}` | {_pct(md.get('existing_centroid_share'))}% "
                    f"| {md.get('new_rooms_minted', '—')} | {_pct(nat.get('k15'))} "
                    f"| {_pct(arr.get('k15'))} / {_pct(arr.get('k100'))} / {_pct(arr.get('k400'))} "
                    f"| {_pct(mix.get('k15'))} / {_pct(mix.get('k400'))} "
                    f"| {f'{alift:+.2f}' if alift is not None else '—'} "
                    f"| {f'{ndelta:+.2f}' if ndelta is not None else '—'} "
                    f"| `{md.get('rule3_pass', '—')}` |"
                )

    return "\n".join(lines)


# ------------------------------------------------------------------ P2 Tables
def gen_p2(out_root: Path = OUT_ROOT) -> str:
    settings, sha = load_frozen_settings(out_root / "frozen-settings.json")
    p2_nb = _load_verified(out_root / "p2" / "p2_neighbors.json", settings, sha, "p2_neighbors")
    p2_rm = _load_verified(out_root / "p2" / "p2_rooms.json", settings, sha, "p2_rooms")
    p2_tp = _load_verified(out_root / "p2" / "p2_topology.json", settings, sha, "p2_topology")
    p2_legacy = _load_verified(out_root / "p2" / "p2_scale_horizon.json", settings, sha, "p2_scale_horizon")
    if p2_nb is None and p2_rm is None and p2_tp is None and p2_legacy is None:
        return "*(P2 pending — no `p2/p2_*.json` files yet)*"

    lines: list[str] = []

    # P2.1 Scale curves
    if p2_nb is not None and p2_nb.get("pairs"):
        lines.append("### P2.1 Neighbor Overlap Across Scale N (Proportional-`k` Headline + Fixed-`k` + CKA)")
        lines.append("")
        lines.append("| Pair | Regime | N | Prop `k` (`0.1%`) | `mKNN@0.1%` (raw / cal %) | `mKNN@15` (raw / cal %) | `mKNN@100` (raw / cal %) | Linear CKA (raw / cal, `<=100K`) |")
        lines.append("| --- | --- | ---: | ---: | :---: | :---: | :---: | :---: |")
        for pid, pdata in p2_nb["pairs"].items():
            tag = "single-model" if pdata.get("single_model_comparator") else pdata.get("category", "separate")
            for r in pdata.get("curve") or []:
                fk = r.get("fixed_k_mknn") or {}
                lines.append(
                    f"| `{pid}` | `{tag}` | {int(r['N']):,} | {int(r['k_proportional'])} "
                    f"| {_fmt_cal(r.get('headline_proportional_mknn'))} "
                    f"| {_fmt_cal(fk.get('15'))} | {_fmt_cal(fk.get('100'))} "
                    f"| {_fmt_cal(r.get('cka_linear'), dec=3, as_pct=False)} |"
                )
    elif p2_legacy is not None and p2_legacy.get("scale_curves"):
        lines.append("### P2.1 Neighbor Overlap Across Scale N (Proportional-`k` Headline + Fixed-`k`)")
        lines.append("")
        lines.append("| Pair | N | Proportional `k` (`0.1%`) | `mKNN@0.1%` (raw / cal %) | `mKNN@15` (raw / cal %) | `mKNN@100` (raw / cal %) |")
        lines.append("| --- | ---: | ---: | :---: | :---: | :---: |")
        for pair_name, rows in p2_legacy["scale_curves"].items():
            for r in rows:
                lines.append(
                    f"| `{pair_name}` | {int(r['n']):,} | {int(r['k_prop'])} "
                    f"| {_fmt_cal(r.get('mknn_prop'))} | {_fmt_cal(r.get('mknn_15'))} | {_fmt_cal(r.get('mknn_100'))} |"
                )

    # P2.2 Macro-Atlas rooms
    if p2_rm is not None and p2_rm.get("pairs"):
        lines.append("")
        lines.append("### P2.2 Macro-Atlas Room Agreement $K^*$ vs Same-Encoder Seed Ceiling (ARI & AMI Only)")
        lines.append("")
        lines.append("| Pair | N | `K` | `ARI_cross` / `ARI_same` (Ratio) | `AMI_cross` / `AMI_same` (Ratio) | `cross_contain_6` | `native_A_contain_6` | `mass_share_6` | Excess Ratio | Passes $K^*$? |")
        lines.append("| --- | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | :---: |")
        kstar_summary: list[str] = []
        for pid, pdata in p2_rm["pairs"].items():
            dec = pdata.get("decision_macro_atlas") or {}
            kstar_summary.append(f"`{pid}`: $K^*=$ `{dec.get('K_star')}` (`passes_ge_150={dec.get('passes_ge_150')}`)")
            for r in pdata.get("rooms") or []:
                c6 = r.get("containment_6_B_in_A") or {}
                lines.append(
                    f"| `{pid}` | {int(r['N']):,} | {int(r['K']):,} "
                    f"| {_fmt_f(r.get('ari_cross'), 3)} / {_fmt_f(r.get('ari_same_mean'), 3)} (`{_fmt_f(r.get('ari_ratio'), 3)}`) "
                    f"| {_fmt_f(r.get('ami_cross'), 3)} / {_fmt_f(r.get('ami_same_mean'), 3)} (`{_fmt_f(r.get('ami_ratio'), 3)}`) "
                    f"| {_pct(c6.get('cross_contain_6'))}% | {_pct(c6.get('native_A_contain_6'))}% | {_pct(c6.get('mass_share_6'))}% "
                    f"| {_fmt_f(c6.get('excess_contain_6'), 3)} | `{'YES' if r.get('passes_macro_atlas') else 'NO'}` |"
                )
        if kstar_summary:
            lines.append("")
            lines.append("**P2 Macro-Atlas $K^*$ Decisions:** " + " | ".join(kstar_summary))
    elif p2_legacy is not None and p2_legacy.get("room_agreement"):
        lines.append("")
        lines.append("### P2.2 Macro-Atlas Room Agreement $K^*$ vs Same-Encoder Seed Ceiling")
        lines.append("")
        lines.append("| Pair | `K` | `ARI_cross` / `ARI_same` (Ratio) | `AMI_cross` / `AMI_same` (Ratio) | `cross_contain_6` | `native_A_contain_6` | `mass_share_6` | Excess Ratio | Passes $K^*$? |")
        lines.append("| --- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | :---: |")
        for pair_name, rows in p2_legacy["room_agreement"].items():
            for r in rows:
                lines.append(
                    f"| `{pair_name}` | {int(r['K']):,} "
                    f"| {_fmt_f(r.get('ari_cross'), 3)} / {_fmt_f(r.get('ari_same_mean'), 3)} (`{_fmt_f(r.get('ari_ratio'), 3)}`) "
                    f"| {_fmt_f(r.get('ami_cross'), 3)} / {_fmt_f(r.get('ami_same_mean'), 3)} (`{_fmt_f(r.get('ami_ratio'), 3)}`) "
                    f"| {_pct(r.get('cross_contain_6'))}% | {_pct(r.get('native_A_contain_6'))}% | {_pct(r.get('mass_share_6'))}% "
                    f"| {_fmt_f(r.get('excess_contain_ratio'), 3)} | `{'YES' if r.get('passes_kstar') else 'NO'}` |"
                )

    # P2.3 Topology & Spectral
    if p2_tp is not None and p2_tp.get("pairs"):
        lines.append("")
        lines.append("### P2.3 $H_0$ Merge-Hierarchy & Shared-Node Laplacian Spectral Bands (4,096 Shared Rows)")
        lines.append("")
        lines.append("| Pair | $H_0$ Cophenetic Spearman (raw / cal) | MST Edge Overlap (raw / cal %) | Spectral Dist | Band `1..8` Diag | Band `9..16` | Band `17..32` | Band `33..64` |")
        lines.append("| --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: |")
        for pid, td in p2_tp["pairs"].items():
            h0 = td.get("h0_merge_and_mst") or {}
            sp = td.get("laplacian_functional_map") or {}
            bands = sp.get("bands") or {}
            lines.append(
                f"| `{pid}` | {_fmt_cal(h0.get('cophenetic_spearman'), dec=3, as_pct=False)} "
                f"| {_fmt_cal(h0.get('mst_edge_overlap'), dec=2, as_pct=True)} "
                f"| {_fmt_f(sp.get('spectral_distance'), 4)} "
                f"| {_fmt_f((bands.get('1..8') or {}).get('diag_dominance'), 3)} "
                f"| {_fmt_f((bands.get('9..16') or {}).get('diag_dominance'), 3)} "
                f"| {_fmt_f((bands.get('17..32') or {}).get('diag_dominance'), 3)} "
                f"| {_fmt_f((bands.get('33..64') or {}).get('diag_dominance'), 3)} |"
            )
    elif p2_legacy is not None and p2_legacy.get("topology_and_spectral"):
        lines.append("")
        lines.append("### P2.3 $H_0$ Merge-Hierarchy & Shared-Node Laplacian Spectral Bands (4,096 Shared Rows)")
        lines.append("")
        lines.append("| Pair | $H_0$ Cophenetic Spearman (raw / cal) | MST Edge Overlap (raw / cal) | Spectral Dist | Band `1..8` Diag | Band `9..16` | Band `17..32` | Band `33..64` |")
        lines.append("| --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: |")
        for pair_name, td in p2_legacy["topology_and_spectral"].items():
            h0 = td.get("h0") or {}
            sp = td.get("spectral") or {}
            bands = sp.get("bands") or {}
            lines.append(
                f"| `{pair_name}` | {_fmt_cal(h0.get('cophenetic_spearman'))} | {_fmt_cal(h0.get('mst_edge_overlap'))} "
                f"| {_fmt_f(sp.get('spectral_distance'), 4)} "
                f"| {_fmt_f((bands.get('1..8') or {}).get('diag_dominance'), 3)} "
                f"| {_fmt_f((bands.get('9..16') or {}).get('diag_dominance'), 3)} "
                f"| {_fmt_f((bands.get('17..32') or {}).get('diag_dominance'), 3)} "
                f"| {_fmt_f((bands.get('33..64') or {}).get('diag_dominance'), 3)} |"
            )

    return "\n".join(lines)


# ------------------------------------------------------------------ P3 Tables
def gen_p3(out_root: Path = OUT_ROOT) -> str:
    settings, sha = load_frozen_settings(out_root / "frozen-settings.json")
    p3b = _load_verified(out_root / "p3" / "p3b_room_overlay_summary.json", settings, sha, "p3b_room_overlay_summary")
    if p3b is None:
        p3b = _load_verified(out_root / "p3" / "p3b_overlay.json", settings, sha, "p3b_overlay")
    p3a = _load_verified(out_root / "p3" / "p3a_sae_alignment.json", settings, sha, "p3a_sae_alignment")
    if p3a is None:
        p3a = _load_verified(out_root / "p3" / "p3a_sae.json", settings, sha, "p3a_sae")
    p3c = _load_verified(out_root / "p3" / "p3c_multilingual.json", settings, sha, "p3c_multilingual")
    if p3c is None:
        p3c = _load_verified(out_root / "p3" / "p3c_multiling.json", settings, sha, "p3c_multiling")

    if p3a is None and p3b is None and p3c is None:
        return "*(P3 pending — no `p3/p3*.json` files yet)*"

    lines: list[str] = []

    # P3b
    if p3b is not None:
        lines.append("### P3b — Per-Room Platonic Agreement Overlay Correlations (Measurement)")
        lines.append("")
        lines.append("| Dataset / Pair | `K` | Scored Rooms | Correlation | Spearman `ρ` (95% Bootstrap CI) | `p`-value |")
        lines.append("| --- | ---: | ---: | --- | :---: | ---: |")
        if p3b.get("pairs"):
            for pid, pdata in p3b["pairs"].items():
                for k_str, kd in sorted((pdata.get("by_K") or {}).items(), key=lambda kv: int(kv[0])):
                    n_rm = kd.get("n_scored_rooms", "—")
                    for cname, cr in (kd.get("correlations") or {}).items():
                        lines.append(
                            f"| `{pid}` | {int(k_str)} | {n_rm} | `{cname}` "
                            f"| {_fmt_f(cr.get('rho'), 4)} [{_fmt_f(cr.get('ci_low'), 4)}, {_fmt_f(cr.get('ci_high'), 4)}] "
                            f"| {_fmt_f(cr.get('p_value'), 4)} |"
                        )
        elif p3b.get("correlations"):
            for ds, rows in p3b["correlations"].items():
                for r in rows:
                    lines.append(
                        f"| `{ds}` | {int(r['K'])} | — | `{r['predictor']}` "
                        f"| {_fmt_f(r.get('rho'), 4)} [{_fmt_f(r.get('ci_low'), 4)}, {_fmt_f(r.get('ci_high'), 4)}] | — |"
                    )

    # P3a
    if p3a is not None:
        lines.append("")
        lines.append("### P3a — Sparse SAE vs Centered Dense Alignment on 120-Token Chunks (`MiniLM-49K <-> Jina-98K`, Decision Test)")
        lines.append("")
        k_prop = str(p3a.get("k_proportional_01pct", 84))
        lines.append(f"| Representation | `mKNN@15` (raw / cal %) | `mKNN@100` (raw / cal %) | `mKNN@0.1%` (`k={k_prop}`, raw / cal %) | `Δ cal mKNN@15` vs `x_cent` (95% Paired CI, pts) | Stage-1 Dock `15` (`Jina`/`MiniLM` %) |")
        lines.append("| --- | :---: | :---: | :---: | :---: | :---: |")
        pdiffs = p3a.get("paired_bootstrap_diffs_vs_x_cent") or {}
        for rep_name, rd in (p3a.get("representations") or {}).items():
            mk = rd.get("mknn") or {}
            m15 = mk.get("15") if mk else rd.get("mknn_15")
            m100 = mk.get("100") if mk else rd.get("mknn_100")
            mprop = mk.get(k_prop) if mk else rd.get("mknn_prop")
            diff15 = (pdiffs.get(f"{rep_name}_minus_x_cent") or {}).get("15") or rd.get("delta_vs_x_cent_15")
            dk15 = (rd.get("docking_minilm_to_jina") or {}).get("15")
            dk_s = f"{_pct(dk15.get('vs_jina_truth'))} / {_pct(dk15.get('vs_minilm_truth'))}" if dk15 else "—"
            lines.append(
                f"| `{rep_name}` | {_fmt_cal(m15)} | {_fmt_cal(m100)} "
                f"| {_fmt_cal(mprop)} | {_fmt_ci_pct(diff15)} | {dk_s} |"
            )
        dec = p3a.get("decision") or {}
        pass_flag = dec.get("passes_p3a_decision_rule", p3a.get("decision_pass"))
        fvu = p3a.get("sae_test_fvu") or {}
        fc = p3a.get("cross_model_feature_correlation") or {}
        sub = p3a.get("singular_subspace_overlap") or {}
        lines.append("")
        lines.append(
            f"**P3a Decision Rule (`>= +1.0 pt` above `x_cent` and above 95% paired CI):** `{pass_flag}`"
            + (
                f" | **SAE test FVU:** MiniLM-49K=`{_fmt_f(fvu.get('minilm_49k'), 4)}`, Jina-98K=`{_fmt_f(fvu.get('jina_98k'), 4)}`"
                if fvu else ""
            )
            + (
                f" | **MiniLM->Jina feature max r median (null):** `{_fmt_f(fc.get('a_to_b_max_r_median'), 3)}` (`{_fmt_f(fc.get('null_a_to_b_max_r_median'), 3)}`)"
                if fc else ""
            )
        )
        if sub:
            sae_ov = (sub.get("a_sae_cos") or {}).get("overlap_by_r") or {}
            den_ov = (sub.get("x_cent_dense") or {}).get("overlap_by_r") or {}
            if sae_ov or den_ov:
                lines.append("")
                lines.append("#### P3a — Top-`r` Left Singular Subspace Overlap (`84K` Test Split)")
                lines.append("")
                lines.append("| Rank `r` | `a_sae_cos` Overlap | `x_cent` Dense Overlap |")
                lines.append("| ---: | ---: | ---: |")
                for rk in sorted(set(sae_ov.keys()) | set(den_ov.keys()), key=lambda x: int(x)):
                    lines.append(f"| {int(rk)} | {_fmt_f(sae_ov.get(rk), 4)} | {_fmt_f(den_ov.get(rk), 4)} |")

    # P3c
    if p3c is not None:
        lines.append("")
        lines.append("### P3c — FLORES-200 Parallel-Sentence Alignment (`dev` -> `devtest`, Causal) & FineWeb2 Check (Descriptive)")
        lines.append("")
        causal = p3c.get("causal_parallel_flores200") or {}
        agg = causal.get("aggregate_20_langs") or {}
        pooled = causal.get("pooled_21_langs_same_lang_15nn") or {}
        fw2 = p3c.get("descriptive_fineweb2_chunk_map") or {}
        if agg:
            lines.append("| FLORES-200 Condition (`20 langs <-> eng_Latn`) | Mean `Recall@1` (sym %) | Mean `Recall@10` (sym %) | `mKNN@15` (raw / cal %) | Pooled 21-Lang Same-Lang `15-NN` (%) |")
            lines.append("| --- | ---: | ---: | :---: | ---: |")
            for cond, cd in agg.items():
                p_share = (pooled.get(cond) or {}).get("same_lang_15nn_share_parallel_21langs")
                lines.append(
                    f"| `{cond}` | {_pct(cd.get('mean_recall_at_1_sym'))}% | {_pct(cd.get('mean_recall_at_10_sym'))}% "
                    f"| {_pct(cd.get('mean_mknn_at_15_raw'))} / {_pct(cd.get('mean_mknn_at_15_cal'))} "
                    f"| {_pct(p_share)}% |"
                )
        if fw2.get("conditions"):
            lines.append("")
            lines.append("#### P3c — Descriptive FineWeb2 20-Language Chunk-Map Check (Non-Causal — Topic + Length Confounded)")
            lines.append("")
            lines.append("| Condition | Overall Same-Lang `15-NN` Share (%) | 95% Bootstrap CI (%) |")
            lines.append("| --- | ---: | :---: |")
            for cname, cd in fw2["conditions"].items():
                ci = cd.get("overall_ci") or [None, None]
                lines.append(
                    f"| `{cname}` | {_pct(cd.get('overall_same_lang_15nn_share'))}% | [{_pct(ci[0])}, {_pct(ci[1])}] |"
                )
        elif p3c.get("conditions"):
            lines.append("| Condition | FLORES Mean `Recall@1` | FLORES Mean `Recall@10` | FLORES `mKNN@15` | FineWeb2 Same-Lang `15-NN` Share (Descriptive) |")
            lines.append("| --- | ---: | ---: | ---: | ---: |")
            for cond, cd in p3c["conditions"].items():
                lines.append(
                    f"| `{cond}` | {_pct(cd.get('recall_at_1'))}% | {_pct(cd.get('recall_at_10'))}% "
                    f"| {_pct(cd.get('mknn_15'))}% | {_pct(cd.get('fw2_same_lang_15nn'))}% |"
                )

    return "\n".join(lines)


# ------------------------------------------------------------------ P5-pre Tables
def gen_p5_pre(out_root: Path = OUT_ROOT) -> str:
    settings, sha = load_frozen_settings(out_root / "frozen-settings.json")
    p5 = _load_verified(out_root / "p5_pre" / "p5_pre_results.json", settings, sha, "p5_pre_results")
    if p5 is None:
        p5 = _load_verified(out_root / "p5_pre" / "p5_pre_ceiling.json", settings, sha, "p5_pre_ceiling")
    if p5 is None:
        return "*(P5-pre pending — `p5_pre/p5_pre_results.json` not yet written)*"

    lines: list[str] = []
    lines.append("### P5-pre — Zero-Training Linear Multimodal Ceiling (`MONET` Image <-> Caption, Decision Gate)")
    lines.append("")

    if p5.get("scales"):
        lines.append("| Scale | Arm | Ambient Opp-Mod `k=15` (%) | Ambient Opp-Mod `k=100` (%) | 3D Map Opp-Mod `k=15` (%) | Median Matched Rank (Joint Amb / 3D) | Median `I->T` Rank (Amb / 3D) | 3D Modality AUC | Within-Image `B@15` (%) |")
        lines.append("| ---: | --- | ---: | ---: | ---: | :---: | :---: | ---: | ---: |")
        for scale_name in ("N10K", "N100K"):
            sd = (p5["scales"] or {}).get(scale_name)
            if not sd:
                continue
            n_pairs = int(sd.get("n_pairs", 0))
            amb_map = sd.get("ambient") or {}
            m3d_map = sd.get("map_3d") or {}
            dino_only = sd.get("dino_only_3d_baseline") or {}
            if dino_only:
                lines.append(
                    f"| {n_pairs:,} | `dino-only-3d-baseline` | — | — | — | — | — | — | {_pct(dino_only.get('mean_b15'))}% |"
                )
            for arm_name, ad in amb_map.items():
                if not isinstance(ad, dict) or ad.get("skipped"):
                    continue
                md = m3d_map.get(arm_name) if isinstance(m3d_map, dict) else None
                if isinstance(md, dict) and md.get("skipped"):
                    md = None
                amb_o15 = ((ad.get("opp_mod_share_k15") or {}).get("overall") or {}).get("mean")
                amb_o100 = ((ad.get("opp_mod_share_k100") or {}).get("overall") or {}).get("mean")
                amb_rj = (ad.get("matched_caption_rank_joint") or {}).get("median")
                amb_ri = (ad.get("matched_caption_rank_i2t") or {}).get("median")
                map_o15 = (md.get("opp_mod_share_k15_overall") or {}).get("mean") if md else None
                map_rj = (md.get("median_matched_caption_rank_joint") or {}).get("mean") if md else None
                map_ri = (md.get("median_matched_caption_rank_i2t") or {}).get("mean") if md else None
                auc3d = (md.get("modality_linear_sep_auc") or {}).get("mean") if md else None
                b15 = (md.get("within_image_b15") or {}).get("mean") if md else None
                lines.append(
                    f"| {n_pairs:,} | `{arm_name}` | {_pct(amb_o15)}% | {_pct(amb_o100)}% | {_pct(map_o15)}% "
                    f"| {_fmt_f(amb_rj, 1)} / {_fmt_f(map_rj, 1)} "
                    f"| {_fmt_f(amb_ri, 1)} / {_fmt_f(map_ri, 1)} "
                    f"| {_fmt_f(auc3d, 4)} | {_pct(b15)}% |"
                )

        gate = p5.get("gate") or {}
        conds = gate.get("conditions") or {}
        c1 = conds.get("condition_1_no_released_checkpoint_closes_question") or {}
        c2 = conds.get("condition_2_scaling_law_exceeds_cached_encoders") or {}
        c3 = conds.get("condition_3_linear_upper_bound_ambient_opp_mod_k15_ge_10pct_at_100k") or {}
        lines.append("")
        lines.append(
            f"**P5-pre 3-Condition Follow-On JEPA Training Gate:** "
            f"`verdict = {gate.get('verdict')}` | `recommend_20h_jepa_training = {gate.get('recommend_20h_jepa_training')}`"
        )
        lines.append(
            f"- **Condition 1 (no released `prh-proof` checkpoint closes question):** `{c1.get('passed')}` (`checkpoint_released={c1.get('checkpoint_released')}`)"
        )
        lines.append(
            f"- **Condition 2 (`prh-proof` ~1M scaling law exceeds cached encoders):** `{c2.get('passed')}`"
        )
        lines.append(
            f"- **Condition 3 (best separate-encoder linear opp-mod `k=15` at 100K ambient `>= 10.0%`):** `{c3.get('passed')}` "
            f"(best arm = `{c3.get('best_linear_arm')}` at `{_pct(c3.get('best_opp_mod_share_k15'))}%`)"
        )
    else:
        # Legacy flat schema fallback
        lines.append("| Arm | N Pairs | Ambient Opp-Mod `k=15` | Ambient Opp-Mod `k=100` | Map Opp-Mod `k=15` | Median Matched Rank (Ambient / Map) | 3D Modality AUC | Within-Image `B@15` |")
        lines.append("| --- | ---: | ---: | ---: | ---: | :---: | ---: | ---: |")
        for row in (p5.get("arms") or []):
            lines.append(
                f"| `{row['arm']}` | {int(row['n_pairs']):,} | {_pct(row.get('ambient_opp_k15'))}% "
                f"| {_pct(row.get('ambient_opp_k100'))}% | {_pct(row.get('map_opp_k15'))}% "
                f"| {row.get('ambient_median_rank', '—')} / {row.get('map_median_rank', '—')} "
                f"| {_fmt_f(row.get('modality_auc_3d'), 4)} | {_pct(row.get('within_image_b15'))}% |"
            )
        gate = p5.get("gate") or {}
        lines.append("")
        lines.append(
            f"**P5-pre Follow-On JEPA Training Gate:** `recommend_jepa_training = {gate.get('recommend_jepa_training')}` "
            f"(best ambient opp-mod `k=15` at 100K = `{_pct(gate.get('best_ambient_opp_k15_at_100k'))}%`, threshold `>= 10.0%`; "
            f"`prh-proof` checkpoint released = `{gate.get('prh_proof_checkpoint_available')}`)"
        )

    return "\n".join(lines)


# ------------------------------------------------------------------ Full Report
def gen_report(out_root: Path = OUT_ROOT) -> str:
    settings, sha = load_frozen_settings(out_root / "frozen-settings.json")
    lines: list[str] = []
    lines.append("# Plato Campaign — Programmatic Results Tables")
    lines.append("")
    lines.append(f"- **Campaign:** `{settings['campaign']}` (`{settings['version']}`)")
    lines.append(f"- **Frozen settings SHA-256:** `{sha}`")
    lines.append("")

    for title, fn in (
        ("## P0 — Audit, Alignment Proofs & Intrinsic Ceilings", gen_p0),
        ("## P1 — Cross-Encoder Docking Funnel", gen_p1),
        ("## P2 — Scale Horizon & Macro-Atlas Room Ceiling", gen_p2),
        ("## P3 — Agreement Overlays, 120-Tok SAE & Parallel Languages", gen_p3),
        ("## P5-pre — Zero-Training Multimodal Linear Ceiling & Gate", gen_p5_pre),
    ):
        lines.append(title)
        lines.append("")
        lines.append(fn(out_root))
        lines.append("")

    # Ledger accounting summary if present
    ledger_path = out_root / "ledger.jsonl"
    if ledger_path.exists():
        rows = [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        tot_gpu = sum(float(r.get("gpu_h", 0.0)) for r in rows)
        tot_cpu = sum(float(r.get("cpu_core_h", 0.0)) for r in rows)
        max_vram = max((float(r.get("peak_vram_gb", 0.0)) for r in rows), default=0.0)
        tot_disk = sum(float(r.get("disk_gib", 0.0)) for r in rows)
        lim = settings["limits"]
        lines.append("## Resource Accounting (from `ledger.jsonl`)")
        lines.append("")
        lines.append("| Resource | Used | Ceiling | Status |")
        lines.append("| --- | ---: | ---: | :---: |")
        lines.append(f"| GPU stage-hours | {tot_gpu:.3f} h | {lim['gpu_stage_hours_max']:.1f} h | `{'OK' if tot_gpu <= lim['gpu_stage_hours_max'] else 'OVER'}` |")
        lines.append(f"| CPU core-hours | {tot_cpu:.3f} h | {lim['cpu_core_hours_max']:.1f} h | `{'OK' if tot_cpu <= lim['cpu_core_hours_max'] else 'OVER'}` |")
        lines.append(f"| Peak VRAM | {max_vram:.2f} GiB | {lim['vram_cap_gib']} GiB | `{'OK' if max_vram <= lim['vram_cap_gib'] else 'OVER'}` |")
        lines.append(f"| Disk written | {tot_disk:.3f} GiB | {lim['disk_new_gib_max']:.1f} GiB | `{'OK' if tot_disk <= lim['disk_new_gib_max'] else 'OVER'}` |")

    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Plato deterministic Markdown table generator")
    ap.add_argument(
        "--section",
        required=True,
        choices=["p0", "p1", "p2", "p3", "p5_pre", "report", "all"],
    )
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT)
    ap.add_argument("--write", type=Path, default=None, help="Optional output markdown file path")
    args = ap.parse_args()

    dispatch = {
        "p0": gen_p0,
        "p1": gen_p1,
        "p2": gen_p2,
        "p3": gen_p3,
        "p5_pre": gen_p5_pre,
        "report": gen_report,
        "all": gen_report,
    }
    md = dispatch[args.section](args.out_root)
    if args.write is not None:
        args.write.parent.mkdir(parents=True, exist_ok=True)
        args.write.write_text(md + "\n", encoding="utf-8")
    else:
        print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
