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


# ------------------------------------------------------------------ P1 decision summary (generated prose)
def gen_p1_summary(out_root: Path = OUT_ROOT) -> str:
    """Bullet summary of the three P1 decision rules, misses first. All numbers come from JSON."""
    settings, sha = load_frozen_settings(out_root / "frozen-settings.json")
    s1 = _load_verified(out_root / "p1" / "p1_stage1.json", settings, sha, "p1_stage1")
    s2 = _load_verified(out_root / "p1" / "p1_stage2.json", settings, sha, "p1_stage2")
    s3 = _load_verified(out_root / "p1" / "p1_stage3.json", settings, sha, "p1_stage3")
    miss: list[str] = []
    met: list[str] = []
    info: list[str] = []
    if s1 is not None:
        info.append(f"Settings hash for P1: `{s1['settings_sha256']}`. Stage-1 top-3 arms: `{s1.get('top3_arms')}`.")
    if s2 is not None:
        dr = s2["decision_rules"]
        det = dr.get("rule1_detail") or {}
        parts = [f"`{p}` A {r[dr['rule1_arm']]['gap_A_pts']:+.2f} / B {r[dr['rule1_arm']]['gap_B_pts']:+.2f}" for p, r in det.items()]
        txt = (f"**Rule 1 (docking within {s2['settings_used']['p1']['rule1_max_b400_gap_pts']:.1f} pt of `direct-to-pos` on map `B@400`, both truths, every pair):** "
               f"{'MET' if dr.get('rule1_pass') else 'MISSED'} for `{dr['rule1_arm']}`; gaps (direct-to-pos minus docking, pts): " + "; ".join(parts)
               + f". Controls fail it: `{dr.get('rule1_controls_fail')}`.")
        (met if dr.get("rule1_pass") else miss).append(txt)
        r2 = dr.get("rule2_per_pair") or {}
        worst = max(((p, t, v[t]["docking_specific_extra_loss_pts"]) for p, v in r2.items() for t in ("A_truth", "B_truth")), key=lambda x: x[2], default=None)
        drops = [v["A_truth"]["total_pca256_drop_pts"] for v in r2.values()]
        txt2 = (f"**Rule 2 (docking-specific extra loss at rank 256 <= {s2['settings_used']['p1']['rule2_max_pca256_extra_loss_pts']:.1f} pts, both truths, every pair), as written:** "
                f"{'MET' if dr.get('rule2_pass') else 'MISSED'}; worst extra loss {worst[2]:+.2f} pts (`{worst[0]}`, {worst[1]}); "
                f"total A-truth drop from full width to PCA-256 ranges {min(drops):.2f} to {max(drops):.2f} pts.") if worst else "Rule 2: no rows."
        (met if dr.get("rule2_pass") else miss).append(txt2)
    if s3 is not None:
        for pname, pd in (s3.get("pairs") or {}).items():
            sm = (pd.get("modes") or {}).get("dock_plus_surgery_m033") or {}
            if "existing_centroid_share" not in sm:
                continue
            txt3 = (f"**Rule 3 `{pname}` (>= 50% docked rows on existing centroids AND arriving `B15` lift >= +5.0 AND native drop <= 0.5):** "
                    f"{'MET' if sm.get('rule3_pass') is True else 'MISSED'}; existing-centroid share {100*float(sm['existing_centroid_share']):.2f}%, "
                    f"new fine centroids {sm.get('new_fine_centroids_minted', '—')}, new coarse rooms {sm.get('new_rooms_minted', '—')}, "
                    f"arriving `B15` lift {sm.get('arriving_B_b15_lift_pts', float('nan')):+.2f} pts, native `B15` change {sm.get('native_A_b15_delta_pts', float('nan')):+.2f} pts.")
            (met if sm.get("rule3_pass") is True else miss).append(txt3)
    out = ["**Misses and surprises first.**", ""]
    out += [f"- {x}" for x in miss] or ["- (none)"]
    out += ["", "**Met:**", ""] + ([f"- {x}" for x in met] or ["- (none)"])
    out += ["", "**Run facts:**", ""] + [f"- {x}" for x in info]
    return "\n".join(out)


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
        p0doc = _load_verified(out_root / "p0" / "p0_audit.json", settings, sha, "p0_audit") or {}
        ceil0 = p0doc.get("raw_cross_encoder_ceilings") or {}
        ceil_map = {
            "qwen3_to_jina": "fw1m_qwen3_vs_jina", "jina_to_qwen3": "fw1m_qwen3_vs_jina",
            "clip_to_dino": "monet2m_dino_vs_clip", "siglip2_to_dino": "monet2m_dino_vs_siglip2",
            "siglip2_to_clip": "monet2m_clip_vs_siglip2", "clip_to_siglip2": "monet2m_clip_vs_siglip2",
        }
        lines.append("Column `P0 ceiling` = raw exact overlap of the two encoders' own top-400 lists (P0.3; for Nomic pairs, the Stage-1 Nomic<->Jina ceiling at k=15 shown above). A docked `A`-truth `B@400` near it means docking loses little beyond the encoders' intrinsic disagreement.")
        lines.append("")
        lines.append("| Pair (`B -> A`) | Regime | Arm | `A`-truth `B@15` | `A`-truth `B@400` | `B`-truth `B@400` (vs native A) | `B`-truth `B@400` (vs docked B) | P0 ceiling `mKNN@400` |")
        lines.append("| --- | --- | --- | :---: | :---: | :---: | :---: | ---: |")
        for pair_name, pdata in (s1.get("pairs") or {}).items():
            regime = pdata.get("regime", "—")
            c0 = (ceil0.get(ceil_map.get(pair_name, "")) or {}).get("mknn@400")
            c0s = _pct(c0.get("raw")) if c0 else "—"
            for arm_name, arm in (pdata.get("arms") or {}).items():
                vs_a = arm.get("docked_q_vs_native_A") or {}
                vs_b = arm.get("docked_q_vs_docked_B") or {}
                a_tr = vs_a.get("A_truth") or {}
                b_tr = vs_a.get("B_truth") or {}
                bd_tr = vs_b.get("B_truth") or {}
                lines.append(
                    f"| `{pair_name}` | `{regime}` | `{arm_name}` "
                    f"| {_fmt_ci_pct(a_tr.get('k15'))} | {_fmt_ci_pct(a_tr.get('k400'))} "
                    f"| {_fmt_ci_pct(b_tr.get('k400'))} | {_fmt_ci_pct(bd_tr.get('k400'))} | {c0s} |"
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
            thr1 = float(s2["settings_used"]["p1"]["rule1_max_b400_gap_pts"])
            thr2 = float(s2["settings_used"]["p1"]["rule2_max_pca256_extra_loss_pts"])
            lines.append("")
            lines.append(f"#### P1 Rule 1 — `{dr.get('rule1_arm')}` vs `direct-to-pos` (matched anchors), map-level `B@400` gap in pts (pass iff both gaps <= {thr1:.1f})")
            lines.append("")
            lines.append("| Pair | Arm | `direct-to-pos` | Gap `A`-truth | Gap `B`-truth | Pass | Gap vs other `direct-to-pos` (A / B) |")
            lines.append("| --- | --- | --- | ---: | ---: | :---: | --- |")
            for pname, row in (dr.get("rule1_detail") or {}).items():
                for arm in [dr.get("rule1_arm"), "ctrl-random-rot", "ctrl-shuffled-pair"]:
                    r = row.get(arm) or {}
                    other = "; ".join(f"`{k}`: {v['gap_A_pts']:+.2f} / {v['gap_B_pts']:+.2f}" for k, v in (r.get("gap_vs_other_d2p") or {}).items())
                    lines.append(
                        f"| `{pname}` | `{arm}` | `{row.get('d2p_matched')}` | {r.get('gap_A_pts', float('nan')):+.2f} "
                        f"| {r.get('gap_B_pts', float('nan')):+.2f} | `{r.get('pass')}` | {other or '—'} |"
                    )
            lines.append("")
            lines.append(f"**Rule 1 overall (all pairs):** `{dr.get('rule1_pass')}` | controls fail Rule 1: `{dr.get('rule1_controls_fail')}`")
            lines.append("")
            lines.append(f"#### P1 Rule 2 — docking-specific extra loss at rank 256, exact-search `B@400` pts (pass iff A- and B-truth both <= {thr2:.1f})")
            lines.append("")
            lines.append("| Pair | Truth | Full-width | PCA-256 | Total drop | Single-encoder trunc loss | Extra loss | `ctrl-random-rot` full-width | Pass |")
            lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")
            for pname, row in (dr.get("rule2_per_pair") or {}).items():
                for truth in ("A_truth", "B_truth"):
                    r = row[truth]
                    lines.append(
                        f"| `{pname}` | {truth[0]} | {r['full_width_b400_pts']:.2f} | {r['pca256_b400_pts']:.2f} | {r['total_pca256_drop_pts']:+.2f} "
                        f"| {r['single_encoder_trunc_loss_pts']:.2f} | {r['docking_specific_extra_loss_pts']:+.2f} "
                        f"| {row['ctrl_random_rot_full_width_b400_pts'][truth]:.2f} | `{row['pass']}` |"
                    )
            lines.append("")
            lines.append(f"**Rule 2 overall (all pairs):** `{dr.get('rule2_pass')}` | Stage-2 winner: `{s2.get('stage2_winner')}` (top-3 evaluated: `{s2.get('top3_evaluated')}`)")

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
        lines.append("### P2.1 Neighbor Overlap Across Scale N (headlines `k = N/100` and `k = 0.1% N`; fixed `k` secondary; analytic null `k/(N-1)`)")
        lines.append("")
        lines.append("Cells are raw / chance-calibrated %, with the 95% query-bootstrap interval of the raw value. CKA is linear CKA raw / permutation-calibrated on at most 100K rows.")
        lines.append("")
        lines.append("| Pair | Type | N | `k` 1% | `mKNN@1%` | `k` 0.1% | `mKNN@0.1%` | `mKNN@10` | `mKNN@15` | `mKNN@100` | Linear CKA |")
        lines.append("| --- | --- | ---: | ---: | :---: | ---: | :---: | :---: | :---: | :---: | :---: |")

        def _mk(d: dict[str, Any] | None) -> str:
            if not d:
                return "—"
            ci = d.get("raw_ci")
            base = f"{100*float(d['raw']):.2f} / {100*float(d['calibrated']):.2f}"
            return base + (f" [{100*float(ci[0]):.2f}, {100*float(ci[1]):.2f}]" if ci else "")

        perm_lines: list[str] = []
        for pid, pdata in p2_nb["pairs"].items():
            tag = "single-model comparator" if pdata.get("single_model_comparator") else pdata.get("category", "separate")
            for r in pdata.get("curve") or []:
                fk = r.get("fixed_k_mknn") or {}
                lines.append(
                    f"| `{pid}` | `{tag}` | {int(r['N']):,} | {r.get('k_proportional_1pct') if r.get('k_proportional_1pct') is not None else '—'} "
                    f"| {_mk(r.get('headline_proportional_1pct_mknn'))} | {int(r['k_proportional_01pct'])} | {_mk(r.get('headline_proportional_01pct_mknn'))} "
                    f"| {_mk(fk.get('10'))} | {_mk(fk.get('15'))} | {_mk(fk.get('100'))} "
                    f"| {_fmt_cal(r.get('cka_linear'), dec=3, as_pct=False)} |"
                )
                pc = (fk.get("10") or {}).get("perm_check_at_1k")
                if pc:
                    perm_lines.append(
                        f"| `{pid}` | {pc['n_perm']} | {100*pc['perm_null_mean']:.4f} | {100*pc['analytic_null']:.4f} | {100*pc['perm_null_se']:.4f} | `{pc['agrees_within_3se']}` |"
                    )
        cm = next((pd.get("caption_metadata") for pd in p2_nb["pairs"].values() if pd.get("caption_metadata")), None)
        if cm:
            jc = cm.get("jina_contract_check") or {}
            lines.append("")
            lines.append(
                f"**MONET 250K caption audit:** {cm['n_rows']:,} Florence-2 captions; {100*cm['frac_stripped']:.2f}% had a boilerplate opening stripped (regex in frozen settings `p2.florence_prefix_regex`); "
                f"{100*cm['frac_source_synthetic_z_image']:.2f}% of rows are `source = synthetic-z-image` ({100*cm['frac_source_any_synthetic']:.2f}% any `synthetic-*`). "
                f"Jina caption embeddings: fp32, `rope_theta = 250,000`, contract check on P0's 128 FineWeb rows min cos {jc.get('min_cos')} (required {jc.get('cos_min_required')}). "
                "Captions are one machine captioner's view and include synthetic images: a weaker stand-in for the human alt-text in *Plato's Cave*."
            )
        if perm_lines:
            lines.append("")
            lines.append("#### P2.1b Analytic-null check at N=1,000, k=10 (row-permutation null vs `k/(N-1)`, %)")
            lines.append("")
            lines.append("| Pair | Permutations | Permutation null mean | Analytic `k/(N-1)` | SE | Agree within 3 SE |")
            lines.append("| --- | ---: | ---: | ---: | ---: | :---: |")
            lines.extend(perm_lines)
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
        lines.append("Both $H_0$ readings are reported side by side; neither is primary (plan v2 S3). Cells: raw / permutation-calibrated (p).")
        lines.append("")
        lines.append("| Pair | $H_0$ MST edge overlap (%) | $H_0$ merge-hierarchy cophenetic Spearman | Spectral dist | Band `1..8` diag dom. | `9..16` | `17..32` | `33..64` |")
        lines.append("| --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: |")
        for pid, td in p2_tp["pairs"].items():
            sp = td.get("laplacian_functional_map") or {}
            bands = sp.get("bands") or {}
            lines.append(
                f"| `{pid}` | {_fmt_cal(td.get('h0_mst_edge_overlap'), dec=2, as_pct=True)} "
                f"| {_fmt_cal(td.get('h0_merge_hierarchy_cophenetic'), dec=3, as_pct=False)} "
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


def gen_p2_summary(out_root: Path = OUT_ROOT) -> str:
    """Generated P2 summary: K* decision per pair (with controls), misses first, plus headline curves."""
    settings, sha = load_frozen_settings(out_root / "frozen-settings.json")
    rm = _load_verified(out_root / "p2" / "p2_rooms.json", settings, sha, "p2_rooms")
    nb = _load_verified(out_root / "p2" / "p2_neighbors.json", settings, sha, "p2_neighbors")
    miss: list[str] = []
    met: list[str] = []
    info: list[str] = []
    if rm is not None:
        thr_a = float(rm["settings_used"]["p2"]["rule_ami_ratio_min"])
        thr_c = float(rm["settings_used"]["p2"]["rule_excess_contain6_min"])
        for pid, pd in rm["pairs"].items():
            dec = pd.get("decision_macro_atlas") or {}
            rows = pd.get("rooms") or []
            cells = "; ".join(
                f"K={r['K']}: AMI ratio {r['ami_ratio']:.3f}, excess {r['containment_6_B_in_A']['excess_contain_6']:.3f}"
                + (f" (ctrl {r['controls']['ctrl_shuffled_labels_ami_ratio']:.3f} / {r['controls']['ctrl_shuffled_nn_excess_contain_6']:.3f})" if r.get("controls") else "")
                for r in rows)
            ctrl_ok = all(not (r.get("controls") or {}).get("ctrl_passes_rule", False) for r in rows)
            txt = (f"**`{pid}` (N={pd['N']:,}; rule: AMI ratio >= {thr_a:.2f} AND excess containment >= {thr_c:.2f}):** "
                   f"K* = `{dec.get('K_star')}` (passing K: `{dec.get('passing_Ks')}`); controls fail at every K: `{ctrl_ok}`. {cells}.")
            (met if dec.get("K_star") is not None else miss).append(txt)
    if nb is not None:
        for pid, pd in nb["pairs"].items():
            cur = pd.get("curve") or []
            if not cur:
                continue
            first, last = cur[0], cur[-1]
            def _v(r, key):
                d = r.get(key)
                return f"{100*d['calibrated']:.2f}" if d else "—"
            info.append(
                f"`{pid}`: calibrated `mKNN@1%` {_v(first, 'headline_proportional_1pct_mknn')} at N={first['N']:,} -> {_v(last, 'headline_proportional_1pct_mknn')} at N={last['N']:,}; "
                f"`mKNN@0.1%` {_v(first, 'headline_proportional_01pct_mknn')} -> {_v(last, 'headline_proportional_01pct_mknn')}; "
                f"fixed `mKNN@15` {100*first['fixed_k_mknn']['15']['calibrated']:.2f} -> {100*last['fixed_k_mknn']['15']['calibrated']:.2f}."
            )
    out = ["**Misses and surprises first.**", ""]
    out += [f"- {x}" for x in miss] or ["- (none)"]
    out += ["", "**Met:**", ""] + ([f"- {x}" for x in met] or ["- (none)"])
    out += ["", "**Measurements (headline curves, first -> largest N, calibrated %):**", ""] + ([f"- {x}" for x in info] or ["- (pending)"])
    return "\n".join(out)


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

    # P3a (v2 schema: one block per arm)
    if p3a is not None:
        k_prop = str(p3a.get("k_proportional_01pct"))
        thr = float(p3a["settings_used"]["p3a"]["rule_min_lift_pts"])
        for arm_key, arm in (p3a.get("arms") or {}).items():
            ev = arm.get("eval_full_84k") or {}
            reps = ev.get("representations") or {}
            pdiffs = ev.get("paired_bootstrap_diffs_vs_x_cent") or {}
            lines.append("")
            lines.append(f"### P3a — `{arm_key}`: MiniLM vs Jina agreement on the 84K test pool (4,096 queries; raw / analytic-calibrated %)")
            lines.append("")
            lines.append(f"| Representation | `mKNN@15` | `mKNN@100` | `mKNN@{k_prop}` (0.1%) | cal `mKNN@15` minus `x_cent` (pts, 95% paired CI) | Procrustes MiniLM->Jina `@15` (vs Jina / vs MiniLM truth %) |")
            lines.append("| --- | :---: | :---: | :---: | :---: | :---: |")
            for rep_name, rd in reps.items():
                mk = rd.get("mknn") or {}
                d15 = (pdiffs.get(f"{rep_name}_minus_x_cent") or {}).get("15")
                d_s = f"{100*d15['diff_mean']:+.2f} [{100*d15['ci_low']:+.2f}, {100*d15['ci_high']:+.2f}]" if d15 else "—"
                dk = (rd.get("docking_minilm_to_jina") or {}).get("15")
                dk_s = f"{_pct(dk.get('vs_jina_truth'))} / {_pct(dk.get('vs_minilm_truth'))}" if dk else "—"
                lines.append(f"| `{rep_name}` | {_fmt_cal(mk.get('15'))} | {_fmt_cal(mk.get('100'))} | {_fmt_cal(mk.get(k_prop))} | {d_s} | {dk_s} |")
            sub = arm.get("eval_0318_subsamples_1k") or {}
            if sub:
                lines.append("")
                lines.append(f"`0318`-style {sub.get('n_reps')} x N={sub.get('n_subsample')} subsamples, `mKNN@{sub.get('k')}` (%, mean over subsamples with bootstrap CI over subsamples):")
                lines.append("")
                lines.append("| Representation | raw mean [CI] | calibrated mean [CI] | calibrated minus `x_cent` (pts) [CI] |")
                lines.append("| --- | :---: | :---: | :---: |")
                pdx = sub.get("paired_diff_vs_x_cent_across_reps") or {}
                for rep_name, sd in (sub.get("representations") or {}).items():
                    dd = pdx.get(f"{rep_name}_minus_x_cent")
                    dd_s = f"{100*dd['diff_mean']:+.2f} [{100*dd['ci_low']:+.2f}, {100*dd['ci_high']:+.2f}]" if dd else "—"
                    rc, cc2 = sd.get("raw_ci") or [0, 0], sd.get("calibrated_ci") or [0, 0]
                    lines.append(f"| `{rep_name}` | {_pct(sd.get('raw_mean'))} [{_pct(rc[0])}, {_pct(rc[1])}] | {_pct(sd.get('calibrated_mean'))} [{_pct(cc2[0])}, {_pct(cc2[1])}] | {dd_s} |")
            dec = arm.get("decision_84k") or {}
            fvu = arm.get("sae_test_fvu") or {}
            ctrl = (dec.get("controls") or {})
            cc = ctrl.get("ctrl_shuffled_pair_a_sae_cos_minus_x_cent_k15") or {}
            info = arm.get("sae_info") or {}
            lines.append("")
            lines.append(
                f"**Decision (`a_sae_cos` beats `x_cent` on cal `mKNN@15` by >= {thr:.1f} pt with paired 95% CI above 0):** `{dec.get('passes_p3a_decision_rule')}`"
                f" | SAE test FVU MiniLM `{_fmt_f(fvu.get('minilm'), 4)}`, Jina `{_fmt_f(fvu.get('jina'), 4)}`"
                + (f" | shuffled-pair control diff `{100*cc['diff_mean']:+.2f}` pts [{100*cc['ci_low']:+.2f}, {100*cc['ci_high']:+.2f}], control passes rule: `{ctrl.get('ctrl_shuffled_pair_passes_rule')}`" if cc else "")
            )
            if arm_key.startswith("matched"):
                for enc in ("minilm_16k", "jina_16k"):
                    ti = info.get(enc) or {}
                    if ti:
                        lines.append(f"- matched SAE `{enc}`: val FVU `{_fmt_f(ti.get('val_fvu'), 4)}`, dead-feature fraction `{_fmt_f(ti.get('val_dead_feature_frac'), 4)}`, epochs `{ti.get('epochs')}`")

    # P3c (v2 schema: dev beside devtest)
    if p3c is not None:
        lines.append("")
        lines.append("### P3c — FLORES-200 parallel sentences, 20 languages <-> `eng_Latn` (fit on `dev`, scored on `dev` and `devtest`; Measurement)")
        lines.append("")
        causal = p3c.get("causal_parallel_flores200") or {}
        agg = causal.get("aggregate_20_langs_dev_and_devtest") or {}
        pooled = causal.get("pooled_21_langs_same_lang_15nn") or {}
        lines.append("| Arm | `R@1` dev | `R@1` devtest | `R@10` dev | `R@10` devtest | cal `mKNN@15` dev | cal `mKNN@15` devtest | dev - devtest `R@1` gap (pts) | Pooled 21-lang same-language 15-NN share, devtest (%) |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for arm, ad in agg.items():
            dv, dt = ad.get("dev") or {}, ad.get("devtest") or {}
            lines.append(
                f"| `{arm}` | {_pct(dv.get('mean_recall_at_1_sym'))} | {_pct(dt.get('mean_recall_at_1_sym'))} "
                f"| {_pct(dv.get('mean_recall_at_10_sym'))} | {_pct(dt.get('mean_recall_at_10_sym'))} "
                f"| {_pct(dv.get('mean_mknn_at_15_cal'))} | {_pct(dt.get('mean_mknn_at_15_cal'))} "
                f"| {100*float(ad.get('mean_overfit_gap_r1', float('nan'))):+.2f} | {_pct((pooled.get(arm) or {}).get('same_lang_15nn_share_parallel_21langs'))} |"
            )
        fw2 = p3c.get("descriptive_fineweb2_chunk_map") or {}
        if fw2.get("conditions"):
            lines.append("")
            lines.append(f"#### P3c — FineWeb2 chunk map, same-language 15-NN share (descriptive, non-causal: topic mix and length differ by language; {fw2.get('n_per_language')} chunks/language)")
            lines.append("")
            lines.append("| Condition | Same-language 15-NN share (%) | 95% bootstrap CI (%) |")
            lines.append("| --- | ---: | :---: |")
            for cname, cd in fw2["conditions"].items():
                ci = cd.get("overall_ci") or [None, None]
                lines.append(f"| `{cname}` | {_pct(cd.get('overall_same_lang_15nn_share'))} | [{_pct(ci[0])}, {_pct(ci[1])}] |")

    return "\n".join(lines)


def gen_p3_summary(out_root: Path = OUT_ROOT) -> str:
    settings, sha = load_frozen_settings(out_root / "frozen-settings.json")
    p3a = _load_verified(out_root / "p3" / "p3a_sae_alignment.json", settings, sha, "p3a_sae_alignment")
    p3b = _load_verified(out_root / "p3" / "p3b_room_overlay_summary.json", settings, sha, "p3b_room_overlay_summary")
    p3c = _load_verified(out_root / "p3" / "p3c_multilingual.json", settings, sha, "p3c_multilingual")
    miss, met, info = [], [], []
    if p3a is not None:
        thr = float(p3a["settings_used"]["p3a"]["rule_min_lift_pts"])
        for arm_key, arm in (p3a.get("arms") or {}).items():
            dec = arm.get("decision_84k") or {}
            d = dec.get("a_sae_cos_minus_x_cent_k15") or {}
            ctrl = dec.get("controls") or {}
            txt = (f"**P3a `{arm_key}` (`a_sae_cos` beats `x_cent` on calibrated `mKNN@15`, 84K pool, by >= {thr:.1f} pt with paired CI above 0):** "
                   f"{'MET' if dec.get('passes_p3a_decision_rule') else 'MISSED'}; difference {100*d.get('diff_mean', float('nan')):+.2f} pts "
                   f"[{100*d.get('ci_low', float('nan')):+.2f}, {100*d.get('ci_high', float('nan')):+.2f}]; shuffled-pair control passes: `{ctrl.get('ctrl_shuffled_pair_passes_rule')}`.")
            (met if dec.get("passes_p3a_decision_rule") else miss).append(txt)
            sub = (arm.get("eval_0318_subsamples_1k") or {}).get("paired_diff_vs_x_cent_across_reps", {}).get("a_sae_cos_minus_x_cent")
            if sub:
                info.append(f"P3a `{arm_key}` at `0318`'s protocol (20 x N=1,000, `mKNN@10`): `a_sae_cos` minus `x_cent` {100*sub['diff_mean']:+.2f} pts [{100*sub['ci_low']:+.2f}, {100*sub['ci_high']:+.2f}].")
    if p3b is not None:
        for pid, pd in (p3b.get("pairs") or {}).items():
            for k, kd in sorted((pd.get("by_K") or {}).items(), key=lambda kv: int(kv[0])):
                c = (kd.get("correlations") or {}).get("mknn15_vs_log_mass") or {}
                info.append(f"P3b `{pid}` K={k}: room `mKNN@15` vs log mass Spearman {c.get('rho', float('nan')):+.3f} [{c.get('ci_low', float('nan')):+.3f}, {c.get('ci_high', float('nan')):+.3f}] over {kd.get('n_scored_rooms')} rooms.")
    if p3c is not None:
        agg = (p3c.get("causal_parallel_flores200") or {}).get("aggregate_20_langs_dev_and_devtest") or {}
        for arm, ad in agg.items():
            info.append(f"P3c `{arm}`: FLORES `R@1` dev {100*ad['dev']['mean_recall_at_1_sym']:.2f} / devtest {100*ad['devtest']['mean_recall_at_1_sym']:.2f}.")
    out = ["**Misses and surprises first.**", ""] + ([f"- {x}" for x in miss] or ["- (none)"])
    out += ["", "**Met:**", ""] + ([f"- {x}" for x in met] or ["- (none)"])
    out += ["", "**Measurements:**", ""] + ([f"- {x}" for x in info] or ["- (pending)"])
    return "\n".join(out)


def gen_p5_summary(out_root: Path = OUT_ROOT) -> str:
    settings, sha = load_frozen_settings(out_root / "frozen-settings.json")
    p5 = _load_verified(out_root / "p5_pre" / "p5_pre_results.json", settings, sha, "p5_pre_results")
    if p5 is None:
        return "*(P5-pre pending)*"
    g = p5.get("gate") or {}
    lines = ["**Gate and measurements (generated).**", ""]
    lines.append(f"- **Map trigger (> {100*float(g['threshold']):.1f}% ambient opposite-modality share at k=15, N=100K, any separate-encoder linear arm):** "
                 f"{'TRIGGERED' if g.get('maps_triggered') else 'NOT triggered — all joint 3D maps skipped'}; best arm `{g.get('best_linear_arm')}` at {100*float(g.get('best_linear_opp_mod_share_k15') or 0):.2f}%; "
                 f"per arm " + ", ".join(f"`{k}` {100*v:.2f}%" for k, v in (g.get('per_arm_opp_mod_share_k15') or {}).items()) + f"; shuffled control {100*float(g.get('control_shuffled_opp_mod_share_k15') or 0):.3f}% (fails: `{g.get('control_fails_trigger')}`).")
    lines.append("- Not eligible to trigger (dual / unified encoders, reported for context): " + ", ".join(f"`{k}` {100*v:.2f}%" for k, v in (g.get('comparators_not_eligible_opp_mod_share_k15') or {}).items()) + ".")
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
        lines.append("Ambient cosine space, joint pool of N images + N mapped captions (self excluded). Opposite-modality share = fraction of a query's k nearest that are of the other modality (overall [95% query-bootstrap CI], then image-query and caption-query halves). Ranks are 0-based medians of the matched caption in the joint 2N pool and among the N captions. `mKNN` = image-space vs caption-space neighbor overlap of the same pair index, analytic-null calibrated; it depends only on how the caption side's own neighbor lists change, and a centred Procrustes map changes them very little (it is a rotation up to centring, scale and the added target mean), so Procrustes arms and their shuffled control score almost the same here and only the opposite-modality share separates them.")
        lines.append("")
        lines.append("| N | Arm | Opp-mod `k=15` (%) | image q / caption q (%) | Opp-mod `k=100` (%) | Median rank joint / `I->T` | cal `mKNN@10` (%) | cal `mKNN@N/100` (%) |")
        lines.append("| ---: | --- | :---: | :---: | ---: | :---: | ---: | ---: |")
        any_map = False
        for scale_name in ("N10K", "N100K"):
            sd = (p5["scales"] or {}).get(scale_name)
            if not sd:
                continue
            n_pairs = int(sd.get("n_pairs", 0))
            m3d = sd.get("map_3d") or {}
            any_map = any_map or not m3d.get("skipped", False)
            for arm_name, ad in (sd.get("ambient") or {}).items():
                if not isinstance(ad, dict) or ad.get("skipped"):
                    continue
                o = (ad.get("opp_mod_share_k15") or {})
                ov, oi, ot = o.get("overall") or {}, o.get("image_queries") or {}, o.get("text_queries") or {}
                o100 = ((ad.get("opp_mod_share_k100") or {}).get("overall") or {}).get("mean")
                rj = (ad.get("matched_caption_rank_joint") or {}).get("median")
                ri = (ad.get("matched_caption_rank_i2t") or {}).get("median")
                m10 = (ad.get("mknn_k10_cross_space") or {}).get("calibrated")
                mp = (ad.get("mknn_prop_1pct_cross_space") or {}).get("calibrated")
                lines.append(
                    f"| {n_pairs:,} | `{arm_name}` | {_pct(ov.get('mean'))} [{_pct(ov.get('ci_low'))}, {_pct(ov.get('ci_high'))}] "
                    f"| {_pct(oi.get('mean'))} / {_pct(ot.get('mean'))} | {_pct(o100)} | {_fmt_f(rj, 1)} / {_fmt_f(ri, 1)} | {_pct(m10)} | {_pct(mp)} |"
                )
        if not any_map:
            lines.append("")
            lines.append("No joint 3D maps were built (trigger not met), so no map-level columns.")

        gate = p5.get("gate") or {}
        lines.append("")
        lines.append(
            f"**P5-pre map trigger (any of `{gate.get('trigger_arms_eligible')}` above {100*float(gate.get('threshold', 0)):.1f}% ambient opposite-modality share at k=15, N=100K):** "
            f"maps triggered `{gate.get('maps_triggered')}` (arms `{gate.get('maps_triggered_arms')}`; reason `{gate.get('maps_skipped_reason')}`). "
            f"Best linear arm `{gate.get('best_linear_arm')}` at {_pct(gate.get('best_linear_opp_mod_share_k15'))}%. "
            f"Shuffled control {_pct(gate.get('control_shuffled_opp_mod_share_k15'))}% (fails trigger: `{gate.get('control_fails_trigger')}`)."
        )
        gw = (p5.get("prh_proof_groundwork_computed") or {}).get("summary") or {}
        if gw:
            bs, ba, bl = gw.get("best_good_view_at_le_21p6m_samples") or {}, gw.get("best_good_view_any_samples") or {}, gw.get("best_reference_llm_wit1024") or {}
            lines.append("")
            lines.append("#### P5-pre item 1 — `prh-proof` reading (computed from `paper/runs.csv` and `paper/data/*.csv`; WIT-1024 mutual 10-NN vs DINOv2, N=1,024)")
            lines.append("")
            lines.append("| Quantity | Model | Samples | WIT-1024 `mKNN@10` |")
            lines.append("| --- | --- | ---: | ---: |")
            lines.append(f"| Best good-view text JEPA with <= 21.6M samples | {bs.get('model')} | {bs.get('samples', 0):,.0f} | {_fmt_f(bs.get('wit1024_mknn10'), 4)} |")
            lines.append(f"| Best good-view text JEPA, any budget | {ba.get('model')} | {ba.get('samples', 0):,.0f} | {_fmt_f(ba.get('wit1024_mknn10'), 4)} |")
            lines.append(f"| Best reference LLM | {bl.get('model')} | — | {_fmt_f(bl.get('wit1024_mknn10'), 4)} |")
            lines.append("")
            lines.append(f"Runs registry: {gw.get('n_runs')} rows, by state `{gw.get('runs_by_state')}`. Reference LLMs above the best <= 21.6M-sample good-view model: {gw.get('n_reference_llms_above_best_good_view_le_21p6m')} of {gw.get('n_reference_llms_wit1024')}.")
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


def gen_decisions(out_root: Path = OUT_ROOT) -> str:
    """One row per pre-registered decision rule across the campaign, misses first (generated)."""
    settings, sha = load_frozen_settings(out_root / "frozen-settings.json")
    rows: list[tuple[bool, str]] = []
    s2 = _load_verified(out_root / "p1" / "p1_stage2.json", settings, sha, "p1_stage2")
    s3 = _load_verified(out_root / "p1" / "p1_stage3.json", settings, sha, "p1_stage3")
    if s2 is not None:
        dr = s2["decision_rules"]
        det = dr.get("rule1_detail") or {}
        worst = max((max(r[dr["rule1_arm"]]["gap_A_pts"], r[dr["rule1_arm"]]["gap_B_pts"]) for r in det.values()), default=float("nan"))
        rows.append((bool(dr.get("rule1_pass")), f"| P1 Rule 1 | docking (`{dr['rule1_arm']}`) within 1.0 pt of `direct-to-pos` on map `B@400`, both truths, all 4 pairs | {'MET' if dr.get('rule1_pass') else 'MISSED'} | largest gap (d2p minus docking) {worst:+.2f} pts | `{dr.get('rule1_controls_fail')}` | met against a near-chance competitor |"))
        r2 = dr.get("rule2_per_pair") or {}
        w2 = max((v[t]["docking_specific_extra_loss_pts"] for v in r2.values() for t in ("A_truth", "B_truth")), default=float("nan"))
        drops = [v["A_truth"]["total_pca256_drop_pts"] for v in r2.values()]
        rows.append((bool(dr.get("rule2_pass")), f"| P1 Rule 2 | docking-specific extra loss at rank 256 <= 3.0 pts, both truths, all 8 pairs | {'MET (as written)' if dr.get('rule2_pass') else 'MISSED'} | worst extra loss {w2:+.2f} pts; total drop {min(drops):.2f} to {max(drops):.2f} pts | not testable (null aligner passes) | 256 not adopted (conservative) |"))
    if s3 is not None:
        for pname, pd in (s3.get("pairs") or {}).items():
            sm = (pd.get("modes") or {}).get("dock_plus_surgery_m033") or {}
            if "existing_centroid_share" in sm:
                rows.append((sm.get("rule3_pass") is True, f"| P1 Rule 3 `{pname}` | >= 50% on existing centroids AND arriving `B15` lift >= +5.0 AND native drop <= 0.5 | {'MET' if sm.get('rule3_pass') is True else 'MISSED'} | existing {100*float(sm['existing_centroid_share']):.2f}%; lift {sm['arriving_B_b15_lift_pts']:+.2f}; native {sm['native_A_b15_delta_pts']:+.2f} | baseline (pure dock) has lift 0 | |"))
    rm = _load_verified(out_root / "p2" / "p2_rooms.json", settings, sha, "p2_rooms")
    if rm is not None:
        for pid, pd in rm["pairs"].items():
            dec = pd.get("decision_macro_atlas") or {}
            ctrl_ok = all(not (r.get("controls") or {}).get("ctrl_passes_rule", False) for r in pd.get("rooms") or [])
            best = max(pd.get("rooms") or [], key=lambda r: r["ami_ratio"], default=None)
            rows.append((dec.get("K_star") is not None, f"| P2 `K*` `{pid}` | largest K with AMI ratio >= 0.70 AND excess containment >= 0.75 | {'K* = ' + str(dec.get('K_star')) if dec.get('K_star') is not None else 'MISSED (no K)'} | best AMI ratio {best['ami_ratio']:.3f} at K={best['K']} | `{ctrl_ok}` | {'grid top; true ceiling may be higher' if dec.get('K_star') == 8192 else ''} |"))
    p3a = _load_verified(out_root / "p3" / "p3a_sae_alignment.json", settings, sha, "p3a_sae_alignment")
    if p3a is not None:
        for arm_key, arm in (p3a.get("arms") or {}).items():
            dec = arm.get("decision_84k") or {}
            d = dec.get("a_sae_cos_minus_x_cent_k15") or {}
            ctrl = (dec.get("controls") or {}).get("ctrl_shuffled_pair_passes_rule")
            rows.append((bool(dec.get("passes_p3a_decision_rule")), f"| P3a `{arm_key}` | `a_sae_cos` beats `x_cent` cal `mKNN@15` (84K) by >= 1.0 pt, paired CI above 0 | {'MET' if dec.get('passes_p3a_decision_rule') else 'MISSED'} | {100*d.get('diff_mean', float('nan')):+.2f} pts [{100*d.get('ci_low', float('nan')):+.2f}, {100*d.get('ci_high', float('nan')):+.2f}] | `{ctrl is False}` | |"))
    p5 = _load_verified(out_root / "p5_pre" / "p5_pre_results.json", settings, sha, "p5_pre_results")
    if p5 is not None:
        g = p5.get("gate") or {}
        rows.append((not g.get("maps_triggered"), f"| P5-pre map trigger | some separate-encoder linear arm > 5.0% ambient opp-modality share, k=15, N=100K | {'TRIGGERED' if g.get('maps_triggered') else 'NOT triggered (maps skipped)'} | best `{g.get('best_linear_arm')}` {100*float(g.get('best_linear_opp_mod_share_k15') or 0):.2f}% | `{g.get('control_fails_trigger')}` | gate, not a pass/fail result |"))
    hdr = ["| Step / rule | Pre-registered line | Outcome | Key numbers | Controls fail | Note |", "| --- | --- | --- | --- | :---: | --- |"]
    ordered = [r for ok, r in rows if not ok] + [r for ok, r in rows if ok]
    return "\n".join(hdr + ordered)


def gen_resources(out_root: Path = OUT_ROOT) -> str:
    settings, sha = load_frozen_settings(out_root / "frozen-settings.json")
    lines: list[str] = []
    # Ledger accounting summary if present
    ledger_path = out_root / "ledger.jsonl"
    if ledger_path.exists():
        rows = [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        from experiments.plato_20261126.plato_settings import gpu_budget_used_h
        import subprocess as _sp
        tot_gpu = gpu_budget_used_h(ledger_path)
        # CPU: systemd unit CPUUsage rows + takeover corrections (pre-takeover P0 rows recorded 0 CPU)
        tot_cpu = sum(float(r.get("cpu_core_h", 0.0)) for r in rows if r.get("accounting") in ("cpu_unit", "legacy_correction"))
        max_vram = max((float(r.get("peak_vram_gb", 0.0)) for r in rows if r.get("accounting") == "lease"), default=0.0)
        du = _sp.run(["du", "-sb", str(out_root)], capture_output=True, text=True, check=True).stdout.split()[0]
        tot_disk = int(du) / (1024 ** 3)
        lim = settings["limits"]
        lines.append("## Resource Accounting")
        lines.append("")
        lines.append("GPU = wall time GPU leases were held (lease rows after the takeover cutover, step rows before it; occupancy, not utilisation). CPU = systemd `CPUUsageNSec` per unit plus takeover corrections; P0 recorded no CPU. Disk = live `du` of the campaign directory. Peak VRAM = in-process torch peak per lease (subprocess VRAM, e.g. cuML and the e-means worker, not counted).")
        lines.append("")
        lines.append("| Resource | Used | Ceiling | Status |")
        lines.append("| --- | ---: | ---: | :---: |")
        lines.append(f"| GPU stage-hours | {tot_gpu:.3f} h | {lim['gpu_stage_hours_max']:.1f} h | `{'OK' if tot_gpu <= lim['gpu_stage_hours_max'] else 'OVER'}` |")
        lines.append(f"| CPU core-hours | {tot_cpu:.3f} h | {lim['cpu_core_hours_max']:.1f} h | `{'OK' if tot_cpu <= lim['cpu_core_hours_max'] else 'OVER'}` |")
        lines.append(f"| Peak VRAM (in-process) | {max_vram:.2f} GiB | {lim['vram_cap_gib']} GiB | `{'OK' if max_vram <= lim['vram_cap_gib'] else 'OVER'}` |")
        lines.append(f"| Campaign directory size | {tot_disk:.3f} GiB | {lim['disk_new_gib_max']:.1f} GiB | `{'OK' if tot_disk <= lim['disk_new_gib_max'] else 'OVER'}` |")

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

    lines.append(gen_resources(out_root))
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Plato deterministic Markdown table generator")
    ap.add_argument(
        "--section",
        required=True,
        choices=["p0", "p1", "p1_summary", "p2", "p2_summary", "p3", "p3_summary", "p5_pre", "p5_summary", "decisions", "resources", "report", "all"],
    )
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT)
    ap.add_argument("--write", type=Path, default=None, help="Optional output markdown file path")
    ap.add_argument("--inject", type=Path, default=None,
                    help="Replace the text between '<!-- BEGIN PLATO_TABLES <TAG> -->' and '<!-- END PLATO_TABLES <TAG> -->' in this page")
    ap.add_argument("--tag", default=None, help="Marker tag for --inject (default: section upper-cased)")
    args = ap.parse_args()

    dispatch = {
        "p0": gen_p0,
        "p1": gen_p1,
        "p1_summary": gen_p1_summary,
        "p2_summary": gen_p2_summary,
        "p3_summary": gen_p3_summary,
        "p5_summary": gen_p5_summary,
        "decisions": gen_decisions,
        "resources": gen_resources,
        "p2": gen_p2,
        "p3": gen_p3,
        "p5_pre": gen_p5_pre,
        "report": gen_report,
        "all": gen_report,
    }
    md = dispatch[args.section](args.out_root)
    if args.inject is not None:
        tag = args.tag or args.section.upper()
        b, e = f"<!-- BEGIN PLATO_TABLES {tag} -->", f"<!-- END PLATO_TABLES {tag} -->"
        page = args.inject.read_text(encoding="utf-8")
        if page.count(b) != 1 or page.count(e) != 1:
            raise SystemExit(f"{args.inject}: needs exactly one {b} and one {e}")
        i, j = page.index(b) + len(b), page.index(e)
        args.inject.write_text(page[:i] + "\n" + md + "\n" + page[j:], encoding="utf-8")
        return 0
    if args.write is not None:
        args.write.parent.mkdir(parents=True, exist_ok=True)
        args.write.write_text(md + "\n", encoding="utf-8")
    else:
        print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
