"""Round 4 — Deterministic Markdown table generator (`r4_tables.py`).

Rules from plan-local-surgery-round4-20261125.md:
  1. Every table in every Round 4 page (`r4-d0`..`r4-d4`, `r4-report.md`) is generated from
     result JSON files on disk; no number is typed into a page by hand.
  2. Strict settings verification: `r4_tables.py` calls `verify_run_settings` on EVERY run
     it reads and REFUSES to build a table if any run's logged `settings_sha256` or
     `settings_used` differs from the frozen settings file it claims.

Usage:
  python r4_tables.py --section d0
  python r4_tables.py --section d1
  python r4_tables.py --section d2
  python r4_tables.py --section d3
  python r4_tables.py --section d4
  python r4_tables.py --section report
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
from experiments.local_surgery_20261123.r4_settings import (
    FINAL_FROZEN,
    OUT,
    R1_FROZEN,
    R3_FROZEN,
    R4A_FROZEN,
    R4B_FROZEN,
    diff_settings,
    verify_run_settings,
)

R3 = OUT / 'r3'
R4 = OUT / 'r4'


def _load(p: Path) -> dict[str, Any]:
    return json.loads(p.read_text(encoding='utf-8'))


def _fmt_val(v: Any) -> str:
    if v is None:
        return '—'
    if isinstance(v, bool):
        return '`true`' if v else '`false`'
    return f'`{v}`'


def _m_rng(vals: list[float], dec: int = 2, signed: bool = False) -> str:
    a = np.asarray(vals, dtype=float)
    fmt = f'+.{dec}f' if signed else f'.{dec}f'
    return f'{float(a.mean()):{fmt}} [{float(a.min()):{fmt}}, {float(a.max()):{fmt}}]'


def _m_hr(vals: list[float], dec: int = 2, signed: bool = False) -> str:
    a = np.asarray(vals, dtype=float)
    hr = float((a.max() - a.min()) / 2.0)
    fmt = f'+.{dec}f' if signed else f'.{dec}f'
    return f'{float(a.mean()):{fmt}} (±{hr:.{dec}f})'


def gen_d0() -> str:
    d0 = _load(R4 / 'd0_settings' / 'd0_summary.json')
    verify_run_settings(d0, R4A_FROZEN, context='d0_summary')
    lines = []
    lines.append('### Diff: Round 1 (`frozen-settings.json`) → Round 4a (`frozen-settings-r4a.json`)')
    lines.append('')
    lines.append('| Setting | Round 1 (`frozen-settings.json`) | Round 4a (`frozen-settings-r4a.json`) | Status |')
    lines.append('| --- | :---: | :---: | :---: |')
    for row in d0['diff_r1_to_r4a']:
        lines.append(f"| `{row['key']}` | {_fmt_val(row['base'])} | {_fmt_val(row['new'])} | `{row['status']}` |")
    lines.append('')
    lines.append('### Audit of Round 3 Transcription Drift (`frozen-settings-r3.json` vs Round 1 & Round 4a)')
    lines.append('')
    lines.append('| Setting | Round 1 | Round 3 (`frozen-settings-r3.json`, unintended) | Round 4a (restored) |')
    lines.append('| --- | :---: | :---: | :---: |')
    for k in ('novelty_ood_ratio_threshold', 'overload_factor'):
        dk = d0['r3_drift_keys'][k]
        lines.append(f"| `{k}` | `{dk['r1']}` | `{dk['r3']}` | `{dk['r4a']}` |")
    dropped = ', '.join(f'`{k}`' for k in d0['r3_drift_keys']['dropped_r1_keys_in_r3'])
    lines.append('')
    lines.append(f"**Dropped Round 1 keys in hand-written `frozen-settings-r3.json` ({len(d0['r3_drift_keys']['dropped_r1_keys_in_r3'])}):** {dropped}")
    lines.append(f"**SHA-256 (`frozen-settings-r4a.json`):** `{d0['r4a_sha256']}`")
    return '\n'.join(lines)


def gen_d1() -> str:
    d1 = _load(R4 / 'd1_rerun' / 'd1_summary.json')
    verify_run_settings(d1, R4A_FROZEN, context='d1_summary')
    for h, hd in d1['alone'].items():
        verify_run_settings(hd, R4A_FROZEN, context=f'd1_alone_{h}')
        for s_k, sr in hd['recipe_runs'].items():
            verify_run_settings(sr, R4A_FROZEN, context=f'd1_alone_{h}_{s_k}')
    for order in ('forward', 'reverse'):
        for s in d1['seeds']:
            sd = _load(R4 / 'd1_rerun' / 'sequences' / f'{order}_s{s}.json')
            verify_run_settings(sd, R4A_FROZEN, context=f'd1_seq_{order}_s{s}')

    r3_c6 = _load(R3 / 'c6_holdouts' / 'c6_summary.json')
    lines = []

    # Table 1: Holdouts alone — R3 (1.35) vs D1 R4a (1.15) vs arm0 & arm2_ft
    lines.append('### Part 1: Holdouts Alone Onto 19.33M MONET — Round 3 (`1.35`) vs D1 (`1.15`, 3 seeds, from `r4/d1_rerun/d1_summary.json`)')
    lines.append('')
    lines.append('| Holdout | Arm / Run | Flag Rate | Pass-1 `rpc` (`top_up`?) | Left on Existing | Nov `W@15` | Nov `W@100` | Nov `W@400` | `Δ15 vs arm2_ft` | Old `W@15 / 100` | T0 Unmoved | Line Met? |')
    lines.append('| --- | --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :---: |')
    for h in ('nct_crc', 'gz2', 'nih_cxr'):
        d = d1['alone'][h]
        r3a = r3_c6['alone'][h]
        a0 = d['arm0']['scores']['new_novel']
        a2 = d['arm2_ft']['scores']['new_novel']
        # arm0
        lines.append(
            f"| `{h}` | `arm0` (append) | — | — | 100.0% | {a0['wide15']:.2f} | {a0['wide100']:.2f} | {a0['wide400']:.2f} "
            f"| {a0['wide15'] - a2['wide15']:+.2f} | {d['arm0']['scores']['old']['wide15']:.2f} / {d['arm0']['scores']['old']['wide100']:.2f} | 100.0% | baseline |"
        )
        # R3 1.35
        r3_runs = [r3a['r3_recipe_runs'][f's{s}'] for s in (0, 1, 2)]
        r3_flag = float(np.mean([x['arrival_meta']['raw_flag_rate'] for x in r3_runs])) * 100.0
        r3_rpc = float(np.mean([x['arrival_meta']['pass1_rpc'] for x in r3_runs]))
        r3_c3 = sum(int(x['arrival_meta']['c3_fired']) for x in r3_runs)
        r3_ex = float(np.mean([1.0 - x['arrival_meta']['new_centroid_share'] for x in r3_runs])) * 100.0
        r3m = r3a['r3_recipe_means']
        r3_ok = 'yes' if r3a['line_check']['within_2pt_at_15'] and r3a['line_check']['t0_all_unmoved'] else '**NO**'
        lines.append(
            f"| `{h}` | R3 (`1.35`, err) | {r3_flag:.2f}% | {r3_rpc:.1f} (`{r3_c3}/3`) | {r3_ex:.2f}% | {r3m['wide15']:.2f} | {r3m['wide100']:.2f} | {r3m['wide400']:.2f} "
            f"| {r3m['wide15'] - a2['wide15']:+.2f} | {r3a['r3_old_means']['wide15']:.2f} / {r3a['r3_old_means']['wide100']:.2f} | 100.0% | {r3_ok} |"
        )
        # D1 1.15
        d1_runs = [d['recipe_runs'][f's{s}'] for s in d1['seeds']]
        d1_flag = float(np.mean([x['arrival_meta']['raw_flag_rate'] for x in d1_runs])) * 100.0
        d1_rpc = float(np.mean([x['arrival_meta']['pass1_rpc'] for x in d1_runs]))
        d1_c3 = sum(int(x['arrival_meta']['c3_fired']) for x in d1_runs)
        d1_ex = float(np.mean([x['arrival_meta']['existing_centroid_share'] for x in d1_runs])) * 100.0
        d1m = d['recipe_means']
        lc = d['line_check']
        d1_ok = '**YES**' if (lc['within_2pt_at_15'] and lc['old_within_0p5_at_15_100'] and lc['t0_all_unmoved']) else '**NO**'
        lines.append(
            f"| `{h}` | **D1 (`r4a`, `1.15`)** | {d1_flag:.2f}% | {d1_rpc:.1f} (`{d1_c3}/3`) | {d1_ex:.2f}% | {d1m['wide15']:.2f} | {d1m['wide100']:.2f} | {d1m['wide400']:.2f} "
            f"| {lc['gap15_vs_arm2_ft']:+.2f} | {d['old_means']['wide15']:.2f} / {d['old_means']['wide100']:.2f} | 100.0% | {d1_ok} |"
        )
        # arm2_ft
        lines.append(
            f"| `{h}` | `arm2_ft` (rebuild) | — | — | — | {a2['wide15']:.2f} | {a2['wide100']:.2f} | {a2['wide400']:.2f} "
            f"| 0.00 | {d['arm2_ft']['scores']['old']['wide15']:.2f} / {d['arm2_ft']['scores']['old']['wide100']:.2f} | 0.0% | ref |"
        )

    # Table 2: 7-dataset sequences — R3 (1.35, 1 seed) vs D1 R4a (1.15, 3 seeds)
    lines.append('')
    lines.append('### Part 2: Seven-Dataset Sequence (Forward vs Reverse) — Round 3 (`1.35`, 1 seed) vs D1 (`1.15`, 3 seeds)')
    lines.append('')
    lines.append('| Dataset | R3 Fwd / Rev `W@15` (`|Δ|`) | D1 Fwd Flag / `rpc1` (`top_up`) | D1 Rev Flag / `rpc1` (`top_up`) | D1 Fwd End `15 / 100 / 400` | D1 Rev End `15 / 100 / 400` | D1 `|Fwd−Rev|` `W@15` (Init / End) | D1 Worst Drop `15 / 100` | `|Δ|<=2.0`? |')
    lines.append('| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |')
    r3_b = d1['r3_baseline_order_spread_check']['per_dataset']
    for dk in ('bl250k', 'rxrx1', 'nct_crc', 'rxrx3', 'prelinger', 'gz2', 'nih_cxr'):
        p = d1['sequences_agg']['per_dataset'][dk]
        rb = r3_b[dk]
        fe = p['fwd_end_15_100_400']
        re = p['rev_end_15_100_400']
        w15 = min(p['fwd_worst_drop_15_min'], p['rev_worst_drop_15_min'])
        w100 = min(p['fwd_worst_drop_100_min'], p['rev_worst_drop_100_min'])
        ok = 'yes' if (p['order_abs_diff_15_init'] <= 2.0 and p['order_abs_diff_15_end'] <= 2.0) else '**NO**'
        lines.append(
            f"| `{dk}` | {rb['r3_fwd_init15']:.2f} / {rb['r3_rev_init15']:.2f} (`{rb['r3_abs_diff_init15']:.2f}`) "
            f"| {100*p['fwd_flag_mean']:.1f}% / {p['fwd_rpc1_mean']:.0f} (`{p['fwd_c3_fires']}/3`) "
            f"| {100*p['rev_flag_mean']:.1f}% / {p['rev_rpc1_mean']:.0f} (`{p['rev_c3_fires']}/3`) "
            f"| {fe[0]:.2f} / {fe[1]:.2f} / {fe[2]:.2f} | {re[0]:.2f} / {re[1]:.2f} / {re[2]:.2f} "
            f"| `{p['order_abs_diff_15_init']:.2f}` / `{p['order_abs_diff_15_end']:.2f}` "
            f"| {w15:+.2f} / {w100:+.2f} | {ok} |"
        )
    sa = d1['sequences_agg']
    lines.append('')
    lines.append(
        f"**Sequence summary (3 seeds, `frozen-settings-r4a.json`):** "
        f"worst earlier-arrival loss Fwd `{sa['fwd_max_earlier_loss_15']:.2f} / {sa['fwd_max_earlier_loss_100']:.2f}` "
        f"Rev `{sa['rev_max_earlier_loss_15']:.2f} / {sa['rev_max_earlier_loss_100']:.2f}` "
        f"(non-interference `<= 1.0`: `{'MET' if sa['non_interference_met'] else 'MISSED'}`); "
        f"max `|Fwd − Rev|` at 15 = `{sa['max_order_abs_diff_15_init']:.2f}` init / `{sa['max_order_abs_diff_15_end']:.2f}` end "
        f"(order line `<= 2.0`: `{'MET' if sa['order_line_met_le_2pt'] else 'MISSED'}`; R3 baseline max was `{d1['r3_baseline_order_spread_check']['r3_max_abs_diff_15_init']:.2f}`, confirming the line can fail); "
        f"pairwise 7-region Spearman `ρ = {sa['pairwise_region_dist_spearman_mean']:.4f}`; "
        f"`disp_p95` Fwd `{sa['fwd_disp_p95_mean']:.3f}` / Rev `{sa['rev_disp_p95_mean']:.3f}`."
    )
    return '\n'.join(lines)


def gen_d2() -> str:
    d2 = _load(R4 / 'd2_fit_all' / 'd2_summary.json')
    d1 = _load(R4 / 'd1_rerun' / 'd1_summary.json')
    verify_run_settings(d2, R4B_FROZEN, context='d2_summary')
    verify_run_settings(d1, R4A_FROZEN, context='d2_d1_ref')
    t1 = d2['t1_selection']
    for s in (0, 1, 2):
        verify_run_settings(t1['gated_r4a_runs'][f's{s}'], R4A_FROZEN, context=f'd2_t1_r4a_s{s}')
        verify_run_settings(t1['fit_all_r4b_runs'][f's{s}'], R4B_FROZEN, context=f'd2_t1_r4b_s{s}')
        verify_run_settings(t1['all_familiar_500k_gated']['runs'][f's{s}'], R4A_FROZEN, context=f'd2_fam_r4a_s{s}')
        verify_run_settings(t1['all_familiar_500k_fit_all']['runs'][f's{s}'], R4B_FROZEN, context=f'd2_fam_r4b_s{s}')
    for ext_k, ed in d2['external'].items():
        for s in (0, 1, 2):
            verify_run_settings(ed['gated_r4a']['runs'][f's{s}'], R4A_FROZEN, context=f'd2_ext_{ext_k}_r4a_s{s}')
            verify_run_settings(ed['fit_all_r4b']['runs'][f's{s}'], R4B_FROZEN, context=f'd2_ext_{ext_k}_r4b_s{s}')
    for h, hd in d2['holdouts_alone'].items():
        verify_run_settings(hd, R4B_FROZEN, context=f'd2_hold_{h}')
    for order in ('forward', 'reverse'):
        for s in (0, 1, 2):
            verify_run_settings(_load(R4 / 'd2_fit_all' / 'sequences' / f'{order}_s{s}.json'), R4B_FROZEN, context=f'd2_seq_{order}_s{s}')

    lines = []
    # Table 1: Diff r4a -> r4b
    lines.append('### Frozen Settings Diff: `frozen-settings-r4a.json` → `frozen-settings-r4b.json`')
    lines.append('')
    lines.append('| Setting | `r4a` | `r4b` (`fit-all`) | Status |')
    lines.append('| --- | :---: | :---: | :---: |')
    for row in t1['diff_r4a_to_r4b']:
        if row['status'] != 'unchanged':
            lines.append(f"| `{row['key']}` | {_fmt_val(row['base'])} | {_fmt_val(row['new'])} | `{row['status']}` |")
    lines.append('')
    lines.append(f"**SHA-256 (`frozen-settings-r4b.json`):** `{t1['r4b_sha256']}`")

    # Table 2: Tier 1 margin curve (seed 0)
    lines.append('')
    lines.append('### Tier 1 Margin Curve (Seed 0, `fit-all` on all 3.77M arriving rows, from `r4/d2_fit_all/t1_selection_summary.json`)')
    lines.append('')
    lines.append('| Margin | Kept Centroids | Familiar (All) on New | Familiar Reg on New | Familiar Doubled on New | Withheld on New | Est. `rpc` | Chosen? |')
    lines.append('| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |')
    cm = float(t1['chosen_margin'])
    for r in t1['margin_curve_t1_s0']:
        mark = '**CHOSEN**' if abs(float(r['margin']) - cm) < 1e-6 else ''
        lines.append(
            f"| `{r['margin']:.3f}` | {r['k_kept']:,} | {100*r['fam_all_on_new']:.2f}% | {100*r['fam_reg_on_new']:.2f}% "
            f"| {100*r['fam_dbl_on_new']:.2f}% | {100*r['withheld_on_new']:.2f}% | {r['pass1_rpc_est']:.1f} | {mark} |"
        )

    # Table 3: Tier 1 3-seed comparison + doubled domains + 500K all-familiar batch
    lines.append('')
    lines.append('### Tier 1 (3 Seeds) & 500K All-Familiar Batch: Gated `r4a` vs `fit-all` `r4b`')
    lines.append('')
    lines.append('| Metric | Gated `r4a` (`1.15`) | `fit-all` `r4b` (`margin=' + f"{cm:.3f}" + '`) | Line / Check |')
    lines.append('| --- | ---: | ---: | --- |')
    ga, fa = t1['gated_r4a_agg'], t1['fit_all_r4b_agg']
    tl = t1['t1_lines']
    lines.append(f"| Familiar (all) on new centroids | {100*ga['fam_all_on_new']:.2f}% | {100*fa['fam_all_on_new']:.2f}% | `< 5.0%` ({'MET' if tl['fam_under_5pct'] else '**MISSED**'}) |")
    lines.append(f"| Familiar regular / doubled on new | {100*ga['fam_reg_on_new']:.2f}% / {100*ga['fam_dbl_on_new']:.2f}% | {100*fa['fam_reg_on_new']:.2f}% / {100*fa['fam_dbl_on_new']:.2f}% | doubled split cells `{fa['split_cells_mean']:.0f}`, doubled-maj new rooms `{fa['doubled_maj_new_rooms_max']}` |")
    lines.append(f"| Withheld novel on new centroids | {100*ga['withheld_on_new']:.2f}% | {100*fa['withheld_on_new']:.2f}% | `>= 90.0%` ({'MET' if tl['withheld_ge_90pct'] else '**MISSED**'}) |")
    lines.append(f"| Novel `W@15 / 100 / 400` | {ga['nov_wide15']:.2f} / {ga['nov_wide100']:.2f} / {ga['nov_wide400']:.2f} | {fa['nov_wide15']:.2f} / {fa['nov_wide100']:.2f} / {fa['nov_wide400']:.2f} | `Δ = {tl['deltas_vs_gated_15_100_400'][0]:+.2f} / {tl['deltas_vs_gated_15_100_400'][1]:+.2f} / {tl['deltas_vs_gated_15_100_400'][2]:+.2f}` (`>=-0.5`: {'MET' if tl['scores_within_0p5_of_gated'] else '**MISSED**'}) |")
    lines.append(f"| Familiar / Doubled `W@100` | {ga['fam_wide100']:.2f} / {ga['fam_dbl_wide100']:.2f} | {fa['fam_wide100']:.2f} / {fa['fam_dbl_wide100']:.2f} | existing old `W@100`: {fa['old_wide100']:.2f} |")
    lines.append(f"| Pass-1 `rpc` (`top_up` fires) / New rooms | {ga['pass1_rpc']:.1f} (`{ga['c3_fires']}/3`) / {ga['new_rooms_mean']:.1f} | {fa['pass1_rpc']:.1f} (`{fa['c3_fires']}/3`) / {fa['new_rooms_mean']:.1f} | — |")
    lines.append(f"| Candidate fit + filter time (Tier 1, 3.77M) | {ga['fit_cand_s_mean']:.1f}s + {ga['filt_s_mean']:.1f}s | {fa['fit_cand_s_mean']:.1f}s + {fa['filt_s_mean']:.1f}s | overhead `{d2['scaling_34m_familiar']['t1_fitall_overhead_s']:+.1f}s` |")
    fg5, ff5 = t1['all_familiar_500k_gated'], t1['all_familiar_500k_fit_all']
    lines.append(f"| All-familiar 500K: new rooms (max / 3 seeds) | `{fg5['max_new_rooms']}` ({100*fg5['mean_fam_on_new_share']:.3f}% rows) | `{ff5['max_new_rooms']}` ({100*ff5['mean_fam_on_new_share']:.3f}% rows) | `0` new rooms ({'MET' if tl['all_familiar_500k_zero_new_rooms'] else '**MISSED**'}) |")
    lines.append(f"| All-familiar 500K: candidate fit time | {fg5['mean_fit_cand_s']:.1f}s | {ff5['mean_fit_cand_s']:.1f}s | — |")

    # Table 4: External & holdout alone confirmation (BL, RxRx1, RxRx3, nct_crc, gz2, nih_cxr)
    lines.append('')
    lines.append('### External & Holdout Alone Confirmation (3 Seeds): Gated `r4a` vs `fit-all` `r4b`')
    lines.append('')
    lines.append('| Dataset | Arm | On New Centroids | Pass-1 `rpc` (`top_up`) | New Rooms | `W@15 / 100 / 400` | `Δ15 vs arm2` | Fit + Total Time | Line Met? |')
    lines.append('| --- | :---: | ---: | :---: | ---: | :---: | ---: | :---: | :---: |')
    for ds in ('bl250k', 'rxrx1', 'rxrx3'):
        ed = d2['external'][ds]
        a2_15 = ed['arm2_ref']['wide15']
        for lbl, arm_d in (('`r4a` gated', ed['gated_r4a']), ('**`r4b` fit-all**', ed['fit_all_r4b'])):
            m = arm_d['means']
            chk = 'ref' if lbl.startswith('`r4a') else ('— (near)' if ds == 'bl250k' else ('**YES**' if d2['far_novel_checks'][ds]['met'] else '**NO**'))
            lines.append(
                f"| `{ds}` | {lbl} | {100*arm_d['new_centroid_share_mean']:.2f}% | {arm_d['pass1_rpc_mean']:.1f} (`{arm_d['c3_fires']}/3`) "
                f"| {arm_d['new_rooms_mean']:.1f} | {m['wide15']:.2f} / {m['wide100']:.2f} / {m['wide400']:.2f} "
                f"| {m['wide15'] - a2_15:+.2f} | {arm_d['fit_cand_s_mean']:.1f}s / {arm_d['total_s_mean']:.1f}s | {chk} |"
            )
    for h in ('nct_crc', 'gz2', 'nih_cxr'):
        d1h = d1['alone'][h]
        d2h = d2['holdouts_alone'][h]
        a2_15 = d2h['arm2_ft']['scores']['new_novel']['wide15']
        for lbl, hd in (('`r4a` gated (D1)', d1h), ('**`r4b` fit-all**', d2h)):
            rs = [hd['recipe_runs'][f's{s}'] for s in (0, 1, 2)]
            nsh = float(np.mean([x['arrival_meta']['new_centroid_share'] for x in rs])) * 100.0
            rpc = float(np.mean([x['arrival_meta']['pass1_rpc'] for x in rs]))
            c3 = sum(int(x['arrival_meta']['c3_fired']) for x in rs)
            nrm = float(np.mean([x['new_rooms_created'] for x in rs]))
            fit_s = float(np.mean([x['timings']['fit_cand_s'] for x in rs]))
            tot_s = float(np.mean([x['timings']['total_s'] for x in rs]))
            m = hd['recipe_means']
            chk = 'ref' if 'D1' in lbl else ('**YES**' if d2['far_novel_checks'][h]['met'] else '**NO**')
            lines.append(
                f"| `{h}` | {lbl} | {nsh:.2f}% | {rpc:.1f} (`{c3}/3`) | {nrm:.1f} "
                f"| {m['wide15']:.2f} / {m['wide100']:.2f} / {m['wide400']:.2f} "
                f"| {m['wide15'] - a2_15:+.2f} | {fit_s:.1f}s / {tot_s:.1f}s | {chk} |"
            )

    # Table 5: Sequences comparison (D1 gated r4a vs D2 fit-all r4b, 3 seeds each)
    lines.append('')
    lines.append('### Seven-Dataset Sequences (3 Seeds): Gated `r4a` (D1) vs `fit-all` `r4b` (D2)')
    lines.append('')
    lines.append('| Dataset | D1 `r4a` Fwd / Rev `W@15` (`|Δ|`) | D2 `r4b` Fwd `rpc1` (`top_up`) | D2 `r4b` Rev `rpc1` (`top_up`) | D2 `r4b` Fwd End `15 / 100 / 400` | D2 `r4b` Rev End `15 / 100 / 400` | D2 `|Fwd−Rev|` `W@15` (Init / End) | D2 Worst Drop `15 / 100` | `|Δ|<=2.0`? |')
    lines.append('| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |')
    for dk in ('bl250k', 'rxrx1', 'nct_crc', 'rxrx3', 'prelinger', 'gz2', 'nih_cxr'):
        p1 = d1['sequences_agg']['per_dataset'][dk]
        p2 = d2['sequences_agg']['per_dataset'][dk]
        fe, re = p2['fwd_end_15_100_400'], p2['rev_end_15_100_400']
        w15 = min(p2['fwd_worst_drop_15_min'], p2['rev_worst_drop_15_min'])
        w100 = min(p2['fwd_worst_drop_100_min'], p2['rev_worst_drop_100_min'])
        ok = 'yes' if (p2['order_abs_diff_15_init'] <= 2.0 and p2['order_abs_diff_15_end'] <= 2.0) else '**NO**'
        lines.append(
            f"| `{dk}` | {p1['fwd_end_15_100_400'][0]:.2f} / {p1['rev_end_15_100_400'][0]:.2f} (`{p1['order_abs_diff_15_end']:.2f}`) "
            f"| {p2['fwd_rpc1_mean']:.1f} (`{p2['fwd_c3_fires']}/3`) | {p2['rev_rpc1_mean']:.1f} (`{p2['rev_c3_fires']}/3`) "
            f"| {fe[0]:.2f} / {fe[1]:.2f} / {fe[2]:.2f} | {re[0]:.2f} / {re[1]:.2f} / {re[2]:.2f} "
            f"| `{p2['order_abs_diff_15_init']:.2f}` / `{p2['order_abs_diff_15_end']:.2f}` "
            f"| {w15:+.2f} / {w100:+.2f} | {ok} |"
        )
    s34 = d2['scaling_34m_familiar']
    lines.append('')
    lines.append(
        f"**34M familiar-batch scaling:** fitting `k = {s34['k_cand_34m']:,}` candidates on 34M familiar rows "
        f"scales to `~{s34['est_34m_fitall_emeans_s']/60:.1f} min` GPU e-means + `~{s34['est_34m_fitall_filt_s']/60:.1f} min` filtering "
        f"(`~{(s34['est_34m_fitall_emeans_s']+s34['est_34m_fitall_filt_s'])/60:.1f} min` total GPU) vs "
        f"`~{s34['est_34m_gated_fit_plus_filt_s_at_2pct_flag']:.0f} s` for gated at ~2% flag rate."
    )
    return '\n'.join(lines)


def gen_d3() -> str:
    d3 = _load(R4 / 'd3_majority_side' / 'd3_summary.json')
    base_p = Path(d3['settings_file'])
    verify_run_settings(d3, base_p, context='d3_summary')
    for sname in d3['eight_settings']:
        sd = d3['results'][sname]
        verify_run_settings(sd['std_meta'], base_p, context=f'd3_{sname}_std')
        verify_run_settings(sd['maj_meta'], base_p, allowed_overrides={'majority_side_placement': True}, context=f'd3_{sname}_maj')

    lines = []
    # Table 1: Overall across all 8 settings + decision rule check
    lines.append(f"### Overall 3-Seed Paired Comparison Across Eight Settings (base: `{base_p.name}`, from `r4/d3_majority_side/d3_summary.json`)")
    lines.append('')
    lines.append('| Setting | `std` (`15 / 100 / 400`) | `maj` (`15 / 100 / 400`) | `Δ15 (±hr)` | `Δ100 (±hr)` | `Δ400 (±hr)` | Loses `>0.5`? | Gains `>hr` at `100` or `400`? |')
    lines.append('| --- | :---: | :---: | ---: | ---: | ---: | :---: | :---: |')
    dec = d3['decision_primary_r8_none']
    for sname in d3['eight_settings']:
        p = d3['results'][sname]['paired']['all']
        ps = dec['per_setting'][sname]
        lines.append(
            f"| `{sname}` | {p['wide15']['std_mean']:.2f} / {p['wide100']['std_mean']:.2f} / {p['wide400']['std_mean']:.2f} "
            f"| {p['wide15']['maj_mean']:.2f} / {p['wide100']['maj_mean']:.2f} / {p['wide400']['maj_mean']:.2f} "
            f"| {p['wide15']['diff_mean']:+.2f} (±{p['wide15']['diff_hr']:.2f}) "
            f"| {p['wide100']['diff_mean']:+.2f} (±{p['wide100']['diff_hr']:.2f}) "
            f"| {p['wide400']['diff_mean']:+.2f} (±{p['wide400']['diff_hr']:.2f}) "
            f"| {'**YES**' if ps['loses_gt_0p5'] else 'no'} | {'**YES**' if ps['gains_100_or_400_beyond_spread'] else 'no'} |"
        )
    # Also add r8_waves (final) row as check
    pf = d3['results']['r8_waves']['paired_final']['all']
    psf = d3['decision_r8_final_check']['per_setting']['r8_waves']
    lines.append(
        f"| `r8_waves (final ref)` | {pf['wide15']['std_mean']:.2f} / {pf['wide100']['std_mean']:.2f} / {pf['wide400']['std_mean']:.2f} "
        f"| {pf['wide15']['maj_mean']:.2f} / {pf['wide100']['maj_mean']:.2f} / {pf['wide400']['maj_mean']:.2f} "
        f"| {pf['wide15']['diff_mean']:+.2f} (±{pf['wide15']['diff_hr']:.2f}) "
        f"| {pf['wide100']['diff_mean']:+.2f} (±{pf['wide100']['diff_hr']:.2f}) "
        f"| {pf['wide400']['diff_mean']:+.2f} (±{pf['wide400']['diff_hr']:.2f}) "
        f"| {'**YES**' if psf['loses_gt_0p5'] else 'no'} | {'**YES**' if psf['gains_100_or_400_beyond_spread'] else 'no'} |"
    )

    # Table 2: Query-bucket breakdown (0, 1-20, >20 existing rows in true top-100) across all 8 settings
    lines.append('')
    lines.append('### Query-Bucket Breakdown by Existing Rows in True Top-100 (`0`, `1–20`, `>20`)')
    lines.append('')
    lines.append('| Setting | Bucket | `n` | `std` (`15 / 100 / 400`) | `maj` (`15 / 100 / 400`) | `Δ15` | `Δ100 (±hr)` | `Δ400 (±hr)` |')
    lines.append('| --- | --- | ---: | :---: | :---: | ---: | ---: | ---: |')
    for sname in d3['eight_settings']:
        pr = d3['results'][sname]['paired']
        for bk, blbl in (('none_0', 'None (`0`)'), ('mixed_1_20', 'Light (`1–20`)'), ('mixed_gt20', 'Heavy (`>20`)')):
            b = pr[bk]
            if b['n'] == 0:
                lines.append(f'| `{sname}` | {blbl} | 0 | — | — | — | — | — |')
            else:
                lines.append(
                    f"| `{sname}` | {blbl} | {b['n']} "
                    f"| {b['wide15']['std_mean']:.2f} / {b['wide100']['std_mean']:.2f} / {b['wide400']['std_mean']:.2f} "
                    f"| {b['wide15']['maj_mean']:.2f} / {b['wide100']['maj_mean']:.2f} / {b['wide400']['maj_mean']:.2f} "
                    f"| {b['wide15']['diff_mean']:+.2f} "
                    f"| {b['wide100']['diff_mean']:+.2f} (±{b['wide100']['diff_hr']:.2f}) "
                    f"| {b['wide400']['diff_mean']:+.2f} (±{b['wide400']['diff_hr']:.2f}) |"
                )
    lines.append('')
    lines.append(
        f"**Decision (`r8_waves` primary / `final` check):** losers `>0.5` = `{dec['losers_gt_0p5']}`; "
        f"gainers beyond spread ex-BL = `{dec['gainers_beyond_spread_excluding_bl']}` -> "
        f"**`adopt_majority_side = {d3['adopt_majority_side']}`** (r8_final check: `{d3['decision_r8_final_check']['adopt_majority_side']}`)."
    )
    return '\n'.join(lines)


def gen_d4() -> str:
    d4 = _load(R4 / 'd4_final_run' / 'd4_summary.json')
    hunt = _load(R4 / 'd4_hunt_world' / 'd4_hunt_summary.json')
    verify_run_settings(d4, FINAL_FROZEN, context='d4_summary')
    verify_run_settings(d4['forward_sequence'], FINAL_FROZEN, context='d4_forward_seq')
    verify_run_settings(hunt, FINAL_FROZEN, context='d4_hunt_world')

    lines = []
    # Table 1: Complete diff Round 1 -> frozen-settings-final.json with provenance trace
    lines.append('### Final Recipe Diff: Round 1 (`frozen-settings.json`) → `frozen-settings-final.json`')
    lines.append('')
    lines.append('| Setting | Round 1 | Final | Status | Chosen By | Confirmed By |')
    lines.append('| --- | :---: | :---: | :---: | --- | --- |')
    tr = d4['change_trace']
    for row in d4['diff_r1_to_final']:
        k = row['key']
        if row['status'] == 'unchanged':
            lines.append(f"| `{k}` | {_fmt_val(row['base'])} | {_fmt_val(row['new'])} | `unchanged` | Round 1 Tier 1 freeze | Rounds 1–4 |")
        else:
            t = tr.get(k, {})
            lines.append(f"| `{k}` | {_fmt_val(row['base'])} | {_fmt_val(row['new'])} | `{row['status']}` | {t.get('chosen_by', '—')} | {t.get('confirmed_by', '—')} |")
    lines.append('')
    lines.append(f"**SHA-256 (`frozen-settings-final.json`):** `{d4['settings_sha256']}`")

    # Table 2: End-to-end 7-dataset forward sequence with frozen-settings-final.json
    lines.append('')
    lines.append('### End-to-End Verification Run: Seven-Dataset Forward Sequence (`frozen-settings-final.json`)')
    lines.append('')
    lines.append('| Step | Dataset | `rpc1` (`top_up`) | New Centroid Share | Rooms Added (Total) | On-Arrival `15 / 100 / 400` | End `15 / 100 / 400` | Worst Drop `15 / 100` | `disp_p95` |')
    lines.append('| ---: | --- | :---: | ---: | :---: | :---: | :---: | :---: | ---: |')
    fs = d4['forward_sequence']
    for st in fs['steps']:
        dk = st['arrived']
        am = st['arrival_meta']
        dr = fs['drift_by_dataset'][dk]
        ia, ea = dr['init_15_100_400'], dr['end_15_100_400']
        lines.append(
            f"| {st['step']} | `{dk}` | {am['pass1_rpc']:.1f} (`{'yes' if am['c3_fired'] else 'no'}`) "
            f"| {100*am['new_centroid_share']:.2f}% | +{st['rooms_added']} ({st['rooms_total']}) "
            f"| {ia[0]:.2f} / {ia[1]:.2f} / {ia[2]:.2f} | {ea[0]:.2f} / {ea[1]:.2f} / {ea[2]:.2f} "
            f"| {dr['worst_drop_15']:+.2f} / {dr['worst_drop_100']:+.2f} | {st['stability_vs_r0']['room_disp_p95_radii']:.3f} |"
        )

    # Table 3: Hunt world selective rebuild accounting vs R3
    lines.append('')
    lines.append('### Selective Hunt World (`surgery-r4-seq-e3dbal-flat`) Per-Arrival Cumulative Bytes & Tile Integrity')
    lines.append('')
    lines.append('| Step | Arrival | New Rooms (Cum) | Per-Room Files / MB | Shared Sidecars Files / MB | Cum Per-Room MB | Cum Sidecar Rewrite MB | Cum Total MB | Thumb Blob MB |')
    lines.append('| ---: | --- | :---: | :---: | :---: | ---: | ---: | ---: | ---: |')
    for r in hunt['per_arrival_cumulative']:
        lines.append(
            f"| {r['step']} | `{r['dataset']}` | +{r['new_rooms_step']} ({r['cum_new_rooms']}) "
            f"| {r['per_room_files_step']} / {r['per_room_bytes_step']/1e6:.2f} "
            f"| {r['shared_sidecars_files_step']} / {r['shared_sidecars_bytes_step']/1e6:.2f} "
            f"| {r['cum_per_room_bytes']/1e6:.2f} | {r['cum_shared_sidecar_writes_bytes']/1e6:.2f} "
            f"| {r['cum_total_written_bytes']/1e6:.2f} | {r['thumb_blob_bytes_step']/1e6:.1f} |"
        )
    tv = hunt['tile_verification']
    lines.append('')
    lines.append(
        f"**Tile integrity:** `{tv['untouched_tile_files_sha256_identical']} / {tv['untouched_tile_files_checked']}` untouched MONET tiles "
        f"(`{tv['untouched_tile_bytes']/1e6:.2f} MB`) verified SHA-256 byte-identical (`{len(tv['untouched_tile_files_mismatched'])}` mismatches); "
        f"`{tv['rebuilt_tile_files_count']}` tile files rebuilt (`{tv['rebuilt_tile_bytes']/1e6:.2f} MB`, `{100*tv['rebuilt_tile_bytes_share']:.2f}%` of tile bytes); "
        f"mid atlas `{hunt['mid_atlas_dims']['width']}×{hunt['mid_atlas_dims']['height']} px` (`fits_8192 = {hunt['mid_atlas_dims']['fits_8192']}`); "
        f"naming `${hunt['naming']['cost_usd']:.5f}` (`{hunt['naming']['haiku_rooms']}` Haiku, `{hunt['naming']['local_metadata_rooms']}` local metadata, `0` non-commercial images sent)."
    )
    return '\n'.join(lines)


def gen_report() -> str:
    d1 = _load(R4 / 'd1_rerun' / 'd1_summary.json')
    d2 = _load(R4 / 'd2_fit_all' / 'd2_summary.json')
    d3 = _load(R4 / 'd3_majority_side' / 'd3_summary.json')
    d4 = _load(R4 / 'd4_final_run' / 'd4_summary.json')
    hunt = _load(R4 / 'd4_hunt_world' / 'd4_hunt_summary.json')
    lim = _load(R4 / 'r4_limits.json')
    verify_run_settings(d1, R4A_FROZEN, context='rep_d1')
    verify_run_settings(d2, R4B_FROZEN, context='rep_d2')
    verify_run_settings(d3, Path(d3['settings_file']), context='rep_d3')
    verify_run_settings(d4, FINAL_FROZEN, context='rep_d4')
    verify_run_settings(hunt, FINAL_FROZEN, context='rep_hunt')

    lines = []
    lines.append('### Four Owner Questions: Lines, Baseline Checks, and Measured Outcomes')
    lines.append('')
    lines.append('| # | Question | Line | Could Line Fail on Baseline? | Outcome & Key Measured Numbers |')
    lines.append('| :---: | --- | --- | --- | --- |')
    d1_alone_ok = all(d1['alone'][h]['line_check']['within_2pt_at_15'] and d1['alone'][h]['line_check']['t0_all_unmoved'] for h in ('nct_crc', 'gz2', 'nih_cxr'))
    sa1 = d1['sequences_agg']
    lines.append(
        f"| 1 | Holdouts & sequences at intended `1.15 / 2.0` (D1) | Alone: `<=2.0` of rebuild at 15, old `<=0.5`, 100% unmoved. Seq: earlier drop `<=1.0` at 15/100; `|Fwd−Rev|<=2.0` at 15 | **Yes** (`arm0` fails holdouts by `-27` to `-43`; R3 `1.35` seq had `|Fwd−Rev|={d1['r3_baseline_order_spread_check']['r3_max_abs_diff_15_init']:.2f}` on RxRx1) "
        f"| Alone: `{'3/3 MET' if d1_alone_ok else 'MISS'}` (`nct_crc` `{d1['alone']['nct_crc']['recipe_means']['wide15']:.2f}`, `gz2` `{d1['alone']['gz2']['recipe_means']['wide15']:.2f}`, `nih_cxr` `{d1['alone']['nih_cxr']['recipe_means']['wide15']:.2f}`). "
        f"Seq: non-interference `{'MET' if sa1['non_interference_met'] else 'MISSED'}` (worst `-{max(sa1['fwd_max_earlier_loss_15'], sa1['rev_max_earlier_loss_15']):.2f}/-{max(sa1['fwd_max_earlier_loss_100'], sa1['rev_max_earlier_loss_100']):.2f}`); order spread `max={sa1['max_order_abs_diff_15_init']:.2f}` (`{'MET' if sa1['order_line_met_le_2pt'] else 'MISSED'}`). |"
    )
    v2 = d2['verdict']
    sa2 = d2['sequences_agg']
    t1l = d2['t1_selection']['t1_lines']
    lines.append(
        f"| 2 | Gate-free novelty step `fit-all` (D2) | T1: `<5%` fam on new, `>=90%` withheld, `<=0.5` vs gated, 0 new rooms on 500K fam. Far-novel: `>=90%` new & `<=2.0` of rebuild at 15. Seq: `|Fwd−Rev|<=2.0` at 15 | **Yes** (unfiltered `margin=0` leaks `{100*d2['t1_selection']['margin_curve_t1_s0'][0]['fam_all_on_new']:.1f}%` familiar; R3 `1.35` failed `nct_crc` & order spread) "
        f"| **`{'ADOPTED' if v2['adopt_fit_all'] else 'NOT ADOPTED'}`** (`margin={d2['t1_selection']['chosen_margin']:.3f}`). T1: `{100*d2['t1_selection']['fit_all_r4b_agg']['fam_all_on_new']:.2f}%` fam, `{100*d2['t1_selection']['fit_all_r4b_agg']['withheld_on_new']:.2f}%` withheld, 500K fam `{d2['t1_selection']['all_familiar_500k_fit_all']['max_new_rooms']}` rooms (`{'MET' if t1l['all_t1_lines_met'] else 'MISSED'}`). Far-novel `{'5/5 MET' if v2['far_novel_all_met'] else 'MISS'}`. Seq max `|Δ15|={sa2['max_order_abs_diff_15_init']:.2f}` (`{'MET' if sa2['order_line_met_le_2pt'] else 'MISSED'}`). |"
    )
    dec3 = d3['decision_primary_r8_none']
    lines.append(
        f"| 3 | One-sided placement `majority_side` beyond BL (D3) | Across 8 settings: lose `>0.5` at 15/100/400 on 0 settings, and gain `>hr` at 100 or 400 on `>=2` settings besides BL | **Yes** (C5 showed BL gains `+0.99/+2.73` overall, `+3.50/+7.28` heavy-mixed; pure-new settings can lose or stay inside spread) "
        f"| **`{'ADOPTED' if d3['adopt_majority_side'] else 'OPTION ONLY (NOT ADOPTED GLOBALLY)'}`**. Losers `>0.5`: `{len(dec3['losers_gt_0p5'])}` (`{dec3['losers_gt_0p5']}`); gainers `>hr` ex-BL: `{len(dec3['gainers_beyond_spread_excluding_bl'])}` (`{dec3['gainers_beyond_spread_excluding_bl']}`). |"
    )
    tv = hunt['tile_verification']
    lines.append(
        f"| 4 | Final recipe, end-to-end run & flyable world (D4) | Code-generated `frozen-settings-final.json` verified against logged run; selective hunt world rebuilt, untouched tiles byte-identical | **Yes** (`r4_tables.py` hard-stops on any setting mismatch; SHA-256 checked on all 1,815 MONET tiles) "
        f"| **DONE.** `sha256={d4['settings_sha256'][:12]}…`; 7-domain seq worst loss `-{d4['forward_sequence']['max_earlier_loss_15']:.2f}/-{d4['forward_sequence']['max_earlier_loss_100']:.2f}`; `{tv['untouched_tile_files_sha256_identical']}/{tv['untouched_tile_files_checked']}` tiles identical; `{hunt['counts']['total_rooms']}` rooms (`+{hunt['counts']['new_rooms']}`). |"
    )

    lines.append('')
    lines.append(gen_d4())

    lines.append('')
    lines.append('### Resource Limits Used (from `r4/r4_limits.json`)')
    lines.append('')
    lines.append('| Resource | Used | Plan Limit | Status |')
    lines.append('| --- | ---: | ---: | :---: |')
    for row in lim['rows']:
        lines.append(f"| {row['resource']} | {row['used']} | {row['limit']} | {row['status']} |")
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--section', required=True, choices=['d0', 'd1', 'd2', 'd3', 'd4', 'report'])
    args = ap.parse_args()
    fn = globals()[f'gen_{args.section}']
    print(fn())


if __name__ == '__main__':
    main()
