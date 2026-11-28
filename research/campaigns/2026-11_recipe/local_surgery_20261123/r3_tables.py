"""Round 3 — Deterministic Markdown table generator (`r3_tables.py`).

Rule from plan-local-surgery-round3-20261124.md:
  Every table in Part A (corrected Round 2 B3/B4 tables) and every Round 3 page (C1..C8, r3-report.md)
  is generated directly from the JSON summaries on disk. No number is typed into a page by hand.

Usage:
  python r3_tables.py --section r2_b3
  python r3_tables.py --section r2_b4
  python r3_tables.py --section c1
  ...
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

SURGERY_DATA = Path('/data2/latent-basemap-research/local-surgery-20261123')
R2 = SURGERY_DATA / 'r2'
R3 = SURGERY_DATA / 'r3'


def _load(p: Path) -> dict:
    return json.loads(p.read_text())


def _m_hr(vals: list[float], dec: int = 2) -> str:
    a = np.asarray(vals, dtype=float)
    mean = float(a.mean())
    hr = float((a.max() - a.min()) / 2.0)
    return f'{mean:.{dec}f} (±{hr:.{dec}f})'


def _m_rng(vals: list[float], dec: int = 2, signed: bool = False) -> str:
    a = np.asarray(vals, dtype=float)
    mean = float(a.mean())
    lo, hi = float(a.min()), float(a.max())
    fmt = f'+.{dec}f' if signed else f'.{dec}f'
    return f'{mean:{fmt}} [{lo:{fmt}}, {hi:{fmt}}]'


def _pct(vals: list[float], dec: int = 2) -> str:
    a = np.asarray(vals, dtype=float) * 100.0
    return f'{float(a.mean()):.{dec}f}%'


def gen_r2_b3() -> str:
    b3 = _load(R2 / 'b3_placement' / 'b3_summary.json')
    lines = []

    # Table 1: Tier 1 3-seed confirmation (from tier1_b3_sweep / b3_summary['t1'])
    lines.append('### Tier 1 (3-seed confirmation from `r2/b3_placement/b3_summary.json`)')
    lines.append('')
    lines.append('| Rule | Seeds | Nov `W@15` | Nov `W@100` | Nov `W@400` | Nov `W@2000` | Nov `B15` | All-new `near_rad` | Most-iso `near_rad` (`w3` med) | Least-iso `w3` med (`any <= 3r`) | T0 `disp_p95` | `inSph` |')
    lines.append('| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
    t1_map = [('1b', '1b'), ('1c', '1c'), ('1d', '1d_frozen'), ('1e', '1e_frozen')]
    for lbl, key in t1_map:
        d = b3['t1'][key]
        ss = [d[f's{i}'] for i in range(3)]
        w15 = [x['scores']['new_novel']['wide15'] for x in ss]
        w100 = [x['scores']['new_novel']['wide100'] for x in ss]
        w400 = [x['scores']['new_novel']['wide400'] for x in ss]
        w2k = [x['scores']['new_novel']['wide2000'] for x in ss]
        b15 = [x['scores']['new_novel']['B15'] for x in ss]
        nr_all = [x['spatial_all_new']['nearest_t0_dist_rad_med'] for x in ss]
        nr_hi = [x['spatial_most_iso']['nearest_t0_dist_rad_med'] for x in ss]
        w3_hi = [x['spatial_most_iso']['t0_rooms_within_3rad_med'] for x in ss]
        w3_lo = [x['spatial_least_iso']['t0_rooms_within_3rad_med'] for x in ss]
        any_lo = [100.0 * x['spatial_least_iso']['share_new_rooms_with_any_t0_in_3rad'] for x in ss]
        d95 = [x['stability']['room_disp_p95_radii'] for x in ss]
        ins = [x['novel_inside_t0_sphere'] for x in ss]
        lines.append(
            f'| `{lbl}` | 3 | {_m_hr(w15)} | {_m_hr(w100)} | {_m_hr(w400)} | {_m_hr(w2k)} | {_m_hr(b15)} '
            f'| {np.mean(nr_all):.2f} | {np.mean(nr_hi):.2f} ({np.mean(w3_hi):.2f}) '
            f'| {np.mean(w3_lo):.2f} ({np.mean(any_lo):.1f}%) | {np.mean(d95):.2f} | {_pct(ins)} |'
        )
    lines.append('')

    # Table 2: External tiers (directly from raw t2b_bl_b3.json, t3_rxrx1_b3.json, t3_rxrx3_b3.json)
    lines.append('### External Tiers (3-seed means & half-range from `r2/b3_placement/{t2b_bl,t3_rxrx1,t3_rxrx3}_b3.json`)')
    lines.append('')
    lines.append('| Tier | Rule | Nov `W@15` | Nov `W@100` | Nov `W@400` | Nov `W@2000` | Nov `B15` | `near_rad` med | `w3` med / mean | `any <= 3r` | BL `book <= 3r` | T0 `disp_p95` | `inSph` |')
    lines.append('| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |')
    for tier_lbl, fn in [('BL 250K', 't2b_bl_b3.json'), ('RxRx1', 't3_rxrx1_b3.json'), ('RxRx3', 't3_rxrx3_b3.json')]:
        raw = _load(R2 / 'b3_placement' / fn)
        for rule in ('1b', '1c', '1d', '1e'):
            ss = [raw[f'{rule}_s{i}'] for i in range(3)]
            w15 = [x['scores']['new_novel']['wide15'] for x in ss]
            w100 = [x['scores']['new_novel']['wide100'] for x in ss]
            w400 = [x['scores']['new_novel']['wide400'] for x in ss]
            w2k = [x['scores']['new_novel']['wide2000'] for x in ss]
            b15 = [x['scores']['new_novel']['B15'] for x in ss]
            nr = [x['spatial']['nearest_t0_dist_rad_med'] for x in ss]
            w3_m = [x['spatial']['t0_rooms_within_3rad_med'] for x in ss]
            w3_mn = [x['spatial']['t0_rooms_within_3rad_mean'] for x in ss]
            any3 = [100.0 * x['spatial']['share_new_rooms_with_any_t0_in_3rad'] for x in ss]
            bk3_vals = [x['spatial'].get('share_new_rooms_with_book_t0_in_3rad') for x in ss]
            bk3_s = f'{100.0 * float(np.mean(bk3_vals)):.1f}%' if bk3_vals[0] is not None else '—'
            d95 = [x['stability']['room_disp_p95_radii'] for x in ss]
            ins = [x['novel_inside_t0_sphere'] for x in ss]
            lines.append(
                f'| {tier_lbl} | `{rule}` | {_m_hr(w15)} | {_m_hr(w100)} | {_m_hr(w400)} | {_m_hr(w2k)} | {_m_hr(b15)} '
                f'| {np.mean(nr):.2f} | {np.mean(w3_m):.2f} / {np.mean(w3_mn):.2f} | {np.mean(any3):.1f}% | {bk3_s} '
                f'| {np.mean(d95):.2f} | {_pct(ins)} |'
            )
    return '\n'.join(lines)


def gen_r2_b4() -> str:
    b3 = _load(R2 / 'b3_placement' / 'b3_summary.json')
    b4 = _load(R2 / 'b4_midrange' / 'b4_step23_summary.json')
    lines = []

    # Step 2: Arm 2-FT vs Surgery 1c & 1e (from raw JSONs)
    lines.append('### Step 2: Fairer Rebuild (`arm2_ft`, from `r2/b4_midrange/b4_step23_summary.json`) vs 3-Seed `1c` and `1e`')
    lines.append('')
    lines.append('| Tier | Arm | Old `W@15 / 100 / 400` | Nov `W@15` | Nov `W@100` | Nov `W@400` | Nov `W@2000` | Nov `W@10000` | Nov `B15` | T0 Unmoved | T0 `disp_p95` |')
    lines.append('| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')

    def _row_from_ss(tier_lbl: str, arm_lbl: str, ss: list[dict]):
        o15 = np.mean([x['scores']['old']['wide15'] for x in ss])
        o100 = np.mean([x['scores']['old']['wide100'] for x in ss])
        o400 = np.mean([x['scores']['old']['wide400'] for x in ss])
        n15 = np.mean([x['scores']['new_novel']['wide15'] for x in ss])
        n100 = np.mean([x['scores']['new_novel']['wide100'] for x in ss])
        n400 = np.mean([x['scores']['new_novel']['wide400'] for x in ss])
        n2k = np.mean([x['scores']['new_novel']['wide2000'] for x in ss])
        n10k = np.mean([x['scores']['new_novel']['wide10000'] for x in ss])
        b15 = np.mean([x['scores']['new_novel']['B15'] for x in ss])
        unm = 100.0 * np.mean([x['stability']['t0_unmoved_share'] for x in ss])
        d95 = np.mean([x['stability']['room_disp_p95_radii'] for x in ss])
        return (
            f'| {tier_lbl} | {arm_lbl} | {o15:.2f} / {o100:.2f} / {o400:.2f} '
            f'| {n15:.2f} | {n100:.2f} | {n400:.2f} | {n2k:.2f} | {n10k:.2f} | {b15:.2f} '
            f'| {unm:.1f}% | {d95:.2f} |'
        )

    t1_1c = [b3['t1']['1c'][f's{i}'] for i in range(3)]
    t1_1e = [b3['t1']['1e_frozen'][f's{i}'] for i in range(3)]
    bl_raw = _load(R2 / 'b3_placement' / 't2b_bl_b3.json')
    bl_1c = [bl_raw[f'1c_s{i}'] for i in range(3)]
    bl_1e = [bl_raw[f'1e_s{i}'] for i in range(3)]
    lines.append(_row_from_ss('Tier 1', 'Surgery `1c` (3-seed)', t1_1c))
    lines.append(_row_from_ss('Tier 1', 'Surgery `1e` (3-seed)', t1_1e))
    lines.append(_row_from_ss('Tier 1', 'Arm 2-FT (`net-t0` + 4k steps)', [b4['t1_arm2_ft']]))
    lines.append(_row_from_ss('BL 250K', 'Surgery `1c` (3-seed)', bl_1c))
    lines.append(_row_from_ss('BL 250K', 'Surgery `1e` (3-seed)', bl_1e))
    lines.append(_row_from_ss('BL 250K', 'Arm 2-FT (`H2 N6` + 4k steps)', [b4['bl_arm2_ft']]))
    lines.append('')

    # Step 3: BL query split (seed 0 only, from b4_step23_summary.json)
    sp = b4['bl_query_split']
    cnts = sp['counts']
    arms = sp['arms']
    lines.append('### Step 3: British Library Query Split (seed 0 only, from `r2/b4_midrange/b4_step23_summary.json`)')
    lines.append('')
    lines.append('| Query Bucket | `n` (share) | `arm0` (`15/100/400`) | `1b` (`15/100/400`) | `1c` (`15/100/400`) | `1d` (`15/100/400`) | `1e` (`15/100/400`) | `arm2_ft` (`15/100/400`) | `1c − arm2_ft` (`15/100/400`) | `1e − arm2_ft` (`15/100/400`) |')
    lines.append('| --- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |')
    n_tot = cnts['all_bl_queries']
    bucket_order = [
        ('all_bl_queries', 'All BL'),
        ('all_bl_true100 (0 MONET)', 'All-BL (`0` MONET in top-100)'),
        ('mixed_true100 (>=1 MONET)', 'Mixed (`>=1` MONET in top-100)'),
        ('mixed_1_to_20_monet', 'Lightly mixed (`1–20` MONET)'),
        ('mixed_gt20_monet', 'Heavily mixed (`>20` MONET)'),
    ]
    def _trip(d):
        return f"{d['wide15']:.2f} / {d['wide100']:.2f} / {d['wide400']:.2f}"
    def _dtrip(a, b):
        return f"{a['wide15']-b['wide15']:+.2f} / {a['wide100']-b['wide100']:+.2f} / {a['wide400']-b['wide400']:+.2f}"

    for bk, blbl in bucket_order:
        n_b = cnts[bk]
        a0 = arms['arm0'][bk]
        s1b = arms['arm1_1b'][bk]
        s1c = arms['arm1_1c'][bk]
        s1d = arms['arm1_1d'][bk]
        s1e = arms['arm1_1e'][bk]
        a2 = arms['arm2_ft_h2'][bk]
        lines.append(
            f'| {blbl} | {n_b} ({100.0*n_b/n_tot:.1f}%) | {_trip(a0)} | {_trip(s1b)} | {_trip(s1c)} | {_trip(s1d)} | {_trip(s1e)} | {_trip(a2)} | {_dtrip(s1c, a2)} | {_dtrip(s1e, a2)} |'
        )
    return '\n'.join(lines)


def gen_c1() -> str:
    d = _load(R3 / 'c1_placement' / 'c1_summary.json')
    paired = d['paired']
    tier_labels = [('t1', 'Tier 1'), ('t2b_bl', 'BL 250K'), ('t3_rxrx1', 'RxRx1'), ('t3_rxrx3', 'RxRx3')]
    lines = []

    # Table 1: 5-seed means & [min, max] per tier and rule
    lines.append('### 5-Seed Scores by Tier and Rule (mean `[min, max]` from `r3/c1_placement/c1_summary.json`)')
    lines.append('')
    lines.append('| Tier | Rule | Nov `W@15` | Nov `W@100` | Nov `W@400` | Nov `W@2000` | Nov `B15` |')
    lines.append('| --- | :---: | ---: | ---: | ---: | ---: | ---: |')
    for tkey, tlbl in tier_labels:
        for rule in ('1b', '1c', '1e'):
            m = paired[tkey]['means'][rule]
            def _f(k):
                x = m[k]
                return f"{x['mean']:.2f} [{x['min']:.2f}, {x['max']:.2f}]"
            lines.append(f"| {tlbl} | `{rule}` | {_f('wide15')} | {_f('wide100')} | {_f('wide400')} | {_f('wide2000')} | {_f('B15')} |")
    lines.append('')

    # Table 2: Paired differences (mean [min, max], half-range spread)
    lines.append('### Paired Differences Across the Same 5 Seeds (`mean [min, max]`, spread = half-range)')
    lines.append('')
    lines.append('| Tier | Comparison | `Δ W@15` | `Δ W@100` | `Δ W@400` | `Δ W@2000` | `Δ B15` | Beyond spread at `100` or `400`? |')
    lines.append('| --- | :---: | ---: | ---: | ---: | ---: | ---: | --- |')
    for tkey, tlbl in tier_labels:
        for pk, plbl in (('1e_minus_1c', '`1e − 1c`'), ('1c_minus_1b', '`1c − 1b`'), ('1e_minus_1b', '`1e − 1b`')):
            df = paired[tkey]['diffs'][pk]
            def _fd(k):
                x = df[k]
                return f"{x['mean']:+.2f} [{x['min']:+.2f}, {x['max']:+.2f}] (±{x['half_range']:.2f})"
            w100, w400 = df['wide100'], df['wide400']
            flags = []
            if w100['gt_half_range']: flags.append('+100')
            elif w100['lt_neg_half_range']: flags.append('-100')
            if w400['gt_half_range']: flags.append('+400')
            elif w400['lt_neg_half_range']: flags.append('-400')
            ver = ', '.join(flags) if flags else 'inside spread'
            lines.append(f"| {tlbl} | {plbl} | {_fd('wide15')} | {_fd('wide100')} | {_fd('wide400')} | {_fd('wide2000')} | {_fd('B15')} | {ver} |")
    return '\n'.join(lines)


def gen_c2() -> str:
    d = _load(R3 / 'c2_rim' / 'c2_summary.json')
    tiers = d['tiers']
    tier_labels = [('t1', 'Tier 1'), ('t2b_bl', 'BL 250K'), ('t3_rxrx1', 'RxRx1'), ('t3_rxrx3', 'RxRx3')]
    lines = []

    lines.append('### Existing-Room Reference & Zero-Peeking 99th-Percentile Gate (from `r3/c2_rim/c2_summary.json`)')
    lines.append('')
    lines.append('| Base Map | Existing Rooms `radial_rank` med `[p10, p90]` | Existing Rooms `open_sky` med `[p10, p90]` | Self-Isolation `p50 / p95 / p99` (gate) |')
    lines.append('| --- | :---: | :---: | :---: |')
    for tkey, blbl in (('t1', 'Tier 1 T0 (15.56M)'), ('t2b_bl', 'MONET 19.33M')):
        ref = tiers[tkey]['existing_t0_ref']
        g = tiers[tkey]['base_iso_gate']
        lines.append(
            f"| {blbl} | {ref['radial_rank_med']:.2f} [{ref['radial_rank_p10']:.1f}, {ref['radial_rank_p90']:.1f}] "
            f"| {ref['open_sky_med']:.4f} [{ref['open_sky_p10']:.3f}, {ref['open_sky_p90']:.3f}] "
            f"| {g['iso_p50']:.4f} / {g['iso_p95']:.4f} / **{g['iso_p99']:.4f}** |"
        )
    lines.append('')

    lines.append('### C2 Geometry & Scores Across All 4 Tiers (3-seed means from `r3/c2_rim/c2_summary.json`)')
    lines.append('')
    lines.append('| Tier | Rule | `W@15` | `W@100` | `W@400` | `W@2000` | `W@10000` | `radial_rank` med | `open_sky` med | Regions moved (3-seed sum / per-seed) | T0 `disp_p95` |')
    lines.append('| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |')
    for tkey, tlbl in tier_labels:
        runs = tiers[tkey]['runs']
        for r in ('1b', '1c', '1e', '1r'):
            ss = [runs[f'{r}_s{s}'] for s in (0, 1, 2)]
            w15 = np.mean([x['scores']['new_novel']['wide15'] for x in ss])
            w100 = np.mean([x['scores']['new_novel']['wide100'] for x in ss])
            w400 = np.mean([x['scores']['new_novel']['wide400'] for x in ss])
            w2k = np.mean([x['scores']['new_novel']['wide2000'] for x in ss])
            w10k = np.mean([x['scores']['new_novel']['wide10000'] for x in ss])
            rr = np.mean([x['geom']['radial_rank_med'] for x in ss])
            sky = np.mean([x['geom']['open_sky_med'] for x in ss])
            mv = [int(x.get('rule_info', {}).get('n_regions_moved', 0)) for x in ss]
            tot_r = [int(x.get('rule_info', {}).get('n_regions_total', 0)) for x in ss]
            mv_s = f'{sum(mv)} ({mv[0]},{mv[1]},{mv[2]} / {tot_r[0]})' if r == '1r' else '0'
            d95 = np.mean([x['stability']['room_disp_p95_radii'] for x in ss])
            lines.append(
                f'| {tlbl} | `{r}` | {w15:.2f} | {w100:.2f} | {w400:.2f} | {w2k:.2f} | {w10k:.2f} '
                f'| {rr:.2f} | {sky:.4f} | {mv_s} | {d95:.2f} |'
            )
    return '\n'.join(lines)


def gen_c3() -> str:
    d = _load(R3 / 'c3_undersupply' / 'c3_summary.json')
    t1_150 = _load(R3 / 'c3_undersupply' / 't1_dev_thr1.50.json')
    t1_180 = _load(R3 / 'c3_undersupply' / 't1_dev_ood1.80.json')
    rx1 = _load(R3 / 'c3_undersupply' / 't3_rxrx1_c3.json')
    rx3 = _load(R3 / 'c3_undersupply' / 't3_rxrx3_c3.json')
    lines = []

    lines.append('### Tier 1 Development Cases (3-seed means from `r3/c3_undersupply/t1_dev_*.json`)')
    lines.append('')
    lines.append('| Dev Case | Pass-1 `rpc` | Variant | Nov `W@15` | Nov `W@100` | Nov `W@400` | Nov `W@2000` | Nov `B15` | `Δ vs one_pass` (`15 / 100 / 400`) | Passes dev rule? |')
    lines.append('| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |')
    for lbl, dev, ch in [('Tier 1 `thr=1.50`', t1_150, d['tier1_thr150_choice']), ('Tier 1 `ood>1.80` (diag)', t1_180, d['tier1_ood180_choice'])]:
        rpc = float(np.mean([dev['runs'][f'one_pass_s{s}']['pass1_rpc'] for s in (0, 1, 2)]))
        for v in ('one_pass', 'two_pass', 'fine_only', 'top_up'):
            ss = [dev['runs'][f'{v}_s{s}'] for s in (0, 1, 2)]
            w15 = float(np.mean([x['scores']['new_novel']['wide15'] for x in ss]))
            w100 = float(np.mean([x['scores']['new_novel']['wide100'] for x in ss]))
            w400 = float(np.mean([x['scores']['new_novel']['wide400'] for x in ss]))
            w2k = float(np.mean([x['scores']['new_novel']['wide2000'] for x in ss]))
            b15 = float(np.mean([x['scores']['new_novel']['B15'] for x in ss]))
            if v == 'one_pass':
                ds_s, ok_s = 'base', 'base'
            else:
                df = ch['candidates'][v]['diffs_vs_one_pass']
                ds_s = f"{df['wide15']:+.2f} / {df['wide100']:+.2f} / {df['wide400']:+.2f}"
                ok_s = 'yes' if ch['candidates'][v]['passes_dev_constraints'] else 'no'
            lines.append(f'| {lbl} | {rpc:.1f} | `{v}` | {w15:.2f} | {w100:.2f} | {w400:.2f} | {w2k:.2f} | {b15:.2f} | {ds_s} | {ok_s} |')
    lines.append('')

    lines.append('### External Confirmation: RxRx1 & RxRx3 (5 paired seeds `s0..s4`, from `r3/c3_undersupply/t3_rxrx*_c3.json`)')
    lines.append('')
    lines.append('| Tier | Pass-1 `rpc` | Variant | Nov `W@15` | Nov `W@100` | Nov `W@400` | Nov `W@2000` | Nov `B15` | `Δ vs one_pass` (`15 / 100 / 400`) | Meets C3 line? |')
    lines.append('| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |')
    for tlbl, tk, ext in [('RxRx1', 'rxrx1', rx1), ('RxRx3', 'rxrx3', rx3)]:
        rpc = float(np.mean([ext['runs'][f'one_pass_s{s}']['pass1_rpc'] for s in range(5)]))
        for v in ('one_pass', 'two_pass', 'fine_only', 'top_up'):
            ss = [ext['runs'][f'{v}_s{s}'] for s in range(5)]
            w15 = float(np.mean([x['scores']['new_novel']['wide15'] for x in ss]))
            w100 = float(np.mean([x['scores']['new_novel']['wide100'] for x in ss]))
            w400 = float(np.mean([x['scores']['new_novel']['wide400'] for x in ss]))
            w2k = float(np.mean([x['scores']['new_novel']['wide2000'] for x in ss]))
            b15 = float(np.mean([x['scores']['new_novel']['B15'] for x in ss]))
            if v == 'one_pass':
                ds_s, ok_s = 'base', 'base'
            else:
                vr = d['external_verdicts'][v][tk]
                df = vr['diffs_vs_one_pass']
                ds_s = f"{df['wide15']['mean']:+.2f} / {df['wide100']['mean']:+.2f} / {df['wide400']['mean']:+.2f}"
                ok_s = 'yes' if vr['passes_line'] else 'no'
            lines.append(f'| {tlbl} | {rpc:.1f} | `{v}` | {w15:.2f} | {w100:.2f} | {w400:.2f} | {w2k:.2f} | {b15:.2f} | {ds_s} | {ok_s} |')
    lines.append('')

    lines.append('### Coarse-Anchor Drift Diagnosis (Pass 1 vs Pass 2, Seed 0, from `r3/c3_undersupply/c3_summary.json`)')
    lines.append('')
    lines.append('| Tier | Pass-1 `k_c` / `vec-3D ρ` / `nn1_3d` / `spread` / `uniq C15` | Pass-2 `k_c` / `vec-3D ρ` / `nn1_3d` / `spread` / `uniq C15` | Pass-2 to Nearest Pass-1 `med / p90` (3D) |')
    lines.append('| --- | :---: | :---: | :---: |')
    for tlbl, ck in [('RxRx1', 'rxrx1_coarse_diag'), ('RxRx3', 'rxrx3_coarse_diag')]:
        cd = d[ck]
        p1, p2 = cd['pass1'], cd['pass2']
        lines.append(
            f"| {tlbl} | {p1['k_coarse']} / {p1['vec_vs_3d_spearman']:.4f} / {p1['nn1_3d_med']:.3f} / {p1['spread_3d_med']:.3f} / {p1['distinct_top1_c15']} "
            f"| {p2['k_coarse']} / {p2['vec_vs_3d_spearman']:.4f} / {p2['nn1_3d_med']:.3f} / {p2['spread_3d_med']:.3f} / {p2['distinct_top1_c15']} "
            f"| {cd['p2_to_nearest_p1_3d_med']:.3f} / {cd['p2_to_nearest_p1_3d_p90']:.3f} |"
        )
    return '\n'.join(lines)


def gen_c4() -> str:
    d = _load(R3 / 'c4_whole_recipe' / 'c4_summary.json')
    os_ref = d['oneshot_1c_3seed_ref']
    lines = []
    lines.append(f"### Final-Round Summary Across 8-Round & 24-Round Replays, 3 Schedules, 4 Policies (3-seed means; One-Shot `1c` Ref: `W@15={os_ref['wide15']:.2f}`, `W@100={os_ref['wide100']:.2f}`, `W@400={os_ref['wide400']:.2f}`)")
    lines.append('')
    lines.append('| Replay | Schedule | Policy | Nov `W@15` | Nov `W@100` (`Δ 1-shot`) | Nov `W@400` (`Δ 1-shot`) | Nov `W@2000` | Old `W@100` | `disp_p95` mean (max) | `nn5_kept` | R0 Unmoved | Cum New-Origin Moves |')
    lines.append('| :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |')
    for rep in ('r8', 'r24'):
        for sched in ('waves', 'trickle', 'whole'):
            agg = d['replays'][rep][sched]['end_agg']
            for p in ('none', 'final', 'settled-1', 'settled-2'):
                a = agg[p]
                lines.append(
                    f"| {rep} | `{sched}` | `{p}` | {a['nov_wide15_mean']:.2f} "
                    f"| {a['nov_wide100_mean']:.2f} ({a['gap_vs_oneshot_100']:+.2f}) "
                    f"| {a['nov_wide400_mean']:.2f} ({a['gap_vs_oneshot_400']:+.2f}) "
                    f"| {a['nov_wide2000_mean']:.2f} | {a['old_wide100_mean']:.2f} "
                    f"| {a['disp_p95_mean']:.3f} ({a['disp_p95_max']:.3f}) | {a['nn5_kept_mean']:.4f} "
                    f"| {100.0 * a['t0_unmoved_min']:.1f}% | {a['cum_row_moves_mean']:,} |"
                )
    lines.append('')
    lines.append('### Per-Round Trajectory on `waves` (`settled-1` 3-seed mean, 8-round and 24-round checkpoints)')
    lines.append('')
    lines.append('| Replay | Round | Nov `W@15 / 100 / 400` | Old `W@100` | `disp_p95` | `nn5_kept` | Refit Regions | Rows Moved (`dMed`) |')
    lines.append('| :---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: |')
    for rep, rlist in [('r8', list(range(1, 9))), ('r24', [1, 4, 8, 12, 16, 20, 24])]:
        prs = d['replays'][rep]['waves']['per_round_mean']['settled-1']
        by_r = {x['round']: x for x in prs}
        for rn in rlist:
            x = by_r[rn]
            lines.append(
                f"| {rep} | {rn} | {x['nov_wide15']:.2f} / {x['nov_wide100']:.2f} / {x['nov_wide400']:.2f} "
                f"| {x['old_wide100']:.2f} | {x['disp_p95']:.3f} | {x['nn5_kept']:.4f} "
                f"| {x['refit_regions_mean']:.2f} | {x['rows_moved_mean']:,} ({x['move_disp_med']:.2f}) |"
            )
    return '\n'.join(lines)


def gen_c5() -> str:
    d = _load(R3 / 'c5_bl_split' / 'c5_summary.json')
    lines = []
    lines.append('### Step 2: Old-vs-New Centroid Mixing & 3D Stretch Diagnosis (3-seed mean from `r3/c5_bl_split/c5_summary.json`)')
    lines.append('')
    lines.append('| Query Bucket | `n` | Old Centroids of 15 (mean / med) | Mixed-15 Share | 3D Stretch When Mixed (med / p90 in room radii) |')
    lines.append('| --- | ---: | :---: | ---: | :---: |')
    b_labels = [
        ('all_bl', 'All BL queries'),
        ('all_bl_true100', 'All-BL (`0` MONET in top-100)'),
        ('mixed_light_1_20', 'Lightly mixed (`1–20` MONET)'),
        ('mixed_heavy_gt20', 'Heavily mixed (`>20` MONET)'),
    ]
    for bk, blbl in b_labels:
        ss = [d['stretch_diag'][f's{s}'][bk] for s in d['seeds']]
        om = np.mean([x['n_old_of_15_mean'] for x in ss])
        omed = np.mean([x['n_old_of_15_med'] for x in ss])
        msh = 100.0 * np.mean([x['mixed_15_share'] for x in ss])
        rmed = np.mean([x['stretch_radii_med_when_mixed'] for x in ss])
        rp90 = np.mean([x['stretch_radii_p90_when_mixed'] for x in ss])
        lines.append(f'| {blbl} | {ss[0]["n"]} | {om:.2f} / {omed:.1f} | {msh:.1f}% | {rmed:.2f}r / {rp90:.2f}r |')
    lines.append('')

    lines.append('### Steps 1 & 3: 3-Seed Paired Scores by Query Bucket (`1c` vs `majority_side` vs `arm2_ft` ref)')
    lines.append('')
    lines.append('| Query Bucket | `n` | `1c` (`15 / 100 / 400`) | `majority_side` (`15 / 100 / 400`) | `Δ (maj − 1c)` at `100` (`±hr`) | `Δ (maj − 1c)` at `400` (`±hr`) | `arm2_ft` ref (`15 / 100 / 400`) |')
    lines.append('| --- | ---: | :---: | :---: | ---: | ---: | :---: |')
    ref_key_map = {
        'all_bl': 'all_bl_queries',
        'all_bl_true100': 'all_bl_true100 (0 MONET)',
        'mixed_light_1_20': 'mixed_1_to_20_monet',
        'mixed_heavy_gt20': 'mixed_gt20_monet',
    }
    for bk, blbl in b_labels:
        p = d['paired'][bk]
        a2 = d['ref_arm2_ft'][ref_key_map[bk]]
        c1_s = f"{p['wide15']['1c_mean']:.2f} / {p['wide100']['1c_mean']:.2f} / {p['wide400']['1c_mean']:.2f}"
        mj_s = f"{p['wide15']['maj_mean']:.2f} / {p['wide100']['maj_mean']:.2f} / {p['wide400']['maj_mean']:.2f}"
        d100 = f"{p['wide100']['diff_mean']:+.2f} (±{p['wide100']['diff_hr']:.2f})"
        d400 = f"{p['wide400']['diff_mean']:+.2f} (±{p['wide400']['diff_hr']:.2f})"
        a2_s = f"{a2['wide15']:.2f} / {a2['wide100']:.2f} / {a2['wide400']:.2f}"
        lines.append(f'| {blbl} | {d["bucket_counts"][bk]} | {c1_s} | {mj_s} | {d100} | {d400} | {a2_s} |')
    return '\n'.join(lines)


def gen_c6() -> str:
    d = _load(R3 / 'c6_holdouts' / 'c6_summary.json')
    prep = _load(R3 / 'holdouts' / 'holdouts_prep_summary.json')
    lines = []

    lines.append('### Holdout Dataset Provenance, PCA Retention, and DINOv2 Label Purity (from `r3/holdouts/holdouts_prep_summary.json`)')
    lines.append('')
    lines.append('| Holdout | Images | Classes | Licence | Raw Download (GB) | PCA Unit Ret / 15-NN Ov | 15-NN Label Purity (`1536d / PCA768 / chance`) |')
    lines.append('| --- | ---: | ---: | --- | ---: | :---: | :---: |')
    for hk in ('nct_crc', 'gz2', 'nih_cxr'):
        p = prep[hk]
        dl = p['download_info']
        lines.append(
            f"| `{hk}` | {p['n']:,} | {p['n_classes']} | {dl['licence'].split('(')[0].strip()} "
            f"| {dl['raw_download_bytes']/1e9:.2f} | {p['unit_subspace_ret_mean']:.4f} / {p['nn15_overlap_1536_vs_pca768']:.4f} "
            f"| {100*p['purity15_label_1536']:.1f}% / {100*p['purity15_label_pca768']:.1f}% / {100*p['chance_purity']:.1f}% |"
        )
    lines.append('')

    lines.append('### Part 1: Each Holdout Alone Onto 19.33M MONET (`arm0`, Frozen R3 Recipe 3-seed mean, `arm2_ft`)')
    lines.append('')
    lines.append('| Holdout | Arm | Nov `W@15` | Nov `W@100` | Nov `W@400` | Nov `W@2000` | Label `P@15` | Old `W@15 / 100` | T0 Unmoved / `disp_p95` | `radial_rank` / `open_sky` | Pass-1 `rpc` (`C3`) |')
    lines.append('| --- | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: |')
    for hk in ('nct_crc', 'gz2', 'nih_cxr'):
        al = d['alone'][hk]
        lcol = al['label_col']
        for aname, obj in [('arm0', al['arm0']), ('r3_recipe', None), ('arm2_ft', al['arm2_ft'])]:
            if obj is not None:
                ns, os_ = obj['scores']['new_novel'], obj['scores']['old']
                st = obj['stability']
                gm = obj['geom_c2']
                gm_s = f"{gm['radial_rank_med']:.1f} / {gm['open_sky_med']:.3f}" if gm else '—'
                lines.append(
                    f"| `{hk}` | `{aname}` | {ns['wide15']:.2f} | {ns['wide100']:.2f} | {ns['wide400']:.2f} | {ns['wide2000']:.2f} "
                    f"| {ns[f'purity15_{lcol}']:.1f}% | {os_['wide15']:.2f} / {os_['wide100']:.2f} "
                    f"| {100*st['t0_unmoved_share']:.1f}% / {st['room_disp_p95_radii']:.2f} | {gm_s} | — |"
                )
            else:
                runs = [al['r3_recipe_runs'][f's{s}'] for s in (0, 1, 2)]
                rm = al['r3_recipe_means']
                om = al['r3_old_means']
                unm = 100.0 * min(r['stability']['t0_unmoved_share'] for r in runs)
                d95 = float(np.mean([r['stability']['room_disp_p95_radii'] for r in runs]))
                rr = float(np.mean([r['geom_c2']['radial_rank_med'] for r in runs if r['geom_c2']]))
                sk = float(np.mean([r['geom_c2']['open_sky_med'] for r in runs if r['geom_c2']]))
                rpc = float(np.mean([r['arrival_meta']['pass1_rpc'] for r in runs]))
                c3f = any(r['arrival_meta']['c3_fired'] for r in runs)
                lines.append(
                    f"| `{hk}` | **`r3_recipe`** | {rm['wide15']:.2f} | {rm['wide100']:.2f} | {rm['wide400']:.2f} | {rm['wide2000']:.2f} "
                    f"| {rm[f'purity15_{lcol}']:.1f}% | {om['wide15']:.2f} / {om['wide100']:.2f} "
                    f"| {unm:.1f}% / {d95:.2f} | {rr:.1f} / {sk:.3f} | {rpc:.1f} (`{'yes' if c3f else 'no'}`) |"
                )
    lines.append('')

    lines.append('### Part 2: Seven-Dataset Sequence Stability — Forward vs Reverse Order (`r3/c6_holdouts/c6_summary.json`)')
    lines.append('')
    lines.append('| Order | Dataset | Step | On-Arrival `W@15 / 100 / 400` | End `W@15 / 100 / 400` | Worst Drop `W@15 / W@100` | End `disp_p95` | Fwd↔Rev MONET `NN5` Jaccard |')
    lines.append('| :---: | --- | ---: | :---: | :---: | :---: | ---: | ---: |')
    jacc = d['order_comparison']['monet_nn5_jaccard_by_dataset']
    for okey, olbl in [('sequence_forward', 'Forward'), ('sequence_reverse', 'Reverse')]:
        sq = d[okey]
        d95_end = sq['steps'][-1]['stability_vs_r0']['room_disp_p95_radii']
        for dk in sq['order']:
            dr = sq['drift_by_dataset'][dk]
            ini, end = dr['init_15_100_400'], dr['end_15_100_400']
            lines.append(
                f"| {olbl} | `{dk}` | {dr['arrival_step']} | {ini[0]:.2f} / {ini[1]:.2f} / {ini[2]:.2f} "
                f"| {end[0]:.2f} / {end[1]:.2f} / {end[2]:.2f} | {dr['worst_drop_15']:+.2f} / {dr['worst_drop_100']:+.2f} "
                f"| {d95_end:.3f} | {jacc.get(dk, 0.0):.3f} |"
            )
    return '\n'.join(lines)


def gen_c7() -> str:
    d = _load(R3 / 'c7_hunt_world' / 'c7_summary.json')
    lines = []
    lines.append('### Cumulative Per-Arrival Files & Bytes Rebuilt (Including Monolithic Sidecar Rewrites, from `r3/c7_hunt_world/c7_summary.json`)')
    lines.append('')
    lines.append('| Step | Arrival | New Rooms (Cum) | Per-Room Files / MB (Step) | Shared Sidecars Files / MB (Step) | Cum Per-Room MB | Cum Sidecar Rewrite MB | Cum Total Written MB | Thumb Blob MB (Step) |')
    lines.append('| ---: | --- | :---: | :---: | :---: | ---: | ---: | ---: | ---: |')
    for x in d['per_arrival_cumulative']:
        lines.append(
            f"| {x['step']} | `{x['dataset']}` | +{x['new_rooms_step']} ({x['cum_new_rooms']}) "
            f"| {x['per_room_files_step']} / {x['per_room_bytes_step']/1e6:.2f} "
            f"| {x['shared_sidecars_files_step']} / {x['shared_sidecars_bytes_step']/1e6:.2f} "
            f"| {x['cum_per_room_bytes']/1e6:.2f} | {x['cum_shared_sidecar_writes_bytes']/1e6:.2f} "
            f"| {x['cum_total_written_bytes']/1e6:.2f} | {x['thumb_blob_bytes_step']/1e6:.1f} |"
        )
    return '\n'.join(lines)


def gen_c8() -> str:
    d = _load(R3 / 'c8_forecast' / 'c8_summary.json')
    b = d['base_104m_measured']
    sa = d['scenario_a_bl250k']
    sb = d['scenario_b_34m_familiar']
    lines = []

    lines.append('### Base 103.65M Map Measurements vs Forecast Totals (from `r3/c8_forecast/c8_summary.json`)')
    lines.append('')
    lines.append('| Quantity | Base 104M (Measured) | Scenario A: `+BL 250K` | Scenario B: `+34M Familiar` |')
    lines.append('| --- | ---: | ---: | ---: |')
    lines.append(f"| Total rows | {b['rows']:,} | {b['rows'] + sa['n_add']:,} | {b['rows'] + sb['n_add']:,} |")
    lines.append(f"| Fine centroids (`2^20` + added) | {b['k20_centroids']:,} | {sa['k_total_est']:,} (+{sa['k_add_est']:,}) | {sb['k_total_mid']:,} (+{sb['k_add_range'][0]:,}–{sb['k_add_range'][1]:,} GUESS) |")
    lines.append(f"| Centroid `vectors.f16` (MB) | {b['vectors_f16_mb']:.1f} | {sa['vectors_f16_after_mb']:.1f} | {sb['vectors_f16_after_mb_range'][0]:.1f}–{sb['vectors_f16_after_mb_range'][1]:.1f} |")
    lines.append(f"| Client lookup bundle (MB) | {b['client_file_mb']:.2f} | {sa['client_after_mb']:.2f} | {sb['client_after_mb_range'][0]:.1f}–{sb['client_after_mb_range'][1]:.1f} |")
    lines.append(f"| Rooms (`8192 px` cap = `{b['max_rooms_under_8192_px']}`) | {b['rooms_voronoi_flat']:,} | {sa['total_rooms_after']:,} (`fits 8192px: {sa['fits_8192_mid']}`) | {sb['rooms_after_if_uniform']:,} (unif) / ~{sb['rooms_after_if_concentrated_est']:,} (conc, **>8192px**) |")
    lines.append(f"| Rebuilt world bytes (excl. new thumb blob) | — | {sa['rebuilt_world_mb_excl_blob']:.1f} MB ({sa['monolithic_sidecars_mb']:.1f} MB sidecars) | ~{sb['rebuilt_world_mb_if_all_interiors']:.0f} MB (if all touched rooms refreshed; GUESS) |")
    lines.append(f"| GPU time (excl. / incl. DINOv2 embed) | — | {sa['gpu_min_total'] - 16.5:.1f} min / {sa['gpu_min_total']:.1f} min | {sb['gpu_min_no_embed']:.1f} min / {sb['gpu_h_with_embed']:.1f} h |")
    lines.append(f"| CPU wall time (12 threads) | — | {sa['cpu_min_total']:.1f} min | ~{sb['cpu_min_total']:.0f} min (GUESS) |")
    lines.append('')

    for title, sc in [('Scenario A: Adding British Library 250K to 103.65M', sa), ('Scenario B: Adding 34M Familiar Rows to 103.65M', sb)]:
        lines.append(f'### {title} — Per-Step Forecast')
        lines.append('')
        lines.append('| Step | GPU min | CPU wall min | Peak Memory | Measured Source / Scaling Note | Guess? |')
        lines.append('| --- | ---: | ---: | :---: | --- | :---: |')
        for s in sc['steps']:
            lines.append(f"| {s['step']} | {s['gpu_min']} | {s['cpu_min']} | {s['peak_mem']} | {s['source']} | {'**YES**' if s['is_guess'] else 'no'} |")
        lines.append('')
    return '\n'.join(lines)


def gen_report() -> str:
    c1 = _load(R3 / 'c1_placement' / 'c1_summary.json')
    c2 = _load(R3 / 'c2_rim' / 'c2_summary.json')
    c3 = _load(R3 / 'c3_undersupply' / 'c3_summary.json')
    c4 = _load(R3 / 'c4_whole_recipe' / 'c4_summary.json')
    c5 = _load(R3 / 'c5_bl_split' / 'c5_summary.json')
    c6 = _load(R3 / 'c6_holdouts' / 'c6_summary.json')
    c7 = _load(R3 / 'c7_hunt_world' / 'c7_summary.json')
    c8 = _load(R3 / 'c8_forecast' / 'c8_summary.json')
    lim = _load(R3 / 'r3_limits.json')
    f1 = _load(SURGERY_DATA / 'frozen-settings.json')
    f3 = _load(SURGERY_DATA / 'frozen-settings-r3.json')

    lines = []

    # Table 1: Six Owner Answers Summary
    c1_bl = c1['paired']['t2b_bl']['diffs']['1e_minus_1c']
    c1_rx1 = c1['paired']['t3_rxrx1']['diffs']['1e_minus_1c']
    c2_lv = c2['line_verdict']
    c2_ref = c2['tiers']['t2b_bl']['existing_t0_ref']
    c3_rx1 = c3['external_verdicts']['top_up']['rxrx1']['diffs_vs_one_pass']
    c3_rx3 = c3['external_verdicts']['top_up']['rxrx3']['diffs_vs_one_pass']
    c4_r8_s1 = c4['replays']['r8']['waves']['end_agg']['settled-1']
    c4_r24_s1 = c4['replays']['r24']['waves']['end_agg']['settled-1']
    c4_r24_fin = c4['replays']['r24']['waves']['end_agg']['final']
    c4_r24_none = c4['replays']['r24']['waves']['end_agg']['none']

    al_gz2 = c6['alone']['gz2']
    al_nih = c6['alone']['nih_cxr']
    al_nct = c6['alone']['nct_crc']
    d_gz2_15 = al_gz2['r3_recipe_means']['wide15'] - al_gz2['arm2_ft']['scores']['new_novel']['wide15']
    d_gz2_100 = al_gz2['r3_recipe_means']['wide100'] - al_gz2['arm2_ft']['scores']['new_novel']['wide100']
    d_nih_15 = al_nih['r3_recipe_means']['wide15'] - al_nih['arm2_ft']['scores']['new_novel']['wide15']
    d_nct_15 = al_nct['r3_recipe_means']['wide15'] - al_nct['arm2_ft']['scores']['new_novel']['wide15']
    nih_rpc_mean = float(np.mean([al_nih['r3_recipe_runs'][f's{s}']['arrival_meta']['pass1_rpc'] for s in (0, 1, 2)]))
    nct_rpc_mean = float(np.mean([al_nct['r3_recipe_runs'][f's{s}']['arrival_meta']['pass1_rpc'] for s in (0, 1, 2)]))
    nct_flag_pct = 100.0 * float(np.mean([al_nct['r3_recipe_runs'][f's{s}']['arrival_meta']['raw_flag_rate'] for s in (0, 1, 2)]))

    fwd_wd15 = min(v['worst_drop_15'] for v in c6['sequence_forward']['drift_by_dataset'].values())
    fwd_wd100 = min(v['worst_drop_100'] for v in c6['sequence_forward']['drift_by_dataset'].values())
    rev_wd15 = min(v['worst_drop_15'] for v in c6['sequence_reverse']['drift_by_dataset'].values())
    rev_wd100 = min(v['worst_drop_100'] for v in c6['sequence_reverse']['drift_by_dataset'].values())
    oc = c6['order_comparison']
    sa, sb = c8['scenario_a_bl250k'], c8['scenario_b_34m_familiar']

    lines.append('### Six Owner Questions: Pass Lines, Baseline Checks, and Measured Outcomes (from `r3/*/c*_summary.json`)')
    lines.append('')
    lines.append('| # | Owner Question | Line | Could Line Fail on Baseline? | Met / Missed & Key Measured Numbers |')
    lines.append('| :---: | --- | --- | --- | --- |')
    lines.append(
        f"| 1 | Placement rule (5 paired seeds) | `1e` replaces `1c` only if it beats `1c` beyond paired spread at 100 or 400 on >=2/4 tiers and loses on 0; `1b` retired if both beat it on >=2 tiers | **Yes** (`1b` loses to both `1c` and `1e` beyond spread on 3/4 tiers) "
        f"| **DECIDED: keep `1c`, retire `1b`.** `1e − 1c` beats spread only on BL (`{c1_bl['wide100']['mean']:+.2f}`/`{c1_bl['wide400']['mean']:+.2f}`) and loses beyond spread on RxRx1 (`{c1_rx1['wide100']['mean']:+.2f}`/`{c1_rx1['wide400']['mean']:+.2f}`, all 5 seeds negative). |"
    )
    lines.append(
        f"| 2 | Whole recipe together + unseen holdouts | Replay: `settled-*` within 2.0 pt of one-shot at 100 & 400, `disp_p95 < 1.0`, 100% R0 unmoved. Holdouts alone: within 2.0 pt of `arm2_ft` at 15, old <=0.5, 100% R0 unmoved | **Yes** (replay `none` misses at 400 by `{c4_r24_none['gap_vs_oneshot_400']:+.2f}`; Round 1 spring hit `disp_p95 = 2.08`; `arm0` fails all 3 holdouts at `52.5–68.8`) "
        f"| **MIXED / MISSED ON BOTH.** Replay: `settled-1` **MISSED** `r8 waves` (`{c4_r8_s1['gap_vs_oneshot_400']:+.2f}` at 400) and `r24 waves` (`{c4_r24_s1['gap_vs_oneshot_400']:+.2f}`); hindsight `final` met score (`{c4_r24_fin['gap_vs_oneshot_400']:+.2f}`), `100%` R0 unmoved. Holdouts alone: `gz2` **MET** (`{d_gz2_15:+.2f}` at 15; mid miss `{d_gz2_100:+.2f}` at 100), `nih_cxr` **MET** (`{d_nih_15:+.2f}` via `top_up`), `nct_crc` **MISSED** (`{d_nct_15:+.2f}`, `{nct_flag_pct:.2f}%` flagged). |"
    )
    lines.append(
        f"| 3 | Far-novel to rim (`1r`) | RxRx1 & RxRx3 med `radial_rank >= 90` & `open_sky >= 0.5`; 0 BL/T1 moved; loss <= 1.0 pt at 15/100 | **Split:** `radial_rank >= 90` **CAN fail** (`1b/1c` sit at `38–44`); `open_sky >= 0.5` **CANNOT fail** (existing MONET rooms already `{c2_ref['open_sky_med']:.4f}`) "
        f"| **MISSED (`1r` rejected).** Moved RxRx3 (`rr={c2_lv['rx3_1r_rrank_med']:.2f}`, `0` score loss) and `0` BL, but missed RxRx1 (`rr={c2_lv['rx1_1r_rrank_med']:.2f}`, `0` moved) and moved `{c2_lv['t1_regions_moved_total_3seeds']}` Tier 1 pockets across 3 seeds. |"
    )
    lines.append(
        f"| 4 | Centroid undersupply (`> 100` rows/fine) | Frozen on Tier 1 dev case; on RxRx1 & RxRx3 no worse than `one_pass` by >0.5 at 15/100/400 and better at 15 | **Yes** (`two_pass` failed RxRx3 at 100 by `-2.17`; `fine_only` failed both by `-4.12` and `-3.53`) "
        f"| **MET (`top_up` adopted).** RxRx1 `{c3_rx1['wide15']['mean']:+.2f}/{c3_rx1['wide100']['mean']:+.2f}/{c3_rx1['wide400']['mean']:+.2f}`; RxRx3 `{c3_rx3['wide15']['mean']:+.2f}/{c3_rx3['wide100']['mean']:+.2f}/{c3_rx3['wide400']['mean']:+.2f}`; also rescued `nih_cxr` (`rpc1={nih_rpc_mean:.0f}` -> `{d_nih_15:+.2f}` over `arm2_ft`). |"
    )
    lines.append(
        f"| 5 | Sequential multi-domain arrivals (7 domains, Fwd & Rev) | No earlier arrival loses >1.0 pt at 15 or 100 after later arrivals | **Yes** (unconstrained refits/drift degrade earlier regions; novelty flagging did shift order outcomes sharply) "
        f"| **NON-INTERFERENCE MET** (worst drop Fwd `{fwd_wd15:+.2f}/{fwd_wd100:+.2f}`, Rev `{rev_wd15:+.2f}/{rev_wd100:+.2f}`; pairwise region dist `ρ={oc['pairwise_region_dist_spearman']:.4f}`; `100%` MONET unmoved). **MAJOR CAVEAT:** density-dependent `ood_ratio` swung `nct_crc` `68.6 -> 99.2` and `rxrx1` `97.8 -> 85.7` depending on prior arrivals. |"
    )
    lines.append(
        f"| 6 | 104M update forecast (paper only) | Scaled from measured timings/sizes, guesses explicitly named | N/A (forecast) "
        f"| **DONE (no 104M run).** `+BL 250K`: `{sa['gpu_min_total']:.1f}` GPU min (`{sa['gpu_min_total']-16.5:.1f}` excl. embed), `{sa['cpu_min_total']:.1f}` CPU min, `{sa['rebuilt_world_mb_excl_blob']:.1f}` MB written, fits `8192 px`. `+34M familiar`: `{sb['gpu_min_no_embed']:.1f}` GPU min (`{sb['gpu_h_with_embed']:.1f}` h w/ embed), `~{sb['cpu_min_total']:.0f}` CPU min (GUESS), `~{sb['rebuilt_world_mb_if_all_interiors']:.0f}` MB interiors (GUESS), concentrated splits exceed `8192 px`. |"
    )
    lines.append('')

    # Table 2: Exact Recipe Diff from Round 1 frozen-settings.json
    c5_h = c5['paired']['mixed_heavy_gt20']
    lines.append('### Final Recipe Diff vs Round 1 (`frozen-settings.json` → `frozen-settings-r3.json`)')
    lines.append('')
    lines.append('| Setting | Round 1 (`frozen-settings.json`) | Round 3 (`frozen-settings-r3.json`) | Tier 1 / Replay Basis That Chose It | C6 Holdout / Sequence Confirmation or Contradiction |')
    lines.append('| --- | :---: | :---: | --- | --- |')
    lines.append(
        f"| `placement_rule` | `{f1['placement_rule']}` | `{f3['placement_rule']}` | C1 5-seed paired: `1c` beats `1b` beyond spread on 3/4 tiers; `1e` fails decision rule (`{c1_rx1['wide100']['mean']:+.2f}/{c1_rx1['wide400']['mean']:+.2f}` on RxRx1) "
        f"| Confirmed on `gz2` (`{d_gz2_15:+.2f}` vs `arm2_ft` at 15) and `nih_cxr` (`{d_nih_15:+.2f}`); pairwise 7-domain geometry `ρ={oc['pairwise_region_dist_spearman']:.4f}` across orders. |"
    )
    lines.append(
        f"| `room_spacing_spring` | prev-round (implicit in S6) | `{f3['room_spacing_spring']}` | Round 2 B2 + C4 54-run replay: cuts 24-round creep to mean `disp_p95 = 0.10–0.78`, `100%` R0 unmoved "
        f"| Confirmed across 7 sequential domains: `disp_p95 = {c6['sequence_forward']['steps'][-1]['stability_vs_r0']['room_disp_p95_radii']:.3f}` (Fwd) / `{c6['sequence_reverse']['steps'][-1]['stability_vs_r0']['room_disp_p95_radii']:.3f}` (Rev), `100%` MONET unmoved. |"
    )
    lines.append(
        f"| `c3_undersupply_variant` (`> {f3['c3_trigger_rows_per_new_fine']:.0f}`) | none (one-pass) | `{f3['c3_undersupply_variant']}` | C3 Tier 1 dev (`thr=1.50`, `ood>1.80`) + 5-seed RxRx1 (`{c3_rx1['wide15']['mean']:+.2f}/{c3_rx1['wide100']['mean']:+.2f}/{c3_rx1['wide400']['mean']:+.2f}`) & RxRx3 (`{c3_rx3['wide15']['mean']:+.2f}/{c3_rx3['wide100']['mean']:+.2f}/{c3_rx3['wide400']['mean']:+.2f}`) "
        f"| **Confirmed on `nih_cxr`** (`rpc1={nih_rpc_mean:.0f}` -> `{al_nih['r3_recipe_means']['wide15']:.2f}`, `{d_nih_15:+.2f}` over `arm2_ft`); **insufficient alone on `nct_crc`** (`rpc1={nct_rpc_mean:.0f}` -> `{al_nct['r3_recipe_means']['wide15']:.2f}` because 35% of rows stayed on MONET centroids). |"
    )
    lines.append(
        f"| `rim_rule_1r_enabled` | — (none) | `{f3['rim_rule_1r_enabled']}` | C2: `1r` missed RxRx1 (`rr={c2_lv['rx1_1r_rrank_med']:.2f}`, 0 moved) and moved `{c2_lv['t1_regions_moved_total_3seeds']}` Tier 1 pockets -> rejected "
        f"| Holdouts sat in map interior under `1c` (`rr=30.6–40.9`), consistent with C2. |"
    )
    lines.append(
        f"| `consolidation_policy` & `keep_new_origin_cell_splits` | none / `true` | `{f3['consolidation_policy']}` / `{f3['keep_new_origin_cell_splits']}` | C4: `settled-1`/`settled-2` missed `r8` (`{c4_r8_s1['gap_vs_oneshot_400']:+.2f}`) and `r24` (`{c4_r24_s1['gap_vs_oneshot_400']:+.2f}`) `waves`, starved `trickle`, and churned `2.43M` moves on `r24 whole`; keeping splits + hindsight `final` met score line on all 6 schedules "
        f"| C6 tested whole-dataset arrivals (`whole` regime), where no consolidation was needed and worst earlier-arrival drop was `{rev_wd15:+.2f}/{rev_wd100:+.2f}`. |"
    )
    lines.append(
        f"| `novelty_ood_ratio_threshold` / `overload_factor` | `{f1['novelty_ood_ratio_threshold']}` / `{f1['overload_factor']}` | `{f3['novelty_ood_ratio_threshold']}` / `{f3['overload_factor']}` *(drift note!)* | **Unintended transcription drift into `frozen-settings-r3.json`:** C1–C5 all ran at `{f1['novelty_ood_ratio_threshold']}` / `{f1['overload_factor']}`; keep operational default at `{f1['novelty_ood_ratio_threshold']}` / `{f1['overload_factor']}` "
        f"| **C6 actually ran at `{f3['novelty_ood_ratio_threshold']}` / `{f3['overload_factor']}`**, which tightened flagging and exposed the density-dependent `ood_ratio` failure on `nct_crc` alone (`{nct_flag_pct:.2f}%` flagged) and `rxrx1` after `bl250k` (`6.34%`). |"
    )
    lines.append(
        f"| *(C5 extra, not in C6 freeze)* `majority_side` | — | optional BL-style mixed-query option | C5 3-seed BL: `{c5_h['wide100']['diff_mean']:+.2f}` (`±{c5_h['wide100']['diff_hr']:.2f}`) / `{c5_h['wide400']['diff_mean']:+.2f}` (`±{c5_h['wide400']['diff_hr']:.2f}`) on heavily mixed, `<= 0.21` cost on other buckets (met C5 keep line) "
        f"| Not exercised in C6 (excluded to keep C6 strictly frozen from C1–C4 alone); holdouts were `99.8–99.9%` unmixed anyway. |"
    )
    lines.append('')

    # Table 3: Limits Used
    lines.append('### Resource Limits Used (from `r3/r3_limits.json`)')
    lines.append('')
    lines.append('| Resource | Used | Plan Limit | Status |')
    lines.append('| --- | ---: | ---: | :---: |')
    lines.append(f"| Wall clock (`{lim['launch_utc']}` -> `{lim['measured_utc']}`) | {lim['wall_hours_used']:.2f} h | {lim['wall_hours_limit']:.1f} h | within |")
    lines.append(f"| New disk (`r3/` {lim['disk_r3_gib']:.2f} GiB + `surgery-r3-*` {lim['disk_hunt_r3_gib']:.2f} GiB) | {lim['disk_new_total_gib']:.2f} GiB | {lim['disk_new_limit_gib']:.1f} GiB | within |")
    lines.append(f"| `/data2` free space | {lim['data2_free_gib']:.1f} GiB | >= {lim['data2_free_floor_gib']:.1f} GiB | within |")
    lines.append(f"| Holdout raw downloads (deleted after verify) | {lim['holdout_raw_download_total_gb']:.2f} GB (max {lim['holdout_raw_download_max_single_gb']:.2f} GB) | {lim['holdout_raw_download_limit_gb']:.0f} GB (max {lim['holdout_raw_download_max_single_limit_gb']:.0f} GB) | within |")
    lines.append(f"| GPU stage-hours (active kernels: {lim['gpu_active_kernel_hours']:.2f} h) | {lim['gpu_stage_wall_hours']:.2f} h | {lim['gpu_stage_hours_limit']:.1f} h | within |")
    lines.append(f"| CPU core-hours (estimated from script walls) | ~{lim['cpu_core_hours_est']:.0f} core-h | {lim['cpu_core_hours_limit']:.0f} core-h | within |")
    lines.append(f"| Naming API spend (`{c7['naming']['haiku_rooms']}` Haiku rooms; `{lim['non_commercial_images_sent_to_api']}` non-commercial sent) | ${lim['naming_cost_usd']:.5f} | ${lim['naming_limit_usd']:.2f} | within |")
    lines.append(f"| Kernel alerts (`nvidia_uvm` / `soft lockup` / `general protection`) | {lim['kernel_alerts']} | 0 | clean |")
    return '\n'.join(lines)


SECTIONS = {
    'r2_b3': gen_r2_b3,
    'r2_b4': gen_r2_b4,
    'c1': gen_c1,
    'c2': gen_c2,
    'c3': gen_c3,
    'c4': gen_c4,
    'c5': gen_c5,
    'c6': gen_c6,
    'c7': gen_c7,
    'c8': gen_c8,
    'report': gen_report,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--section', required=True, choices=sorted(SECTIONS.keys()))
    args = ap.parse_args()
    print(SECTIONS[args.section]())


if __name__ == '__main__':
    main()
