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


SECTIONS = {
    'r2_b3': gen_r2_b3,
    'r2_b4': gen_r2_b4,
    'c1': gen_c1,
    'c2': gen_c2,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--section', required=True, choices=sorted(SECTIONS.keys()))
    args = ap.parse_args()
    print(SECTIONS[args.section]())


if __name__ == '__main__':
    main()
