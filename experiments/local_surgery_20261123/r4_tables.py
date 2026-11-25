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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--section', required=True, choices=['d0', 'd1', 'd2', 'd3', 'd4', 'report'])
    args = ap.parse_args()
    fn = globals()[f'gen_{args.section}']
    print(fn())


if __name__ == '__main__':
    main()
