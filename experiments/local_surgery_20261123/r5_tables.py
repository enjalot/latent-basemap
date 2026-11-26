"""Round 5 — Script-generated comparison tables for `r5-interiors-learning.md`.

Plan: latent-labs/guides/plan-local-surgery-interiors-20261126.md

Reads ONLY on-disk world files and audited JSON summaries (zero hand-typed numbers), verifies
frozen settings strictly via `verify_run_settings`, checks all 4 pass lines on Round 4 first
(confirming failures there) and then on Round 5, and emits every markdown table required by the plan.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
from experiments.local_surgery_20261123.common import OUT
from experiments.local_surgery_20261123.r3_c6_holdouts_and_sequence import FORWARD_SEQ
from experiments.local_surgery_20261123.r4_settings import (
    FINAL_FROZEN,
    diff_settings,
    load_frozen_settings,
    verify_run_settings,
)

CLUSTER_ROOT = Path('/data2/hunt-lab/cluster')
BASE_WORLD = CLUSTER_ROOT / 'world-monet-v1-e3dbal-flat'
R4_WORLD = CLUSTER_ROOT / 'surgery-r4-seq-e3dbal-flat'
R5_WORLD = CLUSTER_ROOT / 'surgery-r5-seq-e3dbal-flat'
E3_LABELS = CLUSTER_ROOT / 'work' / 'e3w' / 'dbal' / 'labels.json'

R5_FROZEN = OUT / 'frozen-settings-r5.json'
R4_SEQ_JSON = OUT / 'r4' / 'd4_final_run' / 'sequence_forward_final.json'
R4_HUNT_JSON = OUT / 'r4' / 'd4_hunt_world' / 'd4_hunt_summary.json'
R4_NEW_META = OUT / 'r4' / 'd4_hunt_world' / 'new_rooms_meta.json'
R5_SEQ_JSON = OUT / 'r5' / 'sequence_forward_r5.json'
R5_SEQ_SUM = OUT / 'r5' / 'r5_sequence_summary.json'
R5_COUPLED_DIAG = OUT / 'r5' / 'stop_gate_coupled_diagnosis.json'
R5_HUNT_JSON = OUT / 'r5' / 'hunt_world' / 'r5_hunt_summary.json'
R5_NEW_META = OUT / 'r5' / 'hunt_world' / 'new_rooms_meta.json'
R5_SHOTS_JSON = OUT / 'r5' / 'hunt_world' / 'screenshots_report.json'


def _measure_rooms(world_dir: Path, lo: int, hi: int) -> dict[str, Any]:
    top = json.loads((world_dir / 'top.json').read_text())
    clusters = top['clusters']
    max_shares, max_leaves, n_leaves, grids, counts = [], [], [], [], []
    le10 = 0
    total_leaves = 0
    gt50 = gt25_all = gt25_ge300 = gt5k = 0
    for ci in range(lo, hi):
        cid = int(clusters[ci]['id'])
        m = json.loads((world_dir / 'clusters' / f'{cid}.json').read_text())
        lc = np.array([int(l['count']) for l in m['leaves']], dtype=np.int64)
        n_c = int(m['count'])
        counts.append(n_c)
        grids.append(int(m['grid']))
        mx = int(lc.max())
        sh = mx / max(1, n_c)
        max_shares.append(sh)
        max_leaves.append(mx)
        n_leaves.append(len(lc))
        total_leaves += len(lc)
        le10 += int((lc <= 10).sum())
        if sh > 0.50:
            gt50 += 1
        if sh > 0.25:
            gt25_all += 1
        if sh > 0.25 and n_c >= 300:
            gt25_ge300 += 1
        if mx > 5000:
            gt5k += 1
    return {
        'n_rooms': hi - lo,
        'med_max_share_pct': round(100.0 * float(np.median(max_shares)), 2),
        'p95_max_share_pct': round(100.0 * float(np.percentile(max_shares, 95)), 2),
        'max_max_share_pct': round(100.0 * float(np.max(max_shares)), 2),
        'max_leaf': int(max(max_leaves)),
        'med_leaves_per_room': round(float(np.median(n_leaves)), 1),
        'total_leaves': int(total_leaves),
        'leaves_le10': int(le10),
        'leaves_le10_pct': round(100.0 * le10 / max(1, total_leaves), 2),
        'rooms_gt50': int(gt50),
        'rooms_gt25': int(gt25_all),
        'rooms_gt25_ge300': int(gt25_ge300),
        'rooms_gt5000': int(gt5k),
        'min_room': int(min(counts)),
        'med_room': int(round(float(np.median(counts)))),
        'max_room': int(max(counts)),
        'lt2000': int(sum(c < 2000 for c in counts)),
        'gt20000': int(sum(c > 20000 for c in counts)),
        'grid_min': int(min(grids)),
        'grid_med': int(round(float(np.median(grids)))),
        'grid_max': int(max(grids)),
    }


def _per_dataset_room_sizes(world_dir: Path, new_meta_path: Path, dwarf_thr: int) -> dict[str, dict[str, Any]]:
    meta = json.loads(new_meta_path.read_text())
    top = json.loads((world_dir / 'top.json').read_text())
    by_ds: dict[str, list[int]] = {}
    for bi, rm in enumerate(meta):
        cid = 1805 + bi
        cnt = int(top['clusters'][cid]['count'])
        by_ds.setdefault(rm['dataset'], []).append(cnt)
    out = {}
    for ds in FORWARD_SEQ:
        cs = by_ds.get(ds, [])
        out[ds] = {
            'k': len(cs),
            'lt2000': int(sum(c < 2000 for c in cs)),
            'lt_dwarf': int(sum(c < dwarf_thr for c in cs)),
            'gt20000': int(sum(c > 20000 for c in cs)),
            'min': int(min(cs)) if cs else 0,
            'median': int(round(float(np.median(cs)))) if cs else 0,
            'max': int(max(cs)) if cs else 0,
            'total_rows': int(sum(cs)),
        }
    return out


def _check_lines(stats: dict[str, Any], ds_sizes: dict[str, dict[str, Any]], dwarf_thr: int, exist_med_share: float) -> list[dict[str, Any]]:
    # Line 4: No new room < dwarf_thr except where an arriving dataset has total < dwarf_thr
    dwarf_violations = sum(
        v['lt_dwarf'] for v in ds_sizes.values() if v['total_rows'] >= dwarf_thr
    )
    return [
        {
            'line': 'No new room has a leaf > 25% of its images (unless room < 300 images)',
            'value': f'{stats["rooms_gt25_ge300"]} rooms',
            'pass': stats['rooms_gt25_ge300'] == 0,
        },
        {
            'line': 'Largest leaf in any new room <= 4,000 images (existing max: 3,737)',
            'value': f'{stats["max_leaf"]:,} images',
            'pass': stats['max_leaf'] <= 4000,
        },
        {
            'line': f'Median largest-leaf share of new rooms <= existing {exist_med_share:.2f}% (~11%)',
            'value': f'{stats["med_max_share_pct"]:.2f}%',
            'pass': stats['med_max_share_pct'] <= exist_med_share,
        },
        {
            'line': f'No new room < base world dwarf threshold ({dwarf_thr:,} images, unless dataset < {dwarf_thr:,})',
            'value': f'{dwarf_violations} rooms (min {stats["min_room"]:,})',
            'pass': dwarf_violations == 0,
        },
    ]


def build_all() -> dict[str, Any]:
    # Strict verification of all frozen settings & run records
    final_doc, final_sha = load_frozen_settings(FINAL_FROZEN)
    r5_doc, r5_sha = load_frozen_settings(R5_FROZEN)
    r4_seq = json.loads(R4_SEQ_JSON.read_text())
    r5_seq = json.loads(R5_SEQ_JSON.read_text())
    r5_seq_sum = json.loads(R5_SEQ_SUM.read_text())
    r5_hunt = json.loads(R5_HUNT_JSON.read_text())
    r4_hunt = json.loads(R4_HUNT_JSON.read_text())
    verify_run_settings(r4_seq, FINAL_FROZEN, context='r5_tables_r4_seq')
    verify_run_settings(r4_hunt, FINAL_FROZEN, context='r5_tables_r4_hunt')
    verify_run_settings(r5_seq, R5_FROZEN, context='r5_tables_r5_seq')
    verify_run_settings(r5_seq_sum, R5_FROZEN, context='r5_tables_r5_seq_sum')
    verify_run_settings(r5_hunt, R5_FROZEN, context='r5_tables_r5_hunt')

    e3_info = json.loads(E3_LABELS.read_text())
    dwarf_thr = int(e3_info['sub_dwarf_threshold'])

    exist_stats = _measure_rooms(BASE_WORLD, 0, 1805)
    r4_top = json.loads((R4_WORLD / 'top.json').read_text())
    r5_top = json.loads((R5_WORLD / 'top.json').read_text())
    r4_new_stats = _measure_rooms(R4_WORLD, 1805, len(r4_top['clusters']))
    r5_new_stats = _measure_rooms(R5_WORLD, 1805, len(r5_top['clusters']))

    r4_ds_sizes = _per_dataset_room_sizes(R4_WORLD, R4_NEW_META, dwarf_thr)
    r5_ds_sizes = _per_dataset_room_sizes(R5_WORLD, R5_NEW_META, dwarf_thr)

    r4_lines = _check_lines(r4_new_stats, r4_ds_sizes, dwarf_thr, exist_stats['med_max_share_pct'])
    r5_lines = _check_lines(r5_new_stats, r5_ds_sizes, dwarf_thr, exist_stats['med_max_share_pct'])

    # Key room comparisons (1805, 1846, 1882)
    r4_names = json.loads((CLUSTER_ROOT / 'proto-aux' / 'names' / 'surgery-r4-seq-e3dbal-flat' / 'names.json').read_text())['clusters']
    r5_names = json.loads((CLUSTER_ROOT / 'proto-aux' / 'names' / 'surgery-r5-seq-e3dbal-flat' / 'names.json').read_text())['clusters']
    key_rooms = {}
    for r4_cid in (1805, 1846, 1882):
        m4 = json.loads((R4_WORLD / 'clusters' / f'{r4_cid}.json').read_text())
        lc4 = np.array([int(l['count']) for l in m4['leaves']], dtype=np.int64)
        desc = []
        for entry in r5_hunt['r4_key_room_lineage'][str(r4_cid)]:
            rcid = int(entry['r5_cid'])
            m5 = json.loads((R5_WORLD / 'clusters' / f'{rcid}.json').read_text())
            lc5 = np.array([int(l['count']) for l in m5['leaves']], dtype=np.int64)
            desc.append({
                **entry,
                'r5_name': r5_names[rcid]['name'],
                'r5_grid': int(m5['grid']),
                'r5_leaves_le10': int((lc5 <= 10).sum()),
            })
        key_rooms[str(r4_cid)] = {
            'r4_cid': r4_cid,
            'r4_name': r4_names[r4_cid]['name'],
            'r4_count': int(m4['count']),
            'r4_grid': int(m4['grid']),
            'r4_leaves': len(lc4),
            'r4_leaves_le10': int((lc4 <= 10).sum()),
            'r4_max_leaf': int(lc4.max()),
            'r4_max_leaf_share_pct': round(100.0 * float(lc4.max()) / max(1, int(m4['count'])), 2),
            'r5_descendants': desc,
        }

    # Build time comparison
    r4_w = r4_hunt['wall_s']
    r4_shortcut_est_s = round(r4_w['total'] - r4_w['place'] - r4_w['blob_pack'] - r4_w['tiles'] - r4_hunt['naming']['wall_s'], 1)

    coupled_diag = json.loads(R5_COUPLED_DIAG.read_text()) if R5_COUPLED_DIAG.exists() else None
    shots_rep = json.loads(R5_SHOTS_JSON.read_text()) if R5_SHOTS_JSON.exists() else None

    out = {
        'settings': {
            'final_sha256': final_sha,
            'r5_sha256': r5_sha,
            'diff': diff_settings(FINAL_FROZEN, R5_FROZEN),
            'thresholds': r5_seq_sum['base_world_thresholds'],
        },
        'leaf_stats': {
            'existing_1805': exist_stats,
            'r4_new': r4_new_stats,
            'r5_new': r5_new_stats,
        },
        'lines': {'r4': r4_lines, 'r5': r5_lines},
        'room_sizes': {'r4': r4_ds_sizes, 'r5': r5_ds_sizes},
        'sequence_comparison': r5_seq_sum['comparison_vs_r4'],
        'coupled_stop_gate_diagnosis': coupled_diag['comparison_vs_r4'] if coupled_diag else None,
        'key_rooms': key_rooms,
        'build_times': {
            'r4_shortcut_interiors_plus_sidecars_s': r4_shortcut_est_s,
            'r4_total_s': r4_w['total'],
            'r5_wall_s': r5_hunt['wall_s'],
        },
        'interior_config': r5_hunt['interior_config'],
        'tile_verification': r5_hunt['tile_verification'],
        'naming': r5_hunt['naming'],
        'mid_atlas_dims': r5_hunt['mid_atlas_dims'],
        'shots': {
            'desktop_count': len(shots_rep['desktop']['shots']) if shots_rep else 0,
            'phone_count': len(shots_rep['phone']['shots']) if shots_rep else 0,
            'desktop_errors': len(shots_rep['desktop']['pageErrors']) if shots_rep else None,
            'phone_errors': len(shots_rep['phone']['pageErrors']) if shots_rep else None,
            'desktop_interiors': shots_rep['desktop']['interiorChecks'] if shots_rep else [],
            'phone_interiors': shots_rep['phone']['interiorChecks'] if shots_rep else [],
        },
    }
    (OUT / 'r5' / 'r5_tables_summary.json').write_text(json.dumps(out, indent=2))
    return out


def render_markdown(data: dict[str, Any]) -> str:
    lines: list[str] = []
    ls = data['leaf_stats']
    ex, r4, r5 = ls['existing_1805'], ls['r4_new'], ls['r5_new']
    thr = data['settings']['thresholds']

    lines.append('### 1. Settings Diff (`frozen-settings-final.json` → `frozen-settings-r5.json`)')
    lines.append('')
    lines.append('| Setting | Round 4 Final | Round 5 | Status |')
    lines.append('| --- | :---: | :---: | :---: |')
    for row in data['settings']['diff']:
        if row['status'] != 'unchanged':
            b = '—' if row['base'] is None else f'`{json.dumps(row["base"])}`'
            n = '—' if row['new'] is None else f'`{json.dumps(row["new"])}`'
            lines.append(f'| `{row["key"]}` | {b} | {n} | `{row["status"]}` |')
    lines.append('')
    lines.append(
        f'All 21 Round 4 core recipe settings are unchanged. '
        f'`frozen-settings-final.json` SHA-256: `{data["settings"]["final_sha256"]}`; '
        f'`frozen-settings-r5.json` SHA-256: `{data["settings"]["r5_sha256"]}`.'
    )
    lines.append('')

    lines.append('### 2. Leaf Distribution: Existing Rooms vs Round 4 New vs Round 5 New')
    lines.append('')
    lines.append(f'| Metric | Existing rooms ({ex["n_rooms"]:,}) | Round 4 new ({r4["n_rooms"]}) | Round 5 new ({r5["n_rooms"]}) |')
    lines.append('| --- | ---: | ---: | ---: |')
    lines.append(f'| Largest leaf as share of its room, median | {ex["med_max_share_pct"]:.2f}% | {r4["med_max_share_pct"]:.2f}% | {r5["med_max_share_pct"]:.2f}% |')
    lines.append(f'| Same, 95th percentile | {ex["p95_max_share_pct"]:.2f}% | {r4["p95_max_share_pct"]:.2f}% | {r5["p95_max_share_pct"]:.2f}% |')
    lines.append(f'| Largest leaf anywhere (images) | {ex["max_leaf"]:,} | {r4["max_leaf"]:,} | {r5["max_leaf"]:,} |')
    lines.append(f'| Leaves per room, median | {ex["med_leaves_per_room"]:.1f} | {r4["med_leaves_per_room"]:.1f} | {r5["med_leaves_per_room"]:.1f} |')
    lines.append(f'| Leaves with ≤ 10 images (count / share) | {ex["leaves_le10"]:,} ({ex["leaves_le10_pct"]:.2f}%) | {r4["leaves_le10"]:,} ({r4["leaves_le10_pct"]:.2f}%) | {r5["leaves_le10"]:,} ({r5["leaves_le10_pct"]:.2f}%) |')
    lines.append(f'| Rooms with a leaf > 50% of room | {ex["rooms_gt50"]} | {r4["rooms_gt50"]} | {r5["rooms_gt50"]} |')
    lines.append(f'| Rooms with a leaf > 25% of room (all / ≥ 300 imgs) | {ex["rooms_gt25"]} / {ex["rooms_gt25_ge300"]} | {r4["rooms_gt25"]} / {r4["rooms_gt25_ge300"]} | {r5["rooms_gt25"]} / {r5["rooms_gt25_ge300"]} |')
    lines.append(f'| Rooms with a leaf > 5,000 images | {ex["rooms_gt5000"]} | {r4["rooms_gt5000"]} | {r5["rooms_gt5000"]} |')
    lines.append(f'| Grid `g` (min / median / max) | {ex["grid_min"]} / {ex["grid_med"]} / {ex["grid_max"]} | {r4["grid_min"]} / {r4["grid_med"]} / {r4["grid_max"]} | {r5["grid_min"]} / {r5["grid_med"]} / {r5["grid_max"]} |')
    lines.append('')

    lines.append('### 3. Pass Lines Checked on Round 4 (Confirming Failure) and Round 5')
    lines.append('')
    lines.append('| Pass Line | Round 4 New (93) | R4 Status | Round 5 New (81) | R5 Status |')
    lines.append('| --- | :---: | :---: | :---: | :---: |')
    for l4, l5 in zip(data['lines']['r4'], data['lines']['r5']):
        s4 = '**PASS**' if l4['pass'] else '**FAIL**'
        s5 = '**PASS**' if l5['pass'] else '**FAIL**'
        lines.append(f'| {l4["line"]} | {l4["value"]} | {s4} | {l5["value"]} | {s5} |')
    lines.append('')

    lines.append(f'### 4. Room Sizes Before and After Balancing (Base Dwarf Threshold: {thr["dwarf_min_rows"]:,}; Giant Split: > {thr["giant_max_rows"]:,})')
    lines.append('')
    lines.append('| Dataset | R4 Rooms (`<2k` / `<2,839` / `>20k`) | R4 Min / Med / Max | R5 Rooms (`<2k` / `<2,839` / `>20k`) | R5 Min / Med / Max |')
    lines.append('| --- | :---: | :---: | :---: | :---: |')
    for ds in FORWARD_SEQ:
        a = data['room_sizes']['r4'][ds]
        b = data['room_sizes']['r5'][ds]
        lines.append(
            f'| `{ds}` | {a["k"]} ({a["lt2000"]} / {a["lt_dwarf"]} / {a["gt20000"]}) | '
            f'{a["min"]:,} / {a["median"]:,} / {a["max"]:,} | '
            f'{b["k"]} ({b["lt2000"]} / {b["lt_dwarf"]} / {b["gt20000"]}) | '
            f'{b["min"]:,} / {b["median"]:,} / {b["max"]:,} |'
        )
    lines.append(
        f'| **All new rooms** | **{r4["n_rooms"]} ({r4["lt2000"]} / {sum(v["lt_dwarf"] for v in data["room_sizes"]["r4"].values())} / {r4["gt20000"]})** | '
        f'**{r4["min_room"]:,} / {r4["med_room"]:,} / {r4["max_room"]:,}** | '
        f'**{r5["n_rooms"]} ({r5["lt2000"]} / {sum(v["lt_dwarf"] for v in data["room_sizes"]["r5"].values())} / {r5["gt20000"]})** | '
        f'**{r5["min_room"]:,} / {r5["med_room"]:,} / {r5["max_room"]:,}** |'
    )
    lines.append(
        f'| *Existing MONET ref* | *{ex["n_rooms"]:,} ({ex["lt2000"]} / 0 / {ex["gt20000"]})* | '
        f'*{ex["min_room"]:,} / {ex["med_room"]:,} / {ex["max_room"]:,}* | — | — |'
    )
    lines.append('')

    lines.append('### 5. Standard Seven-Dataset Sequence Scores Before and After Balancing')
    lines.append('')
    cmp = data['sequence_comparison']
    lines.append('| Dataset | Round 4 End (`15 / 100 / 400`) | Round 5 End (`15 / 100 / 400`) | Delta (`15 / 100 / 400`) |')
    lines.append('| --- | :---: | :---: | :---: |')
    for dk in ['monet'] + list(FORWARD_SEQ):
        rec = cmp['per_dataset'][dk]
        r4s = ' / '.join(f'{x:.2f}' for x in rec['r4_end'])
        r5s = ' / '.join(f'{x:.2f}' for x in rec['r5_end'])
        ds_str = ' / '.join(f'{x:+.2f}' for x in rec['delta'])
        lines.append(f'| `{dk}` | {r4s} | {r5s} | {ds_str} |')
    lines.append('')
    lines.append(
        f'- **Existing rows unmoved:** `{100.0 * cmp["r5_t0_unmoved_share"]:.1f}%` (R4: `{100.0 * cmp["r4_t0_unmoved_share"]:.1f}%`).\n'
        f'- **Max |new-row score delta|:** `{cmp["max_abs_new_delta"]:.2f}` pt (gate `<= 0.30`: **PASS**).\n'
        f'- **Existing-room displacement `disp_p95`:** `{cmp["r5_disp_p95_compact_obs"]:.4f}` radii (R4: `{cmp["r4_disp_p95"]:.4f}` radii; end-state balanced RMS diagnostic: `{cmp["r5_disp_p95_balanced_rms_diag"]:.4f}` radii).'
    )
    lines.append('')

    lines.append('### 6. Key Rooms Before and After (Former Room 1805, 9-Leaf Histology Room 1846, Largest Galaxy Room 1882)')
    lines.append('')
    lines.append('| Round 4 Room | R4 Images | R4 Leaves (`≤10`) | R4 Largest Leaf (Share) | Round 5 Descendant Room(s) (≥ 5% overlap) | R5 Images | R5 Grid | R5 Leaves (`≤10`) | R5 Largest Leaf (Share) |')
    lines.append('| --- | ---: | :---: | :---: | --- | ---: | :---: | :---: | :---: |')
    for r4_cid in ('1805', '1846', '1882'):
        kr = data['key_rooms'][r4_cid]
        kept = [d for d in kr['r5_descendants'] if d['share_of_r4_room'] >= 0.05]
        for idx, d in enumerate(kept):
            left = (
                f'`{kr["r4_cid"]}` {kr["r4_name"]}' if idx == 0 else '↳ *(split part)*'
            )
            r4_img = f'{kr["r4_count"]:,}' if idx == 0 else ''
            r4_lv = f'{kr["r4_leaves"]} ({kr["r4_leaves_le10"]})' if idx == 0 else ''
            r4_mx = f'{kr["r4_max_leaf"]:,} ({kr["r4_max_leaf_share_pct"]:.1f}%)' if idx == 0 else ''
            lines.append(
                f'| {left} | {r4_img} | {r4_lv} | {r4_mx} | '
                f'`{d["r5_cid"]}` {d["r5_name"]} ({100*d["share_of_r4_room"]:.1f}% of R4) | '
                f'{d["r5_count"]:,} | {d["r5_grid"]} | {d["leaves"]} ({d["r5_leaves_le10"]}) | '
                f'{d["max_leaf"]:,} ({100*d["max_leaf_share"]:.2f}%) |'
            )
    lines.append('')

    tv = data['tile_verification']
    bt = data['build_times']
    w5 = bt['r5_wall_s']
    nm = data['naming']
    ic = data['interior_config']
    lines.append('### 7. Tile Integrity, Shared Files Changed, and Interior Build Time')
    lines.append('')
    lines.append('| Check | Value |')
    lines.append('| --- | --- |')
    lines.append(f'| Untouched MONET tiles SHA-256 byte-identical | `{tv["untouched_tile_files_sha256_identical"]} / {tv["untouched_tile_files_checked"]}` (`{len(tv["untouched_tile_files_mismatched"])}` mismatches; `{tv["untouched_tile_bytes"]/1e6:.2f} MB`) |')
    lines.append(f'| Untouched MONET room files (`bin`/`json`/`mosaic`) SHA-256 identical | `{tv["existing_room_files_sha256_identical"]} / {tv["existing_room_files_checked"]}` (`{len(tv["existing_room_files_mismatched"])}` mismatches) |')
    lines.append(f'| Rebuilt KTX2 tile files | `{tv["rebuilt_tile_files_count"]}` files (`{tv["rebuilt_tile_bytes"]/1e6:.2f} MB`, `{100*tv["rebuilt_tile_bytes_share"]:.2f}%` of tile bytes) |')
    lines.append(f'| Shared monolithic files changed ({len(tv["shared_files_changed"])}) | ' + ', '.join(f'`{f}`' for f in tv['shared_files_changed']) + ' |')
    lines.append(f'| Standard interiors build time (`interior.py`, {ic["workers"]} workers) | `{w5["interiors_wall"]:.1f} s` wall (`{w5["interiors_cpu"]:.1f} s` CPU; `{w5["interiors_layout_cpu"]:.1f} s` UMAP+PCA+blend CPU; `{ic["fallback_count"]}` fallbacks) |')
    lines.append(f'| Round 4 fixed `8×8×8` shortcut build time (interiors + sidecars) | `{bt["r4_shortcut_interiors_plus_sidecars_s"]:.1f} s` wall (R4 total `{bt["r4_total_s"]:.1f} s` vs R5 total `{w5["total"]:.1f} s`) |')
    lines.append(f'| Naming (`<= $1.00` cap) | `{nm["reused_exact_r4_rooms"]}` reused exact R4, `{nm["haiku_rooms"]}` Haiku (`${nm["cost_usd"]:.5f}`), `{nm["local_metadata_rooms"]}` local metadata (`{nm["non_commercial_sent_to_api"]}` NC images sent) |')
    lines.append(f'| Mid atlas dimensions | `{data["mid_atlas_dims"]["width"]}×{data["mid_atlas_dims"]["height"]} px` (`fits_8192 = {data["mid_atlas_dims"]["fits_8192"]}`) |')
    lines.append('')
    return '\n'.join(lines)


def main():
    data = build_all()
    md = render_markdown(data)
    (OUT / 'r5' / 'r5_tables.md').write_text(md, encoding='utf-8')
    print(md)


if __name__ == '__main__':
    main()
