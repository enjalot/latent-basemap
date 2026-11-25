"""Round 4 — D4 Close-out: produce `frozen-settings-final.json` programmatically from Round 1's
`frozen-settings.json`, run ONE end-to-end 7-dataset forward sequence with strict settings
verification, and save `r4/d4_final_run/forward_end_state/` for the selective hunt world rebuild.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
from experiments.local_surgery_20261123.common import (
    OUT,
    check_disk,
    check_kernel,
    log,
    log_ledger,
)
from experiments.local_surgery_20261123.r3_c6_holdouts_and_sequence import FORWARD_SEQ
from experiments.local_surgery_20261123.r4_d1_rerun import (
    load_seq_cache,
    load_t0_19m_data,
    run_sequence_one_seed,
)
from experiments.local_surgery_20261123.r4_d2_fit_all import R4_D2
from experiments.local_surgery_20261123.r4_d3_majority_side import R4_D3
from experiments.local_surgery_20261123.r4_settings import (
    FINAL_FROZEN,
    R1_FROZEN,
    R4A_FROZEN,
    R4B_FROZEN,
    create_frozen_settings,
    load_frozen_settings,
    verify_run_settings,
)

R4_D4 = OUT / 'r4' / 'd4_final_run'


def build_final_settings() -> tuple[dict[str, Any], str, list[dict[str, Any]]]:
    d2 = json.loads((R4_D2 / 'd2_summary.json').read_text())
    d3 = json.loads((R4_D3 / 'd3_summary.json').read_text())
    verify_run_settings(d2, R4B_FROZEN, context='d4_read_d2')
    d3_base = Path(d2['verdict']['recommended_settings_for_d3'])
    verify_run_settings(d3, d3_base, context='d4_read_d3')

    adopt_fit_all = bool(d2['verdict']['adopt_fit_all'])
    adopt_maj = bool(d3['adopt_majority_side'])
    chosen_margin = float(d2['t1_selection']['chosen_margin']) if adopt_fit_all else None

    changes: dict[str, Any] = {
        'placement_rule': '1c',
        'room_spacing_spring': 'home',
        'c3_undersupply_variant': 'top_up',
        'c3_trigger_rows_per_new_fine': 100.0,
        'rim_rule_1r_enabled': False,
        'consolidation_policy': 'operator_final_only',
        'keep_new_origin_cell_splits': True,
        'novelty_mode': 'fit_all' if adopt_fit_all else 'gated_ood_ratio',
        'fit_all_margin': chosen_margin,
        'majority_side_placement': adopt_maj,
    }

    trace = {
        'placement_rule': {
            'chosen_by': 'Round 3 C1 (5 paired seeds on Tier 1, BL, RxRx1, RxRx3: 1c default kept, 1b retired, 1e rejected after losing on RxRx1)',
            'confirmed_by': 'Round 3 C4/C6, Round 4 D1/D2/D3 (all 3 holdouts + 7-domain sequences + 8-setting D3)',
        },
        'room_spacing_spring': {
            'chosen_by': 'Round 2 B2 (24-round replay: disp_p95 5.80 -> 0.03 radii) + Round 3 C4 (54 trajectories, 100% R0 unmoved)',
            'confirmed_by': 'Round 3 C6 & Round 4 D1/D2/D4 7-domain sequences (100% MONET unmoved, disp_p95 < 1.0)',
        },
        'c3_undersupply_variant': {
            'chosen_by': 'Round 3 C3 Tier 1 development cases (thr=1.50 & ood>1.80)',
            'confirmed_by': 'Round 3 C3 5-seed RxRx1 (+4.66/+4.41/+1.91) & RxRx3 (+1.85/+0.15/-0.10), Round 3 C6 nih_cxr, Round 4 D1 rxrx1 forward sequence',
        },
        'c3_trigger_rows_per_new_fine': {
            'chosen_by': 'Pre-registered trigger fixed in Round 2 B5 & Round 3 C3 (>100 rows per new fine centroid)',
            'confirmed_by': 'Round 3 C3/C6 and Round 4 D1/D2',
        },
        'rim_rule_1r_enabled': {
            'chosen_by': 'Round 3 C2 (1r missed RxRx1 rr=40.91 and moved 23 Tier 1 pockets -> disabled by default; operator option only)',
            'confirmed_by': 'Round 4 D1/D2/D4 (kept off)',
        },
        'consolidation_policy': {
            'chosen_by': 'Round 3 C4 (settled-1/2 missed r8 & r24 waves, starved trickle, churned 2.43M moves on r24 whole -> operator_final_only)',
            'confirmed_by': 'Round 4 D1/D2/D4 whole-dataset sequences (worst drop <= 0.15 without consolidation)',
        },
        'keep_new_origin_cell_splits': {
            'chosen_by': 'Round 3 C4 (suppressing new-origin cell splits degraded waves & trickle)',
            'confirmed_by': 'Round 4 D3 8-round replay',
        },
        'novelty_mode': {
            'chosen_by': (
                f'Round 4 D2 Tier 1 margin selection (margin={chosen_margin}, fam<5%, withheld>=90%, 0 new rooms on 500K all-familiar)'
                if adopt_fit_all else
                'Round 4 D2 (fit-all failed a D2 line -> kept Round 1 gated_ood_ratio at 1.15 with top_up)'
            ),
            'confirmed_by': (
                'Round 4 D2 3-seed confirmation on BL, RxRx1, RxRx3, 3 holdouts alone, and both 7-domain sequences'
                if adopt_fit_all else
                'Round 4 D1 3-seed confirmation at 1.15 on 3 holdouts alone and both 7-domain sequences'
            ),
        },
        'fit_all_margin': {
            'chosen_by': (
                f'Round 4 D2 Tier 1 margin curve (smallest margin with <5% familiar rows on new centroids: {chosen_margin})'
                if adopt_fit_all else
                'Unused (novelty_mode=gated_ood_ratio)'
            ),
            'confirmed_by': 'Round 4 D2 external & sequence confirmation' if adopt_fit_all else 'N/A',
        },
        'majority_side_placement': {
            'chosen_by': (
                'Round 4 D3 fixed 8-setting decision rule (0 settings lose >0.5 pt; >=2 settings ex-BL gain beyond paired spread at 100/400)'
                if adopt_maj else
                'Round 4 D3 fixed 8-setting decision rule (not adopted globally; remains optional for near-novel mixed material like BL)'
            ),
            'confirmed_by': 'Round 4 D3 3-seed paired evaluation across 8 settings + D4 end-to-end 7-dataset sequence',
        },
    }

    provenance = {
        'step': 'D4 (plan-local-surgery-round4-20261125.md)',
        'created_directly_from': str(R1_FROZEN),
        'd2_adopt_fit_all': adopt_fit_all,
        'd3_adopt_majority_side': adopt_maj,
        'change_trace': trace,
    }
    return create_frozen_settings(
        base_path=R1_FROZEN,
        out_path=FINAL_FROZEN,
        changes=changes,
        version='local-surgery-final-20261125',
        provenance=provenance,
    )


def main():
    t0_all = time.monotonic()
    R4_D4.mkdir(parents=True, exist_ok=True)
    check_kernel()
    check_disk(forecast_gib=3.0, tag='r4_d4_final_run')

    final_doc, final_sha, diff_r1_to_final = build_final_settings()
    log(f'D4 wrote {FINAL_FROZEN.name} (sha256={final_sha})')
    for r in diff_r1_to_final:
        if r['status'] != 'unchanged':
            log(f"  [{r['status']:9s}] {r['key']}: {r['base']!r} -> {r['new']!r}")

    # Reload strictly from disk (verifying .sha256) and run ONE end-to-end 7-dataset forward sequence!
    frozen, frozen_sha = load_frozen_settings(FINAL_FROZEN)
    assert frozen_sha == final_sha

    t0_data = load_t0_19m_data()
    seq_cache = load_seq_cache(t0_data)
    end_state_dir = R4_D4 / 'forward_end_state'
    seq_doc = run_sequence_one_seed(
        'forward', FORWARD_SEQ, seed=0,
        frozen_path=FINAL_FROZEN, frozen=frozen, frozen_sha=frozen_sha,
        t0_data=t0_data, seq_cache=seq_cache,
        out_path=R4_D4 / 'sequence_forward_final.json',
        run_tag_prefix='d4_final',
        save_end_state_dir=end_state_dir,
    )
    verify_run_settings(seq_doc, FINAL_FROZEN, context='d4_final_sequence')
    man = json.loads((end_state_dir / 'arrival_manifest.json').read_text())
    verify_run_settings(man, FINAL_FROZEN, context='d4_final_manifest')

    summary = {
        'step': 'D4',
        'settings_file': str(FINAL_FROZEN),
        'settings_sha256': frozen_sha,
        'settings_used': seq_doc['settings_used'],
        'r1_file': str(R1_FROZEN),
        'diff_r1_to_final': diff_r1_to_final,
        'change_trace': final_doc['provenance']['change_trace'],
        'wall_s': round(time.monotonic() - t0_all, 1),
        'forward_sequence': seq_doc,
        'end_state_dir': str(end_state_dir),
    }
    verify_run_settings(summary, FINAL_FROZEN, context='d4_summary')
    (R4_D4 / 'd4_summary.json').write_text(json.dumps(summary, indent=1))
    log_ledger('gpu', 'r4-d4-final-seq', summary['wall_s'])
    log('D4 END-TO-END FINAL SEQUENCE COMPLETE:', json.dumps({
        'sha256': frozen_sha[:16],
        'max_loss_15': seq_doc['max_earlier_loss_15'],
        'max_loss_100': seq_doc['max_earlier_loss_100'],
        'n_total_rooms': man['n_total_rooms'],
    }, indent=1))


if __name__ == '__main__':
    main()
