"""Round 4 — Code-generated frozen settings & strict runtime verification (`r4_settings.py`).

Rule from plan-local-surgery-round4-20261125.md:
  - Frozen settings files are produced by code that copies the previous frozen file and applies
    a named list of changes; never retyped by hand.
  - Every run logs `settings_file`, `settings_sha256`, and `settings_used` (every recipe setting
    actually consumed by the run).
  - `r4_tables.py` refuses to build any table from runs whose logged settings differ from the
    frozen file they claim.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

OUT = Path('/data2/latent-basemap-research/local-surgery-20261123')
R1_FROZEN = OUT / 'frozen-settings.json'
R3_FROZEN = OUT / 'frozen-settings-r3.json'
R4A_FROZEN = OUT / 'frozen-settings-r4a.json'
R4B_FROZEN = OUT / 'frozen-settings-r4b.json'
FINAL_FROZEN = OUT / 'frozen-settings-final.json'

# Keys that are file/audit metadata rather than algorithm hyperparameters.
META_KEYS = frozenset({
    'settings_sha256',
    'r2_settings_sha256',
    'version',
    'frozen_utc',
    'chosen_from',
    'base_settings_file',
    'base_settings_sha256',
    'changes_from_base',
    'provenance',
})

# Core algorithm keys that every Round 4 run must log in `settings_used`.
CORE_RECIPE_KEYS = (
    'chain_k',
    'chain_radius_frac',
    'min_group_size',
    'novelty_mode',
    'novelty_cos1_percentile',
    'novelty_ood_ratio_threshold',
    'fit_all_margin',
    'overload_factor',
    'placement_rule',
    'rim_rule_1r_enabled',
    'room_spacing_spring',
    'spring_weight',
    'spacing_gap',
    'spacing_scale',
    'target_room_size',
    'resplit_old_default',
    'c3_undersupply_variant',
    'c3_trigger_rows_per_new_fine',
    'consolidation_policy',
    'keep_new_origin_cell_splits',
    'majority_side_placement',
)


class SettingsMismatchError(RuntimeError):
    """Raised whenever a run's logged settings disagree with its claimed frozen settings file."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path | str) -> str:
    return sha256_bytes(Path(path).read_bytes())


def extract_recipe_values(doc: dict[str, Any]) -> dict[str, Any]:
    """Return only the algorithm/recipe parameter key-values (excluding metadata keys)."""
    return {k: v for k, v in doc.items() if k not in META_KEYS}


def create_frozen_settings(
    base_path: Path | str,
    out_path: Path | str,
    changes: dict[str, Any],
    version: str,
    provenance: dict[str, Any],
) -> tuple[dict[str, Any], str, list[dict[str, Any]]]:
    """Create a new frozen settings JSON strictly by copying `base_path` and applying `changes`.

    Writes `<out_path>` and `<out_path>.sha256` and returns `(doc, sha256, diff_rows)`.
    """
    base_path = Path(base_path)
    out_path = Path(out_path)
    base_bytes = base_path.read_bytes()
    base_sha = sha256_bytes(base_bytes)
    base_doc = json.loads(base_bytes.decode('utf-8'))

    recipe = extract_recipe_values(base_doc)
    changes_record: dict[str, dict[str, Any]] = {}
    for k, new_val in changes.items():
        if k in META_KEYS:
            raise ValueError(f'Cannot put metadata key {k!r} in changes')
        old_val = recipe.get(k, None)
        recipe[k] = new_val
        changes_record[k] = {'from': old_val, 'to': new_val}

    # Assemble deterministic JSON with sorted recipe keys first, followed by provenance metadata.
    out_doc: dict[str, Any] = {
        'version': version,
        'frozen_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'base_settings_file': str(base_path),
        'base_settings_sha256': base_sha,
    }
    for k in sorted(recipe.keys()):
        out_doc[k] = recipe[k]
    out_doc['changes_from_base'] = {k: changes_record[k] for k in sorted(changes_record.keys())}
    out_doc['provenance'] = provenance

    out_text = json.dumps(out_doc, indent=2) + '\n'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(out_text, encoding='utf-8')
    out_sha = sha256_file(out_path)
    (out_path.parent / f'{out_path.name}.sha256').write_text(
        f'{out_sha}  {out_path.name}\n', encoding='utf-8'
    )
    return out_doc, out_sha, diff_settings(base_path, out_path)


def load_frozen_settings(path: Path | str) -> tuple[dict[str, Any], str]:
    """Load frozen settings JSON and verify its `.sha256` sidecar if present."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f'Frozen settings file missing: {p}')
    raw = p.read_bytes()
    digest = sha256_bytes(raw)
    sha_sidecar = p.parent / f'{p.name}.sha256'
    if sha_sidecar.exists():
        expected = sha_sidecar.read_text(encoding='utf-8').strip().split()[0]
        if expected != digest:
            raise SettingsMismatchError(
                f'SHA-256 sidecar mismatch for {p}: sidecar={expected} actual={digest}'
            )
    doc = json.loads(raw.decode('utf-8'))
    return doc, digest


def diff_settings(base_path: Path | str, new_path: Path | str) -> list[dict[str, Any]]:
    """Compute sorted key-by-key diff of recipe parameters between two frozen settings files."""
    base_doc = json.loads(Path(base_path).read_text(encoding='utf-8'))
    new_doc = json.loads(Path(new_path).read_text(encoding='utf-8'))
    b = extract_recipe_values(base_doc)
    n = extract_recipe_values(new_doc)
    rows = []
    for k in sorted(set(b.keys()) | set(n.keys())):
        in_b = k in b
        in_n = k in n
        bv = b.get(k, None)
        nv = n.get(k, None)
        if not in_b and in_n:
            status = 'added'
        elif in_b and not in_n:
            status = 'removed'
        elif bv != nv:
            status = 'changed'
        else:
            status = 'unchanged'
        rows.append({'key': k, 'base': bv, 'new': nv, 'status': status})
    return rows


def snapshot_settings_used(frozen_doc: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    """Build the exact `settings_used` dict logged by a run.

    Any explicit runtime value passed in `overrides` replaces the loaded value so that if code
    accidentally diverges from the frozen file, `verify_run_settings` catches it immediately.
    """
    used = {k: frozen_doc.get(k) for k in CORE_RECIPE_KEYS}
    for k, v in overrides.items():
        used[k] = v
    return used


def verify_run_settings(
    run_record: dict[str, Any],
    expected_frozen_path: Path | str | None = None,
    allowed_overrides: dict[str, Any] | None = None,
    context: str = '',
) -> None:
    """Strictly verify a run record's `settings_file`, `settings_sha256`, and `settings_used`.

    Raises SettingsMismatchError on ANY discrepancy. `allowed_overrides` is ONLY for controlled
    ablation arms (e.g. D3's `majority_side_placement=True` arm compared against a frozen file
    where `majority_side_placement=False`), and every allowed override must be explicitly declared
    by the caller.
    """
    ctx = f' [{context}]' if context else ''
    for req in ('settings_file', 'settings_sha256', 'settings_used'):
        if req not in run_record:
            raise SettingsMismatchError(f'Missing required key {req!r} in run record{ctx}')

    claimed_path = Path(run_record['settings_file'])
    target_path = Path(expected_frozen_path) if expected_frozen_path is not None else claimed_path
    if expected_frozen_path is not None and claimed_path.resolve() != target_path.resolve():
        raise SettingsMismatchError(
            f'Run claimed {claimed_path} but table requires {target_path}{ctx}'
        )

    frozen_doc, actual_sha = load_frozen_settings(target_path)
    if run_record['settings_sha256'] != actual_sha:
        raise SettingsMismatchError(
            f'SHA-256 mismatch{ctx}: run logged {run_record["settings_sha256"]}, '
            f'file {target_path} has {actual_sha}'
        )

    expected_recipe = extract_recipe_values(frozen_doc)
    used = run_record['settings_used']
    if not isinstance(used, dict):
        raise SettingsMismatchError(f'`settings_used` is not a dict{ctx}')

    overrides = allowed_overrides or {}
    missing = [k for k in CORE_RECIPE_KEYS if k not in used]
    if missing:
        raise SettingsMismatchError(f'Missing core keys in settings_used{ctx}: {missing}')

    mismatches = []
    for k, val in used.items():
        if k in overrides:
            if val != overrides[k]:
                mismatches.append(f'{k}: logged={val!r} != expected_override={overrides[k]!r}')
            continue
        if k not in expected_recipe:
            mismatches.append(f'{k}: logged={val!r} not present in frozen file {target_path.name}')
            continue
        if val != expected_recipe[k]:
            mismatches.append(f'{k}: logged={val!r} != frozen={expected_recipe[k]!r}')

    if mismatches:
        raise SettingsMismatchError(
            f'Logged settings_used differ from {target_path.name}{ctx}: ' + '; '.join(mismatches)
        )


def create_r4a() -> dict[str, Any]:
    """Step D0: generate `frozen-settings-r4a.json` from Round 1's `frozen-settings.json`."""
    changes = {
        'placement_rule': '1c',
        'room_spacing_spring': 'home',
        'c3_undersupply_variant': 'top_up',
        'c3_trigger_rows_per_new_fine': 100.0,
        'rim_rule_1r_enabled': False,
        'consolidation_policy': 'operator_final_only',
        'keep_new_origin_cell_splits': True,
        'novelty_mode': 'gated_ood_ratio',
        'fit_all_margin': None,
        'majority_side_placement': False,
    }
    provenance = {
        'step': 'D0 (plan-local-surgery-round4-20261125.md)',
        'basis': (
            'Generated programmatically from Round 1 frozen-settings.json (unchanged: '
            'novelty_ood_ratio_threshold=1.15, overload_factor=2.0, min_group_size=30, '
            'novelty_cos1_percentile=1.0, chain_k=15, chain_radius_frac=0.45, '
            'spacing_gap=1.3, spacing_scale=1.5, spring_weight=1.0, target_room_size=10000, '
            'resplit_old_default=false) with Round 3 settled changes applied.'
        ),
        'r3_drift_audit': {
            'r3_file': str(R3_FROZEN),
            'r3_sha256': sha256_file(R3_FROZEN) if R3_FROZEN.exists() else None,
            'root_cause': (
                'No script in local_surgery_20261123/ generated frozen-settings-r3.json. '
                'After C4 finished (2026-11-25 05:22 UTC), the Round 3 executing agent hand-wrote '
                'frozen-settings-r3.json at 05:23 UTC from memory instead of copying Round 1 '
                'frozen-settings.json, dropping 8 unchanged Round 1 keys and typing '
                'novelty_ood_ratio_threshold=1.35 (instead of 1.15) and overload_factor=2.5 '
                '(instead of 2.0). C1-C5 all ran at 1.15/2.0 (hardcoded or read from Round 1 '
                'frozen-settings.json), whereas r3_c6_holdouts_and_sequence.py read '
                'frozen-settings-r3.json without checking it against Round 1, so C6 and C7 '
                'silently ran at 1.35/2.5.'
            ),
        },
    }
    doc, sha, diff_rows = create_frozen_settings(
        base_path=R1_FROZEN,
        out_path=R4A_FROZEN,
        changes=changes,
        version='round4a-intended-threshold-20261125',
        provenance=provenance,
    )
    # Also write an audit record under r4/d0_settings/d0_summary.json for r4_tables.py
    d0_dir = OUT / 'r4' / 'd0_settings'
    d0_dir.mkdir(parents=True, exist_ok=True)
    r1_doc = json.loads(R1_FROZEN.read_text())
    r3_doc = json.loads(R3_FROZEN.read_text())
    audit = {
        'r1_file': str(R1_FROZEN),
        'r1_sha256': sha256_file(R1_FROZEN),
        'r3_file': str(R3_FROZEN),
        'r3_sha256': sha256_file(R3_FROZEN),
        'r4a_file': str(R4A_FROZEN),
        'r4a_sha256': sha,
        'diff_r1_to_r4a': diff_rows,
        'diff_r1_to_r3': diff_settings(R1_FROZEN, R3_FROZEN),
        'r3_drift_keys': {
            'novelty_ood_ratio_threshold': {'r1': r1_doc['novelty_ood_ratio_threshold'], 'r3': r3_doc['novelty_ood_ratio_threshold'], 'r4a': doc['novelty_ood_ratio_threshold']},
            'overload_factor': {'r1': r1_doc['overload_factor'], 'r3': r3_doc['overload_factor'], 'r4a': doc['overload_factor']},
            'dropped_r1_keys_in_r3': sorted(set(extract_recipe_values(r1_doc).keys()) - set(extract_recipe_values(r3_doc).keys())),
        },
        'root_cause': provenance['r3_drift_audit']['root_cause'],
        'settings_file': str(R4A_FROZEN),
        'settings_sha256': sha,
        'settings_used': snapshot_settings_used(doc),
    }
    verify_run_settings(audit, R4A_FROZEN, context='d0_r4a_creation')
    (d0_dir / 'd0_summary.json').write_text(json.dumps(audit, indent=2) + '\n', encoding='utf-8')
    return audit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--create-r4a', action='store_true', help='Generate frozen-settings-r4a.json (Step D0)')
    args = ap.parse_args()
    if args.create_r4a:
        audit = create_r4a()
        print(f"Wrote {audit['r4a_file']} (sha256={audit['r4a_sha256']})")
        for row in audit['diff_r1_to_r4a']:
            if row['status'] != 'unchanged':
                print(f"  [{row['status']:9s}] {row['key']}: {row['base']!r} -> {row['new']!r}")
        print('Unchanged from Round 1:', [r['key'] for r in audit['diff_r1_to_r4a'] if r['status'] == 'unchanged'])


if __name__ == '__main__':
    main()
