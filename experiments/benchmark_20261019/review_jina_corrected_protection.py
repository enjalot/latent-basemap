"""Independently verify source-row protection after the Pile family repair."""
import json
from pathlib import Path

import numpy as np

from .review_jina_pile_repair import ROOT, binding, sha


def main():
    directory = ROOT / 'datasets/jina-multilingual/identity/family-corrected-v4'
    derivative_path = directory / 'derivation-receipt.json'
    union_path = directory / 'protected-family-key-union-receipt-v4.json'
    derivative, union = json.loads(derivative_path.read_text()), json.loads(union_path.read_text())
    assert sha(derivative_path) == 'd357e30569c3a0a3d9d6452c43907589adb37c761032f373f10aab3e09e1e94a'
    assert sha(union_path) == '5aeb48a1e2ed6070bedeeb261a982ee73e5b38df9c0d2e109f211e132b146fe1'
    audited = ROOT / 'reports/jina-pile-family-repair-manager-audit-v1.json'
    audit = json.loads(audited.read_text())
    assert audit['status'] == 'passed'
    current = derivative['corrected_family_sidecar']
    assert sha(current['path']) == current['sha256'] == audit['corrected_sidecar']['sha256']
    families = np.load(current['path'], mmap_mode='r', allow_pickle=False)
    assert families.shape == (30_000_000,) and families.dtype == np.dtype('V16')
    prior = json.loads((ROOT / 'datasets/jina-multilingual/roles-rowwise-v2/manifest.json').read_text())
    historical = prior['identity_audit']['protected_exclusions']
    bound_selectors = {historical['path']: historical['sha256']}
    bound_selectors.update({x['path']: x['sha256'] for x in historical['additional_paths']})
    # R0171 was previously protected through its exact-text external-key edge.
    # The registered source selector now also directly seeds its repaired family.
    r0171 = ROOT / 'datasets/jina-multilingual/identity/shared-protection-bridge-v1/r0171-protected-source-rows.u64.npy'
    old_r0171 = next(x for x in prior['identity_audit']['sidecars'] if x['path'] == str(r0171))
    assert old_r0171['sha256'] == '8286218e0fb0a5bab78611339604d30b6e100c24e9e7fb708ab6932920520044'
    bound_selectors[str(r0171)] = old_r0171['sha256']
    entries = derivative['protected_source_rows']['selectors']
    assert {x['path']: x['sha256'] for x in entries} == bound_selectors
    rows = []
    for entry in entries:
        assert sha(entry['path']) == entry['sha256']
        values = np.load(entry['path'], allow_pickle=False)
        assert values.ndim == 1 and values.dtype.kind in 'iu'
        assert len(values) == entry['rows'] and int(values.max()) < len(families)
        rows.append(values.astype(np.int64))
    selected = np.unique(np.concatenate(rows))
    assert len(selected) == derivative['protected_source_rows']['unique_count'] == 299_528
    keys = np.unique(families[selected])
    assert len(keys) == derivative['protected_family_keys']['unique_count'] == 279_869
    assert sha(derivative['protected_family_keys']['path']) == derivative['protected_family_keys']['sha256']
    assert np.array_equal(keys, np.load(derivative['protected_family_keys']['path'], allow_pickle=False))
    external = prior['identity_audit']['external_protected_keys']['families']['family']
    assert external['path'] == union['shared_fineweb_rpj_keys']['path']
    assert sha(external['path']) == external['sha256'] == union['shared_fineweb_rpj_keys']['sha256']
    expected = np.unique(np.concatenate([keys, np.load(external['path'], allow_pickle=False)]))
    expected = expected[expected != np.void(bytes(16))]
    assert len(expected) == union['merged_keys']['count'] == 364_459
    assert sha(union['merged_keys']['path']) == union['merged_keys']['sha256']
    assert np.array_equal(expected, np.load(union['merged_keys']['path'], allow_pickle=False))
    spec_path = ROOT / 'jobs/specs/jina-multilingual-roles-rowwise-v3.json'
    spec = json.loads(spec_path.read_text())
    assert spec['seed'] == 20261019
    assert spec['identity_array_paths']['family'] == current['path']
    assert spec['protected_family_key_arrays']['family'] == union['merged_keys']['path']
    assert set([spec['protected_rows_path'], *spec['additional_protected_rows_paths']]) == set(bound_selectors)
    result = {'schema': 'jina-corrected-family-protection-independent-review-v1', 'status': 'passed', 'failures': [],
              'family_repair_audit': binding(audited), 'derivative_receipt': binding(derivative_path),
              'protected_union_receipt': binding(union_path), 'allocation_spec': binding(spec_path),
              'old_selector_bindings_preserved': bound_selectors, 'corrected_family_sidecar': current,
              'historical_source_rows': len(selected), 'recomputed_historical_family_keys': len(keys),
              'recomputed_union_family_keys': len(expected), 'protected_union_matches_exactly': True,
              'vectors_or_outcomes_opened': False, 'reviewer': binding(Path(__file__).resolve())}
    out = ROOT / 'reports/jina-corrected-family-protection-manager-audit-v1.json'
    if out.exists():
        raise FileExistsError(out)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'status': 'passed', 'output': binding(out)}))


if __name__ == '__main__':
    main()
