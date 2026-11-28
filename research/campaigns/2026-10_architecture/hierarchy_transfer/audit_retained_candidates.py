"""Audit exact retained-population candidate qualification and its opening gate."""
import argparse
import copy
import os
from pathlib import Path
import time
from types import SimpleNamespace
import numpy as np
from common import H, read, write, sha, now, guard
from audit_validation_preparation import Audit
from fresh_validation_math import key, recipe_digest
from fresh_retained_candidates import CODE, validate_opening


def run(stage):
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); a = Audit()
    root, summary = a.stage(stage)
    assert summary['mode'] == 'development_canary' and not summary['fresh_queries_opened']
    a.bind(root/'bindings.json', summary['bindings_sha256'])
    for p, digest in read(root/'bindings.json').items(): a.bind(p, digest)
    a.bind(root/'candidate-qualification.json', summary['candidate_qualification_sha256'])
    qualification = read(root/'candidate-qualification.json')
    assert qualification['status'] == 'passed' and qualification['references'] == 217782
    assert not qualification['scientific_comparisons'] and not qualification['fresh_queries_opened']
    intent = read(root/'intent.json'); a.bind(root/'intent.json')
    base = intent['main_intent']; a.bind(base['path'], base['sha256'])
    catalog_descriptor = read(base['path'])['catalog']
    a.bind(catalog_descriptor['path'], catalog_descriptor['sha256'])
    catalog = read(catalog_descriptor['path'])
    expected = {key(r): r for r in catalog['recipes'] if r['name'] == 'openalex'}
    seen, cells, historical = set(), 0, 0
    for c in qualification['checks']:
        guard(); k = c['recipe_key']; assert k in expected and k not in seen; seen.add(k)
        recipe = expected[k]; assert recipe_digest(recipe) == c['recipe_sha256']
        folder = root/f"openalex-{recipe['dimension']}d"/recipe['label']; r = a.receipt(folder)
        assert r['recipe_sha256'] == c['recipe_sha256'] and r['queries'] == 16 and r['references'] == 217782
        values, oracle = [a.array(folder, f) for f in ['recall.f64.npy', 'scalar-oracle-recall.f64.npy']]
        assert values.shape == oracle.shape == (16, 4)
        np.testing.assert_allclose(values, oracle, atol=1e-13, rtol=0)
        assert float(np.max(abs(values-oracle))) == c['maximum_scalar_score_error'] == r['maximum_scalar_score_error']
        assert c['production_kernel_and_all_query_scalar_oracle_agree'] and c['main_query_coordinates_bitexact']
        if recipe['kind'] == 'fine_parent_policy':
            fine, cover = a.array(folder, 'fine-recall.f64.npy'), a.array(folder, 'source-coverage.f64.npy')
            assert np.all(fine <= cover[:, None]+1e-13)
            for j, b in enumerate([15, 250, 2000, 16000]):
                level = recipe['policy'][str(b)]
                expected_values = fine[:, [15, 250].index(b)] if level == 'exclusive_fine' else a.array(folder.parent/level, 'recall.f64.npy')[:, j]
                np.testing.assert_array_equal(values[:, j], expected_values)
        historical += int(r['historical_static_scores_replayed_when_available']); cells += values.size
    assert seen == set(expected) and len(seen) == summary['recipes']
    for d in [2, 3]:
        p = root/f'retained-{d}d-check.json'; a.bind(p); r = read(p)
        assert r['status'] == 'passed' and r['historical_scores_bitexact'] and r['maximum_scalar_error'] <= 1e-13
    from fresh_incumbent_math import REQUIRED
    manifest = read(H/'code-v79/manifest.json'); a.bind(H/'code-v79/manifest.json')
    for f in REQUIRED: a.bind(Path(__file__).parent/f, manifest[f])
    contract = {'incumbent_comparison': {'catalog': qualification['retained_catalog'],
        'candidate_qualification_stages': [{'path': str(root), 'summary_sha256': sha(root/'summary.json')}]},
        'implementation_bindings': {str(Path(__file__).parent/f): qualification['qualified_code'][f] for f in CODE}}
    w = SimpleNamespace(recipes=list(expected.values()), bind=a.bind)
    validate_opening(w, contract)
    negatives = []
    for name in ['missing_qualification', 'unqualified_exact_recipe', 'different_retained_catalog', 'different_implementation']:
        altered = copy.deepcopy(contract); altered_w = SimpleNamespace(recipes=copy.deepcopy(w.recipes), bind=a.bind)
        if name == 'missing_qualification': altered['incumbent_comparison']['candidate_qualification_stages'] = []
        elif name == 'unqualified_exact_recipe': altered_w.recipes[0]['label'] += '_unqualified'
        elif name == 'different_retained_catalog': altered['incumbent_comparison']['catalog']['sha256'] = '0'*64
        else: altered['implementation_bindings'][str(Path(__file__).parent/CODE[0])] = '0'*64
        try: validate_opening(altered_w, altered)
        except AssertionError: negatives.append({'case': name, 'rejected': True})
        else: raise AssertionError('Opening gate accepted '+name)
    write(out/'gate-checks.json', {'qualified_exact_candidates_accepted': True, 'negative_checks': negatives})
    write(out/'bindings.json', a.bindings)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
        'qualification_stage': stage, 'qualification_summary_sha256': sha(root/'summary.json'),
        'recipes': len(seen), 'queries': 16, 'common_references': 217782, 'oracle_score_cells': cells,
        'historical_static_replays': historical, 'retained_controls_checked': 2,
        'qualified_opening_gate_accepted': True, 'negative_gate_checks': len(negatives),
        'retained_six_engines_unchanged': True, 'verified_bindings': len(a.bindings),
        'bindings_sha256': sha(out/'bindings.json'), 'gate_checks_sha256': sha(out/'gate-checks.json'),
        'fresh_roles_closed': True, 'scientific_comparisons': False,
        'scope': 'Artifact, oracle-score, composition, and opening-gate audit. No ranking, nomination, or fresh quality.'})


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--stage', required=True)
    run(p.parse_args().stage)
