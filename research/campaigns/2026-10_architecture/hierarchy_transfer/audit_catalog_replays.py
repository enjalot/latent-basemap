"""Audit a completed catalog against every exact old-query qualification."""
import argparse
import os
from pathlib import Path
import time
from threadpoolctl import threadpool_limits
from common import H, guard, read, write, sha, now
from audit_validation_preparation import Audit
from fresh_validation_math import key, recipe_digest


def run(intent_name):
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); a = Audit()
    intent_path = H/intent_name; a.bind(intent_path); intent = read(intent_path)
    root, summary = a.stage(intent['catalog_stage'])
    a.bind(root/'catalog.json', summary['catalog_sha256'])
    catalog = read(root/'catalog.json')
    assert not catalog['pending']
    for p, digest in catalog['bindings'].items(): a.bind(p, digest)
    expected = {key(r): recipe_digest(r) for r in catalog['recipes']}
    composites = {key(r) for r in catalog['recipes'] if r.get('composition')}
    assert len(expected) == intent['expected_unique_recipes'] == len(catalog['recipes'])
    covered, checks, source_queries, nn = {}, 0, 0, []
    for name in intent['source_stages']:
        guard(); root, s = a.stage(name)
        assert s['mode'] == 'development_canary' and not s['fresh_vectors_source_truth_opened']
        a.bind(root/'bindings.json', s['bindings_sha256'])
        for p, digest in read(root/'bindings.json').items(): a.bind(p, digest)
        for panel in s['populations']:
            dest = root/panel['name']; a.bind(dest/'complete.json', panel['receipt_sha256'])
            record = a.receipt(dest); source_queries += record['queries']
            for p in dest.rglob('complete.json'):
                r = a.receipt(p.parent); qualification = r.get('qualification', {})
                if 'min_recall' in qualification: nn.append(qualification['min_recall'])
                elif 'minimum_recall' in qualification: nn.append(qualification['minimum_recall'])
    for name in intent['report_stages']:
        guard(); root, s = a.stage(name)
        assert s['mode'] == 'development_canary' and not s['fresh_quality_opened']
        a.bind(root/'bindings.json', s['bindings_sha256'])
        for p, digest in read(root/'bindings.json').items(): a.bind(p, digest)
        a.bind(root/'canary-qualification.json', s['canary_qualification_sha256'])
        q = read(root/'canary-qualification.json')
        assert q['status'] == 'passed' and not q['fresh_queries_opened'] and not q['scientific_comparisons']
        for check in q['checks']:
            assert check['bit_exact'] and check['queries'] == intent['old_queries_per_recipe']
            assert expected[check['recipe_key']] == check['recipe_sha256']
            if check['recipe_key'] in composites:
                a.bind(Path(__file__).parent/'fresh_static_composition.py', check['composition_code_sha256'])
            if check['recipe_key'] in covered: assert covered[check['recipe_key']] == check['recipe_sha256']
            covered[check['recipe_key']] = check['recipe_sha256']; checks += 1
    assert covered == expected and checks == intent['expected_replay_cases_including_overlap']
    assert source_queries == intent['expected_source_queries']
    assert nn and min(nn) >= .98
    write(out/'qualified-recipes.json', covered); write(out/'bindings.json', a.bindings)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
        'catalog_stage': intent['catalog_stage'], 'unique_recipe_descriptors_qualified': len(covered),
        'recipe_replay_cases_including_parent_overlap': checks, 'old_queries_per_recipe': intent['old_queries_per_recipe'],
        'source_queries_including_repeated_replays': source_queries, 'NN30_witness_qualifications': len(nn),
        'minimum_NN30_witness_recall': min(nn), 'verified_bindings': len(a.bindings),
        'bindings_sha256': sha(out/'bindings.json'), 'files': {'qualified-recipes.json': sha(out/'qualified-recipes.json')},
        'source_truth_cohorts_routes_coordinates_and_scores_bit_exact': True,
        'catalog_is_not_final_nomination': True, 'fresh_vectors_source_truth_quality_opened': False})


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--intent-name', required=True)
    with threadpool_limits(limits=2): run(p.parse_args().intent_name)
