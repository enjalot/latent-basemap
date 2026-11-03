"""Qualify every OpenAlex candidate on the retained control's common population.

The retained engines and their six qualified modules stay unchanged. This
supplement reuses already-qualified old query coordinates and common truth,
checks the production scoring kernels against an all-query scalar oracle,
and adds a fresh-opening gate for each exact candidate descriptor.
"""
import argparse
import math
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, guard, read, write, sha, now
from fresh_validation_math import Workflow, BUDGETS, REGISTRY_SHA, key, recipe_digest, upstream, subset_truth
from fresh_incumbent_evaluation import score
from scaled_math import view_scores

NREF = 217782
CODE = ['fresh_retained_candidates.py', 'fresh_incumbent_evaluation.py', 'score_math.py', 'scaled_math.py']


def validate_opening(w, contract):
    block = contract['incumbent_comparison']
    expected = {key(r): recipe_digest(r) for r in w.recipes if r['name'] == 'openalex'}
    assert expected and block.get('candidate_qualification_stages'), 'Every retained-control candidate requires common-population qualification'
    covered = {}
    for descriptor in block['candidate_qualification_stages']:
        root = Path(descriptor['path']); terminal = read(root/'terminal.json')
        assert terminal['status'] == 'complete' and terminal['summary_sha256'] == descriptor['summary_sha256']
        w.bind(root/'summary.json', descriptor['summary_sha256']); summary = read(root/'summary.json')
        assert summary['mode'] == 'development_canary' and not summary['fresh_queries_opened']
        p = root/'candidate-qualification.json'; w.bind(p, summary['candidate_qualification_sha256']); q = read(p)
        assert q['status'] == 'passed' and q['references'] == NREF and q['queries'] >= 16
        assert q['retained_catalog'] == block['catalog'] and q['reserved_registry_sha256'] == REGISTRY_SHA
        assert not q['scientific_comparisons'] and not q['fresh_queries_opened']
        for filename in CODE:
            path = str(Path(__file__).parent/filename)
            assert path in contract['implementation_bindings']
            w.bind(path, contract['implementation_bindings'][path])
            assert contract['implementation_bindings'][path] == q['qualified_code'][filename]
        for check in q['checks']:
            assert check['main_query_coordinates_bitexact'] and check['production_kernel_and_all_query_scalar_oracle_agree']
            assert check['maximum_scalar_score_error'] <= 1e-13
            covered[check['recipe_key']] = check['recipe_sha256']
    for k, digest in expected.items(): assert covered.get(k) == digest, 'Exact retained-control candidate descriptor was not qualified'


def scalar_oracle(reference, queries, truth, budgets, routes=None):
    """Full distances and scalar weighted credit, including omitted-view truth."""
    reference = np.asarray(reference, np.float64); queries = np.asarray(queries, np.float64)
    ip, ids, mass = truth; result = np.zeros((len(queries), len(budgets)))
    for q, point in enumerate(queries):
        guard()
        chosen = np.arange(len(reference)) if routes is None else np.flatnonzero(routes[0] == routes[1][q])
        if not len(chosen): continue
        diff = reference[chosen]-point
        distances = np.sqrt(np.einsum('ij,ij->i', diff, diff))
        inverse = np.full(len(reference), -1, np.int32); inverse[chosen] = np.arange(len(chosen))
        lo, hi = ip[q:q+2]; wanted = inverse[ids[lo:hi]]
        for j, requested in enumerate(budgets):
            budget = min(requested, len(chosen)); cutoff = np.partition(distances, budget-1)[budget-1]
            epsilon = 8*np.finfo(float).eps*max(1, cutoff)
            lower, upper = cutoff-epsilon, cutoff+epsilon
            inside = int(np.count_nonzero(distances <= lower)) if lower >= 0 else 0
            outer = int(np.count_nonzero(distances <= upper))
            assert inside <= budget <= outer and outer > inside
            border = (budget-inside)/(outer-inside)
            credits = []
            for position, weight in zip(wanted, mass[lo:hi]):
                if position < 0: continue
                distance = distances[position]
                credit = 1. if lower >= 0 and distance <= lower else border if distance <= upper else 0.
                credits.append(float(weight)*credit)
            result[q, j] = math.fsum(credits)/15
    return result


def fixture():
    points = np.zeros((32, 2)); queries = np.zeros((2, 2))
    truth = (np.array([0, 15, 30]), np.r_[np.arange(15), np.arange(17, 32)], np.ones(30))
    routes = (np.r_[np.zeros(16), np.ones(16)], np.array([0, 0]))
    out = scalar_oracle(points, queries, truth, [15, 250], routes)
    np.testing.assert_array_equal(out, [[15/16, 1], [0, 0]])
    return {'status': 'passed', 'all_coordinate_ties_fractional_credit': True, 'omitted_view_truth_stays_missed_global15_denominator': True}


def run(intent_name):
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); intent = read(H/intent_name)
    assert intent['status'] == 'common_population_candidate_qualification_not_nomination'
    base = Path(intent['main_intent']['path']); assert base.parent == H and sha(base) == intent['main_intent']['sha256']
    w = Workflow(base.name); assert w.mode == 'development_canary'
    w.bind(H/intent_name); write(out/'intent.json', intent); write(out/'fixtures.json', fixture())
    evaluation = H/w.intent['evaluation_stage']; upstream(w, evaluation)
    source = H/w.intent['source_stage']; upstream(w, source, allow_source_reuse=True)
    report = H/intent['main_canary_report_stage']; upstream(w, report)
    summary = read(report/'summary.json'); w.bind(report/'canary-qualification.json', summary['canary_qualification_sha256'])
    qualified = {c['recipe_key']: c for c in read(report/'canary-qualification.json')['checks']}
    cat = intent['retained_catalog']; w.bind(cat['path'], cat['sha256']); catalog = read(cat['path'])
    assert catalog['reference_rows'] == NREF and catalog['reserved_registry_sha256'] == REGISTRY_SHA
    for p, digest in catalog['bindings'].items(): w.bind(p, digest)
    # Bind the independent retained-engine audit and actual rebuilt-input sensitivity.
    for descriptor in intent['retained_qualifications']:
        w.bind(descriptor['path'], descriptor['sha256']); assert read(descriptor['path'])['status'] in ['complete', 'passed']
    oldcode = read(H/'code-v79/manifest.json')
    from fresh_incumbent_math import REQUIRED
    for filename in REQUIRED: w.bind(Path(__file__).parent/filename, oldcode[filename])
    positions = np.asarray(w.intent['development_query_positions'], np.int32)
    native = H/intent['common_truth_stage']; t = read(native/'terminal.json'); assert t['status'] == 'complete'
    w.bind(native/'summary.json', t['summary_sha256']); nr = read(native/'summary.json')
    assert nr['mode'] == 'development_canary' and nr['common_truth_bitexact']
    def oldarray(root, filename, summary=False):
        root = Path(root); rp = root/('summary.json' if summary else 'complete.json'); w.bind(rp); r = read(rp)
        return w.array({'path': str(root/filename), 'sha256': r['files'][filename]})
    np.testing.assert_array_equal(positions, oldarray(native, 'role-positions.i32.npy', True))
    np.testing.assert_array_equal(oldarray(native, 'query-family.npy', True), w.local_array(source/'openalex', 'query-family.npy'))
    truth_files = ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy']
    truth = tuple(oldarray(native, f, True) for f in truth_files)
    roles = H/'incumbent-roles-v2/openalex'
    whole_truth = subset_truth(*[oldarray(roles, f) for f in truth_files], positions)
    for a, b in zip(truth, whole_truth): np.testing.assert_array_equal(a, b)
    refs = oldarray(roles, 'original-reference-positions.i32.npy')
    assert len(refs) == len(np.unique(refs)) == NREF and refs.min() >= 0 and refs.max() < 262144
    records, values_by_case = [], {}
    for d in [2, 3]:
        case = f'openalex-{d}d'; retained = Path(catalog['controls'][str(d)])
        original = oldarray(retained.parent, retained.name, True)
        retained_points = original[NREF+positions]
        values, checks = score(original[:NREF], retained_points, truth)
        np.testing.assert_array_equal(values, oldarray(H/'incumbent-evaluation-v3'/case, 'retained-incumbent-recall.f64.npy')[positions])
        oracle = scalar_oracle(original[:NREF], retained_points, truth, BUDGETS)
        np.testing.assert_allclose(values, oracle, atol=1e-13, rtol=0)
        write(out/f'retained-{d}d-check.json', {'status': 'passed', 'checks': checks,
            'maximum_scalar_error': float(np.max(np.abs(values-oracle))), 'historical_scores_bitexact': True})
        recipes = sorted([r for r in w.recipes if r['name'] == 'openalex' and r['dimension'] == d], key=lambda r: r['kind'] != 'static')
        for recipe in recipes:
            guard(); k, label = key(recipe), recipe['label']; check = qualified[k]
            assert check['recipe_sha256'] == recipe_digest(recipe) and check['bit_exact'] and check['queries'] >= 16
            root = evaluation/case/label; er = w.receipt(root); assert er['development_coordinate_and_score_replay_bit_exact']
            queries = w.local_array(root, 'query-coordinates.f32.npy')
            original = w.array(recipe['reference_and_development_coordinates']); offset = recipe['development_query_slice'][0]
            np.testing.assert_array_equal(queries, original[offset+positions])
            reference = original[refs]; folder = out/case/label; folder.mkdir(parents=True)
            if recipe['kind'] == 'static':
                values, checks = score(reference, queries, truth)
                expected = scalar_oracle(reference, queries, truth, BUDGETS)
                historical = H/'incumbent-evaluation-v3'/case/(label+'-recall.f64.npy')
                historical_replay = historical.exists()
                if historical_replay: np.testing.assert_array_equal(values, oldarray(historical.parent, historical.name)[positions])
                fine_error = None
            else:
                assert recipe['kind'] == 'fine_parent_policy'
                route = w.local_array(root, 'route.u8.npy'); original_route = w.array(recipe['reference_and_development_route'])
                np.testing.assert_array_equal(route, original_route[262144+positions])
                reference_route = original_route[refs]
                fine, coverage, seen, checks = np.empty((len(queries), 2)), np.empty(len(queries)), np.zeros(len(queries), np.uint8), []
                for window in range(16):
                    qids = np.flatnonzero(route == window); selected = np.flatnonzero(reference_route == window)
                    if not len(qids): continue
                    fine[qids], coverage[qids], diagnostic = view_scores(selected, reference[selected], qids, queries[qids], *truth, global_references=NREF)
                    seen[qids] += 1; checks.append({'window': window, **diagnostic})
                assert np.all(seen == 1) and np.all(fine <= coverage[:, None]+1e-13)
                fine_oracle = scalar_oracle(reference, queries, truth, [15, 250], (reference_route, route))
                np.testing.assert_allclose(fine, fine_oracle, atol=1e-13, rtol=0)
                fine_error = float(np.max(np.abs(fine-fine_oracle)))
                values, expected = np.empty((len(queries), 4)), np.empty((len(queries), 4))
                for j, budget in enumerate(BUDGETS):
                    level = recipe['policy'][str(budget)]
                    if level == 'exclusive_fine':
                        values[:, j], expected[:, j] = fine[:, [15, 250].index(budget)], fine_oracle[:, [15, 250].index(budget)]
                    else: values[:, j], expected[:, j] = [v[:, j] for v in values_by_case[(case, level)]]
                for filename, a in [('fine-recall.f64.npy', fine), ('source-coverage.f64.npy', coverage)]: np.save(folder/filename, a)
                historical_replay = False
            np.testing.assert_allclose(values, expected, atol=1e-13, rtol=0)
            for filename, a in [('recall.f64.npy', values), ('scalar-oracle-recall.f64.npy', expected)]: np.save(folder/filename, a)
            error = float(np.max(np.abs(values-expected)))
            record = {'status': 'complete', 'utc': now(), 'recipe_key': k, 'recipe_sha256': recipe_digest(recipe), 'references': NREF,
                'queries': len(positions), 'main_query_coordinates_bitexact': True, 'production_kernel_and_all_query_scalar_oracle_agree': True,
                'maximum_scalar_score_error': error, 'maximum_fine_scalar_error': fine_error, 'checks': checks,
                'historical_static_scores_replayed_when_available': historical_replay,
                'files': {p.name: sha(p) for p in folder.glob('*.npy')}}
            write(folder/'complete.json', record); records.append(record); values_by_case[(case, label)] = (values, expected)
    write(out/'candidate-qualification.json', {'status': 'passed', 'utc': now(), 'references': NREF, 'queries': len(positions),
        'checks': [{k: r[k] for k in ['recipe_key', 'recipe_sha256', 'main_query_coordinates_bitexact', 'production_kernel_and_all_query_scalar_oracle_agree', 'maximum_scalar_score_error']} for r in records],
        'retained_catalog': cat, 'reserved_registry_sha256': REGISTRY_SHA,
        'qualified_code': {filename: sha(Path(__file__).parent/filename) for filename in CODE},
        'scientific_comparisons': False, 'fresh_queries_opened': False})
    write(out/'bindings.json', w.bindings)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'mode': 'development_canary', 'seconds': time.monotonic()-tick,
        'recipes': len(records), 'queries': len(positions), 'references': NREF, 'verified_bindings': len(w.bindings),
        'candidate_qualification_sha256': sha(out/'candidate-qualification.json'), 'bindings_sha256': sha(out/'bindings.json'),
        'retained_engines_unchanged': True, 'common_truth_and_query_roles_replayed': True, 'fresh_queries_opened': False,
        'scope': 'Implementation qualification only, no means/ranking/bootstrap or candidate nomination. New exact descriptors need their own supplement before retained-control comparison on fresh queries.'})


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--intent-name', required=True)
    with threadpool_limits(limits=2): run(p.parse_args().intent_name)
