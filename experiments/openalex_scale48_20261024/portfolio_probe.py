"""Source-only algorithm portfolio over already frozen owner-tree proposals."""
from .common import *
from .adaptive_reference_core import allocate
import numpy as np
import itertools
import time
import sys


def combine(families):
    names = list(families)
    assert names and len({len(families[k]) for k in names}) == 1
    result = []
    for i, root in enumerate(families[names[0]]):
        options = []
        for name in names:
            record = families[name][i]
            assert record['parent'] == root['parent'] and record['population'] == root['population']
            for j, option in enumerate(record['options']):
                options.append(dict(option, family=name, original_option=j))
        result.append(dict(parent=root['parent'], population=root['population'], options=options))
    return result


def qualify():
    rng = np.random.default_rng(7024)
    checks = []
    for repeat in range(24):
        families = {}
        for family in ['metis', 'pagerank']:
            families[family] = [dict(parent=i, population=10, options=[
                dict(loss_sum=0., loading_benefit_sum=0),
                *[dict(loss_sum=float(rng.integers(0, 7)), loading_benefit_sum=int(rng.integers(1, 70)))
                  for _ in range(2)]]) for i in range(3)]
        records = combine(families); n = 30; quantum = 1/30
        for units in [0, 2, 5, 9]:
            budget = units*quantum; decision = allocate(records, n, budget, quantum)
            brute = max(sum(r['options'][j]['loading_benefit_sum'] for r, j in zip(records, choices))
                for choices in itertools.product(range(6), repeat=3)
                if sum(r['options'][j]['loss_sum'] for r, j in zip(records, choices)) <= units)
            assert decision['loading_reduction'] == brute/n
            singles = [allocate(v, n, budget, quantum)['loading_reduction'] for v in families.values()]
            assert decision['loading_reduction'] >= max(singles)
            for record, choice in zip(records, decision['choices']):
                option = record['options'][choice]
                original = families[option['family']][record['parent']]['options'][option['original_option']]
                assert all(option[k] == v for k, v in original.items())
            checks.append(dict(repeat=repeat, capacity=units, benefit=brute))
    write(ROOT/'reports/portfolio-probe-qualification-v1.json', dict(status='passed',
        exhaustive_multiple_choice_oracles=len(checks), superset_dominates_each_source_proxy=True,
        original_candidate_mapping_exact=True, qualification_scope='Allocator and candidate identity; no query-quality guarantee.',
        core=bind(Path(__file__)), allocator=bind(Path(__file__).with_name('adaptive_reference_core.py')),
        completed_utc=now()))


def run(registration):
    start = time.monotonic(); rp = Path(registration); reg = read(rp)
    qp = Path(reg['qualification']); q = read(qp)
    assert q['status'] == 'passed' and q['core'] == bind(Path(__file__))
    assert q['allocator'] == bind(Path(__file__).with_name('adaptive_reference_core.py'))
    families = {}; parent = None
    for name, binding in reg['statistics'].items():
        assert bind(binding['path']) == binding
        data = read(binding['path']); assert data['status'] == 'complete'
        assert data['reference_only_proposals_and_selection'] and not data['query_coordinates_read_by_proposals']
        if parent is None:
            parent = data['parent_fit']
        assert data['parent_fit'] == parent == reg['parent']
        families[name] = data['records']
    names = list(families); n = sum(r['population'] for r in families[names[0]])
    assert n == reg['reference_count']
    witnesses = []
    for i, root in enumerate(families[names[0]]):
        assert root['parent'] == i
        assert bind(root['arrays']['path']) == root['arrays']
        with np.load(root['arrays']['path']) as a:
            for family in names[1:]:
                record = families[family][i]
                assert record['source_graph'] == root['source_graph']
                for key in ['score_sum', 'population', 'lower', 'upper', 'prefix_width']:
                    assert record['nodes'][0][key] == root['nodes'][0][key]
                assert bind(record['arrays']['path']) == record['arrays']
                with np.load(record['arrays']['path']) as b:
                    for key in ['rows', 'rows_0', 'coordinates_0', 'source_recall_0']:
                        np.testing.assert_array_equal(a[key], b[key])
        witnesses.append(i)
    records = combine(families); original_loading = sum(r['population']**2 for r in records)/n
    arms = []
    for arm, budget in reg['arms'].items():
        single = {name: allocate(value, n, budget, reg['loss_quantum']) for name, value in families.items()}
        decision = allocate(records, n, budget, reg['loss_quantum'])
        assert decision['loading_reduction'] >= max(d['loading_reduction'] for d in single.values())
        best_single_loading = original_loading-max(d['loading_reduction'] for d in single.values())
        loading = original_loading-decision['loading_reduction']
        improvement = 1-loading/best_single_loading
        selected = []
        for record, choice in zip(records, decision['choices']):
            option = record['options'][choice]
            selected.append(dict(parent=record['parent'], family=option['family'], original_option=option['original_option']))
        eligible = budget > 0 and improvement >= reg['proxy_admission']['minimum_additional_loading_reduction']
        arms.append(dict(arm=arm, budget=budget, portfolio=decision, selected=selected,
            single_family_allocations=single, original_reference_weighted_loading=original_loading,
            best_single_reference_weighted_loading=best_single_loading, portfolio_reference_weighted_loading=loading,
            additional_relative_loading_reduction=improvement, proxy_admission_passed=eligible))
    out = Path(reg['output'])
    write(out, dict(status='complete', registration=bind(rp), qualification=bind(qp),
        all_owner_roots_replayed_bitwise=witnesses, arms=arms,
        query_coordinates_read=False, query_truth_read=False, query_outcomes_used_for_owner_selection=False,
        interpretation='A source-only candidate-superset screen. Better reference-weighted loading at the same source proxy loss is not a claim about independent-query recall or query loading. Passing arms still require frozen geometry, routing and paired public evaluation.',
        source=bind(Path(__file__)), elapsed_seconds=time.monotonic()-start, completed_utc=now()))
    print(json.dumps([dict(arm=a['arm'], additional_loading_reduction=a['additional_relative_loading_reduction'],
                          admitted=a['proxy_admission_passed']) for a in arms]), flush=True)


if __name__ == '__main__':
    {'qualify': qualify, 'run': run}[sys.argv[1]](*sys.argv[2:])
