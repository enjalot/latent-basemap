"""Whole frozen campaign closure and independent decision-ledger verification.

Runs only after the complete final assessment. It changes no scientific rule,
recomputes no interval family, and retains all candidates and scope gaps.
"""
import argparse
from collections import Counter
import copy
import csv
import json
import math
import os
from pathlib import Path
import time

import numpy as np
from common import H, alive, guard, now, read, sha, write


class Audit:
    def __init__(self):
        self.bindings = {}

    def bind(self, path, expected=None):
        path = Path(path)
        if str(path) not in self.bindings:
            self.bindings[str(path)] = sha(path)
        value = self.bindings[str(path)]
        if expected is not None:
            assert value == expected, str(path)
        return value

    def stage(self, name):
        root = H/name
        self.bind(root/'terminal.json')
        terminal = read(root/'terminal.json')
        assert terminal['status'] == 'complete'
        assert terminal['returncode'] == 0 and terminal['worker_exited']
        self.bind(root/'summary.json', terminal['summary_sha256'])
        summary = read(root/'summary.json')
        if 'bindings_sha256' in summary:
            self.bind(root/'bindings.json', summary['bindings_sha256'])
            for p, digest in read(root/'bindings.json').items():
                self.bind(p, digest)
        for field in ['files', 'figures']:
            for p, digest in summary.get(field, {}).items():
                self.bind(root/p, digest)
        return root, summary, terminal


def identity(check):
    return check['kind'], json.dumps(check['identity'], sort_keys=True)


def verify_decision(record, rule, metrics, result):
    """Reconstruct every check from raw report cells, independently of decide()."""
    for field in ['name', 'dimension', 'references', 'budgets']:
        assert record[field] == rule[field]
    candidate = rule['candidate']
    assert result['candidate'] == candidate
    expected, gaps = {}, []

    def add(kind, item, state, observed=None, threshold=None):
        cell = dict(kind=kind, identity=item, state=state,
                    observed=observed, threshold=threshold)
        k = identity(cell)
        assert k not in expected
        expected[k] = cell

    def threshold(value, limit, direction):
        assert math.isfinite(value) and math.isfinite(limit)
        return 'meets' if (value >= limit if direction == 'minimum' else value <= limit) else 'does_not_meet'

    columns = {(c['candidate'], c['control'], c['budget']): (i, c)
               for i, c in enumerate(record['contrasts'])}
    assert len(columns) == len(record['contrasts'])
    required = {(candidate, c['control'], c['budget']) for c in rule['contrasts']}
    assert {k for k in columns if k[0] == candidate} <= required
    cohort = rule['cohort_guard']
    assert set(record['cohorts']) <= set(cohort['axes'])
    for axis in cohort['axes']:
        if axis not in record['cohorts']:
            add('cohort_axis', axis, 'unassessable')
            continue
        groups = record['cohorts'][axis]['groups']
        assert sum(g['queries'] for g in groups.values()) == record['queries']
        eligible = 0
        for label, group in groups.items():
            assert group['eligible'] == (group['queries'] >= cohort['minimum_queries'])
            assert len(group['delta_means']) == len(columns)
            if group['eligible']:
                eligible += 1
            else:
                gaps.append(dict(kind='cohort_below_minimum_queries', axis=axis,
                                 group=label, queries=group['queries']))
        add('cohort_axis', axis, 'meets' if eligible else 'unassessable',
            eligible, 'at least one eligible group')
    for spec in rule['contrasts']:
        k = (candidate, spec['control'], spec['budget'])
        item = list(k)
        if k not in columns:
            add('conditional_interval', item, 'unassessable')
            continue
        i, contrast = columns[k]
        limit = spec['minimum_delta']
        assert contrast['minimum_delta'] == limit
        lo, hi = contrast['conditional_family_adjusted95_percentile_interval']
        assert -1 <= lo <= hi <= 1
        assert contrast['clears_frozen_conditional_margin'] == (lo >= limit)
        strict = spec['comparison'] == 'lower_bound_gt'
        assert spec['comparison'] in ['lower_bound_ge', 'lower_bound_gt']
        meets = lo > limit if strict else lo >= limit
        fails = hi <= limit if strict else hi < limit
        state = 'meets' if meets else 'does_not_meet' if fails else 'unresolved_interval'
        add('conditional_interval', item, state, [lo, hi],
            {'minimum_delta': limit, 'comparison': spec['comparison']})
        value = contrast['loss_fraction']; limit = rule['maximum_query_loss_fraction']
        add('query_loss_fraction', item, threshold(value, limit, 'maximum'), value, limit)
        for axis in cohort['axes']:
            for label, group in record['cohorts'].get(axis, {}).get('groups', {}).items():
                if group['eligible']:
                    value = group['delta_means'][i]; limit = cohort['minimum_descriptive_delta']
                    add('descriptive_cohort_retention', item+[axis, label],
                        threshold(value, limit, 'minimum'), value, limit)
    transitions = {(t['from_budget'], t['to_budget']): t
                   for t in record['transitions'].get(candidate, [])}
    assert len(transitions) == len(record['transitions'].get(candidate, []))
    for pair in zip(rule['budgets'][:-1], rule['budgets'][1:]):
        if pair not in transitions:
            add('transition', list(pair), 'unassessable')
            continue
        t = transitions[pair]
        for field, check, bound, direction in [
                ('loss_fraction', 'transition_loss_fraction', 'maximum_loss_fraction', 'maximum'),
                ('delta_mean', 'transition_mean_delta', 'minimum_mean_delta', 'minimum')]:
            value = t[field]; limit = rule['transition_guard'][bound]
            add(check, list(pair), threshold(value, limit, direction), value, limit)
    for metric, limit in rule['cost_limits'].items():
        value = metrics.get(metric)
        state = 'unassessable' if value is None else threshold(value, limit, 'maximum')
        add('lifecycle_cost', metric, state, value, limit)
    actual = {identity(c): c for c in result['checks']}
    assert len(actual) == len(result['checks']) and actual == expected
    assert result['scope_gaps'] == gaps
    states = {c['state'] for c in expected.values()}
    status = ('does_not_meet_frozen_requirements' if 'does_not_meet' in states else
              'meets_assessed_frozen_requirements' if states == {'meets'} else 'not_established')
    assert result['status'] == status
    return len(expected)


def qualify():
    import qualify_fresh_decisions as fixtures
    production = fixtures.decide
    counts = Counter()

    def checked(record, rule, costs):
        result = production(record, rule, costs)
        counts['independently_verified_checks'] += verify_decision(record, rule, costs, result)
        counts['valid_fixture_decisions'] += 1
        if counts['valid_fixture_decisions'] == 1:
            for change in ['status', 'state', 'threshold', 'missing', 'duplicate']:
                bad = copy.deepcopy(result)
                if change == 'status': bad['status'] = 'not_established'
                elif change == 'state': bad['checks'][0]['state'] = 'unassessable'
                elif change == 'threshold': bad['checks'][-1]['threshold'] += 1
                elif change == 'missing': bad['checks'].pop()
                else: bad['checks'].append(copy.deepcopy(bad['checks'][0]))
                try:
                    verify_decision(record, rule, costs, bad)
                except AssertionError:
                    counts['malformed_ledger_rejections'] += 1
                else:
                    raise AssertionError('Accepted altered ledger: '+change)
        return result

    fixtures.decide = checked
    try:
        counts['existing_semantic_fixtures'] = len(fixtures.semantic_checks())
    finally:
        fixtures.decide = production
    assert counts['malformed_ledger_rejections'] == 5
    return dict(counts)


def export(path, rows):
    assert rows
    with path.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def run(recovered=False, audit_intent=None):
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); audit = Audit()
    intent_path = H/(audit_intent or ('final-fresh-closure-intent-v2.json' if recovered else 'final-fresh-closure-intent-v1.json'))
    audit.bind(intent_path); intent = read(intent_path)
    assert intent['status'] == 'post_assessment_audit_no_scientific_design_changes'
    assert intent['implementation_sha256'] == audit.bind(Path(__file__))
    for descriptor in intent['frozen_inputs'].values():
        audit.bind(descriptor['path'], descriptor['sha256'])
    write(out/'intent.json', intent)
    registration_path = H/'final-fresh-registration-v1.json'
    audit.bind(registration_path); registration = read(registration_path)
    aliases, replacement_tasks, failed_execution = {}, {}, []
    if recovered:
        amendment_path = H/'final-fresh-execution-amendment-v1.json'
        recovery_path = H/'final-fresh-recovery-registration-v1.json'
        audit.bind(amendment_path); audit.bind(recovery_path)
        amendment, recovery = read(amendment_path), read(recovery_path)
        assert amendment['status'] == 'frozen_source_recovery_before_retained_map_outcomes'
        assert amendment['read_fresh_map_quality_before_amendment'] is False
        assert recovery['amendment'] == {'path':str(amendment_path), 'sha256':sha(amendment_path)}
        aliases = amendment['stage_aliases']
        new_tasks = recovery['tasks']+[recovery['source_task']]
        assert len(new_tasks) == len(aliases) == 6
        for task in new_tasks:
            audit.bind(task['path'], task['sha256'])
            replacement_tasks[Path(task['path']).stem] = task
        assert set(replacement_tasks) == set(aliases.values())
        failed = H/'final-fresh-retained-source-v1'
        for field in ['failure_terminal','failure_log','source_only_diagnosis']:
            item = amendment[field]; audit.bind(item['path'], item['sha256'])
        terminal = read(failed/'terminal.json'); launch = read(failed/'launch.json')
        assert terminal['status'] == 'failed_or_interrupted' and not alive(launch['worker'])
        assert 'local source-search qualification failed' in (failed/'worker.log').read_text()
        assert read(amendment['source_only_diagnosis']['path'])['exact_search_passes_original_gate']
        failed_execution.append(dict(stage=failed.name, seconds=terminal['seconds'],
            status=terminal['status'], resources=terminal['resources'], worker_exit_verified=True,
            scope='Additional failed research search cost, retained separately from successful recovery.'))
    def location(name):
        return H/aliases.get(name, name)
    metadata = H/'final-fresh-nomination-metadata-check-v1.json'
    audit.bind(metadata, registration['metadata_check_sha256']); meta = read(metadata)
    for filename, digest in meta['files'].items(): audit.bind(H/filename, digest)
    specification = read(H/'final-fresh-assessment-v1.json')
    release = Path(meta['release_manifest']['path']).parent
    audit.bind(meta['release_manifest']['path'], meta['release_manifest']['sha256'])
    for name, digest in specification['implementation_bindings'].items():
        path = Path(name)
        if not path.is_absolute():
            assert path.name == name
            path = release/path
        audit.bind(path, digest)
    assert len(registration['tasks']) == 14 and sum(meta['contrast_counts'].values()) == 536
    stages, execution = {}, []
    for original in registration['tasks']:
        audit.bind(original['path'], original['sha256'])
        logical_name = Path(original['path']).stem
        registered = replacement_tasks[aliases[logical_name]] if logical_name in aliases else original
        guard(); path = Path(registered['path']); audit.bind(path, registered['sha256'])
        task = read(path); root, summary, terminal = audit.stage(task['name'])
        audit.bind(root/'launch.json'); launch = read(root/'launch.json')
        assert task['release_sha256'] == launch['release_sha256']
        if logical_name not in aliases:
            assert task['release_sha256'] == registration['release_manifest_sha256']
        assert launch['task_sha256'] == registered['sha256'] and not alive(launch['worker'])
        assert launch['absolute_deadline_timestamp'] == task['absolute_deadline_timestamp']
        assert launch['deadline_timestamp'] <= task['absolute_deadline_timestamp']
        resources = terminal['resources']
        assert resources['peak_group_RSS_bytes'] <= task['rss_gib']*2**30
        assert resources['sampled_aggregate_peak_bytes'] <= 96*2**30
        assert resources['minimum_available_host_bytes'] >= 16*2**30
        assert min(resources['minimum_free_bytes'].values()) >= 150*2**30
        assert resources['peak_GPU_bytes'] < 30000000000
        assert resources['last_allocated_campaign_bytes'] < 80*2**30
        execution.append(dict(stage=task['name'], original_logical_stage=logical_name, seconds=terminal['seconds'],
            summary_sha256=audit.bind(root/'summary.json'), resources=resources, worker_exit_verified=True))
        stages[logical_name] = summary
    for name in ['main-source', 'wide-source', 'retained-native', 'retained-source']:
        logical_name = f'final-fresh-{name}-v1'
        root = location(logical_name); summary = stages[logical_name]
        audit.bind(root/'final-assessment-design-check.json', summary['final_assessment_check_sha256'])
        audit.bind(root/'opening-gate.json')
        check, gate = read(root/'final-assessment-design-check.json'), read(root/'opening-gate.json')
        assert check['status'] == gate['status'] == 'passed' and gate['mode'] == 'fresh'
        assert check['utc'] <= gate['utc'] and check['reserved_vectors_read_by_this_check'] is False
        assert gate.get('fresh_vectors_read_before_this_receipt',
                        gate.get('fresh_vectors_read_before_gate')) is False
        assert check['assessment'] == {'path': str(H/'final-fresh-assessment-v1.json'),
                                      'sha256': meta['files']['final-fresh-assessment-v1.json']}
        assert check['engine_intent_sha256'] == summary['intent_sha256'] == gate['intent_sha256']
        assert gate['opening_contract']['sha256'] == meta['files']['final-fresh-opening-contract-v1.json']
        if recovered and name == 'retained-source':
            assert summary['execution_amendment'] == recovery['amendment'] == check['execution_amendment']
            assert summary['exact_local_source'] and summary['source_rebuild_qualified']
            engine = summary['amended_source_engine']; audit.bind(engine['path'], engine['sha256'])
            assert summary['amended_source_engine'] == check['amended_source_engine']
            assert len(summary['regions']) == 128 and sum(r['queries'] for r in summary['regions']) == 2048
            for region in summary['regions']:
                assert region['gate_passed'] and region['exact_source_quality']['gate_passed']
                if region['queries']:
                    for k in ['15','30']:
                        quality = region['exact_source_quality']['quality'][k]
                        assert quality['mean'] >= .995 and quality['p10'] >= .99
    source = H/'final-fresh-main-source-v1'
    for name in ['monet-clip512', 'monet-dino1536', 'openalex', 'jina-fineweb']:
        main, wide = source/name, H/'final-fresh-wide-source-v1'/name
        for filename in ['query-family.npy', 'query-rows.u32.npy']:
            audit.bind(main/filename); audit.bind(wide/filename)
            np.testing.assert_array_equal(np.load(main/filename), np.load(wide/filename))
    native = H/'final-fresh-retained-native-v1'
    for filename in ['query-family.npy', 'query-rows.u32.npy']:
        audit.bind(source/'openalex'/filename); audit.bind(native/filename)
        np.testing.assert_array_equal(np.load(source/'openalex'/filename), np.load(native/filename))
    final = location('final-fresh-assessment-v1'); summary = stages['final-fresh-assessment-v1']
    assert summary['assessment_sha256'] == meta['files']['final-fresh-assessment-v1.json']
    case_keys = {(c['block'], c['case']) for c in summary['cases']}
    expected = {(kind, case) for kind, block in specification['blocks'].items() for case in block['rules']}
    assert case_keys == expected and len(case_keys) == len(summary['cases']) == 26
    contrast_rows, decision_rows, check_rows, gap_rows, cost_rows = [], [], [], [], []
    totals = Counter()
    for entry in summary['cases']:
        guard(); kind, case = entry['block'], entry['case']; block = specification['blocks'][kind]
        folder = final/kind/case; audit.bind(folder/'complete.json', entry['receipt_sha256'])
        result = read(folder/'complete.json'); report_path = location(block['report_stage'])/case/'complete.json'
        audit.bind(report_path); record = read(report_path)
        assert result['status'] == record['status'] == 'complete' and record['mode'] == 'fresh'
        assert result['queries'] == record['queries'] == 2048
        for field in ['name', 'dimension', 'references']: assert result[field] == record[field]
        assert result['arithmetic_audit']['status'] == 'passed'
        assert result['arithmetic_audit']['contrasts'] == len(record['contrasts'])
        assert result['arithmetic_audit']['bootstrap_draws_independently_replayed'] == 5
        for metric in ['contrasts', 'cohort_delta_cells', 'cohort_map_mean_cells', 'transition_records',
                       'bootstrap_draws_independently_replayed', 'bootstrap_scalar_values']:
            totals[metric] += result['arithmetic_audit'][metric]
        assert {r['label'] for r in result['geometric_score_checks']} == set(record['maps'])
        for witness in result['geometric_score_checks']:
            assert witness['witnesses'] == specification['score_witness_positions']
            assert witness['maximum_error'] <= 1e-13
            assert witness['scalar_score_cells'] == 32*len(record['budgets'])
            totals['geometric_scalar_cells'] += witness['scalar_score_cells']
        prefix = dict(block=kind, case=case, references=record['references'], queries=record['queries'],
            source_protocol='amended_exact_local_source' if recovered and kind == 'retained' else 'original_frozen_source')
        for c in record['contrasts']:
            lo, hi = c['conditional_family_adjusted95_percentile_interval']
            contrast_rows.append(dict(**prefix, candidate=c['candidate'], control=c['control'], budget=c['budget'],
                delta_pp=100*c['delta'], ci_low_pp=100*lo, ci_high_pp=100*hi,
                minimum_delta_pp=100*c['minimum_delta'], clears_margin=c['clears_frozen_conditional_margin'],
                loss_fraction=c['loss_fraction'], original_family_size=len(record['contrasts'])))
        assert set(result['lifecycle_costs']) == set(record['maps']) == set(block['costs'][case])
        for label, costs in result['lifecycle_costs'].items():
            for deps, contributions, metric, field in [
                    ('query_dependencies_counted_once', 'query_contributions', 'query_placement_seconds', 'placement_seconds'),
                    ('scoring_dependencies_counted_once', 'scoring_contributions', 'query_scoring_seconds', 'score_seconds')]:
                assert len(costs[deps]) == len(set(costs[deps]))
                assert costs[deps] == [v['label'] for v in costs[contributions]]
                values = [v[field] for v in costs[contributions]]
                assert costs['metrics'][metric] == (None if any(v is None for v in values) else math.fsum(values))
            assert set(costs['unknown_metrics']) == {k for k, v in costs['metrics'].items() if v is None}
            for metric, value in costs['metrics'].items():
                cost_rows.append(dict(**prefix, recipe=label, metric=metric, value=value,
                                      unit=costs['metric_units'][metric], unknown=value is None))
            totals['recipe_lifecycle_records'] += 1
        rules = {r['candidate']: r for r in block['rules'][case]}
        assert {r['candidate'] for r in result['decisions']} == set(rules)
        assert len(result['decisions']) == len(rules)
        assert entry['decisions'] == [{k: d[k] for k in ['candidate', 'status']} for d in result['decisions']]
        for decision in result['decisions']:
            candidate = decision['candidate']
            totals['independent_decision_checks'] += verify_decision(record, rules[candidate],
                result['lifecycle_costs'][candidate]['metrics'], decision)
            counts = Counter(c['state'] for c in decision['checks'])
            decision_rows.append(dict(**prefix, candidate=candidate, status=decision['status'],
                checks=len(decision['checks']), failed=counts['does_not_meet'],
                unresolved=counts['unresolved_interval'], unassessable=counts['unassessable'],
                cohort_scope_gaps=len(decision['scope_gaps'])))
            for cell in decision['checks']:
                check_rows.append(dict(**prefix, candidate=candidate, kind=cell['kind'],
                    identity=json.dumps(cell['identity']), state=cell['state'],
                    observed=json.dumps(cell['observed']), threshold=json.dumps(cell['threshold'])))
            for gap in decision['scope_gaps']:
                gap_rows.append(dict(**prefix, candidate=candidate, **{('group_queries' if k == 'queries' else k): v
                    for k, v in gap.items()}))
    assert len(contrast_rows) == totals['contrasts'] == 536
    assert len(decision_rows) == 76 and totals['recipe_lifecycle_records'] == 142
    assert totals['geometric_scalar_cells'] == 19712
    for kind, count in meta['contrast_counts'].items():
        assert sum(row['block'] == kind for row in contrast_rows) == count
    files = {}
    for name, rows in [('all-frozen-contrasts.csv', contrast_rows), ('all-frozen-decisions.csv', decision_rows),
                       ('all-decision-checks.csv', check_rows), ('all-lifecycle-metrics.csv', cost_rows)]:
        export(out/name, rows); files[name] = sha(out/name)
    write(out/'all-scope-gaps.json', gap_rows); files['all-scope-gaps.json'] = sha(out/'all-scope-gaps.json')
    write(out/'execution-resources.json', execution); files['execution-resources.json'] = sha(out/'execution-resources.json')
    if recovered:
        write(out/'failed-execution-resources.json', failed_execution)
        files['failed-execution-resources.json'] = sha(out/'failed-execution-resources.json')
    write(out/'bindings.json', audit.bindings)
    write(out/'summary.json', dict(status='complete', utc=now(), seconds=time.monotonic()-tick,
        assessment_sha256=meta['files']['final-fresh-assessment-v1.json'],
        all14effective_tasks_and_worker_exits_verified=True, all4source_openings_checked=True,
        source_precision_amended=recovered, original_failed_source_retained=recovered,
        stage_aliases=aliases,
        shared_query_identity_verified=True, original_sampled_resource_caps_met=True,
        cases=26, candidate_cases=76, totals=dict(totals),
        decision_status_counts=dict(Counter(d['status'] for d in decision_rows)),
        verified_bindings=len(audit.bindings), bindings_sha256=sha(out/'bindings.json'), files=files,
        fresh_quality_opened=True, automatic_production_promotion=False,
        scope='Whole frozen comparison only. All case-family intervals and descriptive guards retain their original scope. No new pooled inference, recipe choice, threshold relaxation, full-corpus quality claim, or continuous-zoom guarantee. Resources are sampled; short peaks can be missed. Final visual inspection, scientific synthesis and campaign lease closure remain separate.'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--qualify', action='store_true')
    parser.add_argument('--recovered', action='store_true'); parser.add_argument('--audit-intent'); args = parser.parse_args()
    if args.qualify:
        print(json.dumps(qualify(), sort_keys=True))
    else:
        run(args.recovered, args.audit_intent)
