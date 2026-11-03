"""Whole 1M-reference replay qualification or frozen fresh-query inference."""
import argparse
import math
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, guard, read, write, sha, now
from fresh_wide_math import WideWorkflow, BUDGETS, NREF, wide_digest, upstream
from fresh_validation_report import cohort_summary
from inference import bootstrap, intervals
from report_metric import export


def case(w, name, d, source, evaluation, out):
    casekey = f'{name}-{d}d'; folder = out/casekey; folder.mkdir()
    recipes = [r for r in w.recipes if r['name'] == name and r['dimension'] == d]
    arrays, receipts = {}, {}
    for recipe in recipes:
        root = evaluation/casekey/recipe['label']; receipts[recipe['label']] = w.receipt(root)
        arrays[recipe['label']] = w.local_array(root, 'recall.f64.npy')
    query = source/name; families = w.local_array(query, 'query-family.npy')
    assert len(families) == len(np.unique(families)) == 2048
    columns = w.contract['contrasts'][casekey]
    delta = np.column_stack([arrays[c['candidate']][:, BUDGETS.index(c['budget'])]-arrays[c['control']][:, BUDGETS.index(c['budget'])] for c in columns])
    reps, qualification = bootstrap(delta, w.contract['inference']['seed'], draws=20000); ci = intervals(reps, len(columns))
    contrasts = []
    for i, c in enumerate(columns):
        mean = math.fsum(delta[:, i])/len(families); assert abs(mean-delta[:, i].mean()) < 2e-13
        contrasts.append({**c, 'delta': mean, 'conditional_family_adjusted95_percentile_interval': ci[i].tolist(),
            'clears_frozen_conditional_margin': bool(ci[i, 0] >= c['minimum_delta']),
            'candidate_mean': float(arrays[c['candidate']][:, BUDGETS.index(c['budget'])].mean()),
            'control_mean': float(arrays[c['control']][:, BUDGETS.index(c['budget'])].mean()),
            'gain_fraction': float(np.mean(delta[:, i] > 1e-13)), 'loss_fraction': float(np.mean(delta[:, i] < -1e-13)),
            'per_query_delta_quantiles': np.quantile(delta[:, i], [0, .05, .5, .95, 1]).tolist()})
    sr = w.receipt(query); w.bind(query/'labels.json', sr['files']['labels.json']); axes = read(query/'labels.json')
    axes['boundary'] = np.where(w.local_array(query, f'boundary-{d}d.bool.npy'), 'boundary', 'interior').tolist()
    for f, a in [('query-delta.f64.npy', delta), ('paired-bootstrap-delta.f64.npy', reps)]: np.save(folder/f, a)
    result = {'status': 'complete', 'utc': now(), 'mode': w.mode, 'name': name, 'dimension': d, 'references': NREF,
        'queries': 2048, 'budgets': BUDGETS, 'contrasts': contrasts, 'cohorts': cohort_summary(axes, arrays, delta),
        'maps': {k: {'mean': v.mean(0).tolist(), 'query_score_quantiles': np.quantile(v, [0, .05, .5, .95, 1], axis=0).tolist()} for k, v in arrays.items()},
        'transitions': {k: v['transitions'] for k, v in receipts.items()},
        'query_only_cost': {k: {f: v[f] for f in ['placement_seconds', 'score_seconds', 'reused_main_placement_seconds', 'cost_scope']} for k, v in receipts.items()},
        'inference': {**qualification, 'metrics_in_family': len(columns), 'family_confidence': .95,
            'scope': 'Unique query-family uncertainty conditional on fixed fits and1Mreference panel. No simultaneous guarantee with262Korothercases; matched representations are not independent corpora.'},
        'decision_rule': w.contract['decision_rule'], 'scope_limits': w.contract['scope_limits'],
        'files': {p.name: sha(p) for p in folder.glob('*.npy')}}
    write(folder/'complete.json', result); return result


def run(intent_name):
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); w = WideWorkflow(intent_name)
    write(out/'intent.json', w.intent); source, evaluation = [H/w.intent[k] for k in ['source_stage', 'evaluation_stage']]
    for root in [source, evaluation]: upstream(w, root)
    records = []
    if w.mode == 'development_canary':
        checks = []
        for recipe in w.recipes:
            root = evaluation/f"{recipe['name']}-{recipe['dimension']}d"/recipe['label']; r = w.receipt(root)
            assert r['development_coordinate_route_and_score_replay_bitexact'] and r['same_main_query_coordinates_bitexact']
            assert r['references'] == NREF and r['queries'] >= 16
            for filename, digest in r['files'].items(): w.bind(root/filename, digest)
            checks.append({'recipe_key': recipe['recipe_key'], 'wide_recipe_sha256': wide_digest(recipe),
                'main_recipe_sha256': recipe['main_recipe_sha256'], 'queries': r['queries'], 'references': NREF, 'bit_exact': True})
        write(out/'canary-qualification.json', {'status': 'passed', 'checks': checks,
            'fresh_queries_opened': False, 'scientific_comparisons': False})
    else:
        for descriptor in w.contract['cost_basis']['artifacts']: w.bind(descriptor['path'], descriptor['sha256'])
        with threadpool_limits(limits=2):
            for name, d in sorted({(r['name'], r['dimension']) for r in w.recipes}):
                guard(); records.append(case(w, name, d, source, evaluation, out))
        rows, cohorts = [], []
        for r in records:
            for i, c in enumerate(r['contrasts']):
                lo, hi = c['conditional_family_adjusted95_percentile_interval']
                rows.append({'representation': r['name'], 'dimension': r['dimension'], **{k: c[k] for k in ['candidate', 'control', 'budget']},
                    'delta_pp': 100*c['delta'], 'ci_low_pp': 100*lo, 'ci_high_pp': 100*hi, 'frozen_margin_pp': 100*c['minimum_delta'],
                    'clears_margin': c['clears_frozen_conditional_margin'], 'query_loss_fraction': c['loss_fraction']})
                for axis, data in r['cohorts'].items():
                    for label, g in data['groups'].items():
                        cohorts.append({'representation': r['name'], 'dimension': r['dimension'], 'axis': axis, 'group': label,
                            'queries': g['queries'], 'eligible': g['eligible'], 'contrast_index': i,
                            'candidate': c['candidate'], 'control': c['control'], 'budget': c['budget'], 'delta_pp': 100*g['delta_means'][i]})
        export(out/'contrasts.csv', rows); export(out/'cohorts.csv', cohorts)
        write(out/'cost-basis.json', w.contract['cost_basis'])
    write(out/'bindings.json', w.bindings)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'mode': w.mode, 'seconds': time.monotonic()-tick,
        'intent_sha256': w.intent_sha, 'bindings_sha256': sha(out/'bindings.json'), 'recipes': len(w.recipes),
        'cases': [{'name': r['name'], 'dimension': r['dimension'], 'receipt_sha256': sha(out/f"{r['name']}-{r['dimension']}d"/'complete.json')} for r in records],
        'canary_qualification_sha256': sha(out/'canary-qualification.json') if w.mode == 'development_canary' else None,
        'fresh_quality_opened': w.mode == 'fresh', 'automatic_production_promotion': False})


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--intent-name', required=True); run(p.parse_args().intent_name)
