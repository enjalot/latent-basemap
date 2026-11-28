"""Report every frozen fresh-query contrast, cohort and transition."""
import argparse
import csv
import math
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, guard, now, read, write, sha
from fresh_validation_math import Workflow, BUDGETS, recipe_digest, upstream
from inference import bootstrap, intervals


def cohort_summary(axes, arrays, delta, minimum=40):
    result = {}
    for axis, labels in axes.items():
        labels = np.asarray(labels)
        assert len(labels) == len(delta)
        groups, eligible = {}, []
        for label in np.unique(labels):
            mask = labels == label; n = int(mask.sum()); means = delta[mask].mean(0)
            groups[str(label)] = {'queries': n, 'eligible': n >= minimum, 'delta_means': means.tolist(),
                'map_means': {k: v[mask].mean(0).tolist() for k, v in arrays.items()}}
            if n >= minimum: eligible.append((str(label), means))
        summary = None
        if eligible:
            values = np.stack([x[1] for x in eligible]); worst = np.argmin(values, axis=0)
            summary = {'equal_group_macro_delta': values.mean(0).tolist(),
                'worst_eligible_delta': values.min(0).tolist(),
                'worst_eligible_group': [eligible[i][0] for i in worst]}
        result[axis] = {'groups': groups, 'eligible_summary': summary,
            'unassessable_groups': [k for k, g in groups.items() if not g['eligible']],
            'scope': 'Descriptive cohort retention; no subgroup significance or noninferiority claim.'}
    return result


def case(w, name, d, evaluation, source, out, reference_rows=262144):
    case_key = f'{name}-{d}d'; folder = out/case_key; folder.mkdir()
    recipes = [r for r in w.recipes if r['name'] == name and r['dimension'] == d]
    arrays, receipts = {}, {}
    for r in recipes:
        root = evaluation/case_key/r['label']
        receipts[r['label']] = w.receipt(root)
        arrays[r['label']] = w.local_array(root, 'recall.f64.npy')
    query = source/name
    families = w.local_array(query, 'query-family.npy')
    assert len(families) == 2048 and len(np.unique(families)) == len(families)
    columns = w.contract['contrasts'][case_key]
    delta = np.column_stack([arrays[c['candidate']][:, BUDGETS.index(c['budget'])]-
                             arrays[c['control']][:, BUDGETS.index(c['budget'])] for c in columns])
    family = len(columns)
    reps, qualification = bootstrap(delta, w.contract['inference']['seed'],
                                     draws=w.contract['inference']['draws'])
    ci = intervals(reps, family)
    np.save(folder/'paired-bootstrap-delta.f64.npy', reps)
    means = delta.mean(0)
    for i in range(family): assert abs(means[i]-math.fsum(delta[:, i])/len(delta)) < 2e-13
    contrasts = []
    for i, c in enumerate(columns):
        j = BUDGETS.index(c['budget'])
        contrasts.append({**c, 'candidate_mean': float(arrays[c['candidate']][:, j].mean()),
            'control_mean': float(arrays[c['control']][:, j].mean()), 'delta': float(means[i]),
            'conditional_family_adjusted95_percentile_interval': ci[i].tolist(),
            'clears_frozen_conditional_margin': bool(ci[i, 0] >= c['minimum_delta']),
            'gain_fraction': float(np.mean(delta[:, i] > 1e-13)),
            'loss_fraction': float(np.mean(delta[:, i] < -1e-13)),
            'per_query_delta_quantiles': np.quantile(delta[:, i], [0, .05, .5, .95, 1]).tolist()})
    sr = w.receipt(query); w.bind(query/'labels.json', sr['files']['labels.json'])
    axes = read(query/'labels.json')
    boundary = w.local_array(query, f'boundary-{d}d.bool.npy')
    axes['boundary'] = np.where(boundary, 'boundary', 'interior').tolist()
    result = {'status': 'complete', 'utc': now(), 'mode': w.mode, 'name': name, 'dimension': d,
        'queries': len(families), 'references': reference_rows, 'budgets': BUDGETS,
        'maps': {k: {'mean': v.mean(0).tolist(), 'query_score_quantiles': np.quantile(v, [0, .05, .5, .95, 1], axis=0).tolist()}
                 for k, v in arrays.items()},
        'contrasts': contrasts, 'cohorts': cohort_summary(axes, arrays, delta),
        'transitions': {k: r['transitions'] for k, r in receipts.items()},
        'query_only_cost': {k: {f: r[f] for f in ['placement_seconds', 'score_seconds', 'cost_scope']}
                            for k, r in receipts.items()},
        'inference': {**qualification, 'metrics_in_family': family, 'family_confidence': .95,
            'tail_probability': .05/(2*family), 'expected_bootstrap_draws_per_tail': 20000*.05/(2*family),
            'scope': 'Conditional on the fixed fits and reference panel. No model/seed/reference resampling or simultaneous guarantee across cases/campaign. Matched models are not independent corpora.'},
        'decision_rule': w.contract['decision_rule'], 'scope_limits': w.contract['scope_limits'],
        'files': {'paired-bootstrap-delta.f64.npy': sha(folder/'paired-bootstrap-delta.f64.npy')}}
    write(folder/'complete.json', result)
    return result


def plots(records, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    paths = []
    for d in [2, 3]:
        rows = [(r['name'], c) for r in records if r['dimension'] == d for c in r['contrasts']]
        if not rows: continue
        fig, ax = plt.subplots(figsize=(13, max(5, .24*len(rows))))
        for i, (name, c) in enumerate(rows):
            lo, hi = np.asarray(c['conditional_family_adjusted95_percentile_interval'])*100
            x = c['delta']*100
            ax.plot([lo, hi], [i, i], color='#65758b', linewidth=1.5)
            ax.scatter([x], [i], s=18, color='#16696a' if c['clears_frozen_conditional_margin'] else '#a64f35')
        ax.set_yticks(range(len(rows)), [f"{name} | {c['candidate']} − {c['control']} | B{c['budget']}" for name, c in rows], fontsize=7)
        ax.invert_yaxis(); ax.axvline(0, color='#444', linewidth=.8)
        ax.set_xlabel('Fresh-query recall difference, percentage points; conditional family-adjusted intervals')
        ax.set_title(f'{d}D fixed recipes on reserved query families')
        fig.tight_layout(); path = out/f'fresh-contrasts-{d}d.png'
        fig.savefig(path, dpi=150); plt.close(fig); paths.append(path)
    return {p.name: sha(p) for p in paths}


def run(intent_name):
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT'])
    w = Workflow(intent_name); write(out/'intent.json', w.intent)
    evaluation, source = H/w.intent['evaluation_stage'], H/w.intent['source_stage']
    for root in [evaluation, source]:
        upstream(w, root, allow_source_reuse=root == source)
    if w.mode == 'development_canary':
        # Qualification only: no new recipe ranking from sixteen selected rows.
        checks = []
        for recipe in w.recipes:
            root = evaluation/f"{recipe['name']}-{recipe['dimension']}d"/recipe['label']
            r = w.receipt(root)
            assert r['development_coordinate_and_score_replay_bit_exact']
            for f, digest in r['files'].items(): w.bind(root/f, digest)
            checks.append({'recipe_key': r['recipe_key'], 'recipe_sha256': recipe_digest(recipe),
                           'queries': r['queries'], 'bit_exact': True})
            if recipe.get('composition'):
                checks[-1]['composition_code_sha256'] = r['composition_code_sha256']
        records, figures = [], {}
        write(out/'canary-qualification.json', {'status': 'passed', 'checks': checks,
            'fresh_queries_opened': False, 'scientific_comparisons': False})
    else:
        # Full lifecycle costs must be bound even though reference coordinates are reused.
        for descriptor in w.contract['cost_basis']['artifacts']:
            w.bind(descriptor['path'], descriptor['sha256'])
        records = []
        with threadpool_limits(limits=2):
            for name in w.populations:
                for d in [2, 3]:
                    guard(); records.append(case(w, name, d, evaluation, source, out))
        figures = plots(records, out)
        with (out/'contrasts.csv').open('w') as f:
            writer = csv.writer(f); writer.writerow(['representation', 'dimension', 'candidate', 'control',
                'budget', 'delta_pp', 'ci_low_pp', 'ci_high_pp', 'frozen_margin_pp', 'clears_margin', 'query_loss_fraction'])
            for r in records:
                for c in r['contrasts']:
                    lo, hi = c['conditional_family_adjusted95_percentile_interval']
                    writer.writerow([r['name'], r['dimension'], c['candidate'], c['control'], c['budget'],
                        100*c['delta'], 100*lo, 100*hi, 100*c['minimum_delta'], c['clears_frozen_conditional_margin'], c['loss_fraction']])
        with (out/'cohorts.csv').open('w') as f:
            writer = csv.writer(f); writer.writerow(['representation', 'dimension', 'axis', 'group', 'queries',
                'eligible', 'contrast_index', 'candidate', 'control', 'budget', 'delta_pp'])
            for r in records:
                for axis, data in r['cohorts'].items():
                    for label, g in data['groups'].items():
                        for i, c in enumerate(r['contrasts']):
                            writer.writerow([r['name'], r['dimension'], axis, label, g['queries'], g['eligible'],
                                i, c['candidate'], c['control'], c['budget'], 100*g['delta_means'][i]])
        write(out/'cost-basis.json', w.contract['cost_basis'])
    write(out/'bindings.json', w.bindings)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'mode': w.mode,
        'seconds': time.monotonic()-tick, 'intent_sha256': w.intent_sha, 'recipes': len(w.recipes),
        'cases': [{'name': r['name'], 'dimension': r['dimension'],
                   'receipt_sha256': sha(out/f"{r['name']}-{r['dimension']}d"/'complete.json')} for r in records],
        'figures': figures, 'bindings_sha256': sha(out/'bindings.json'),
        'canary_qualification_sha256': sha(out/'canary-qualification.json') if w.mode == 'development_canary' else None,
        'fresh_quality_opened': w.mode == 'fresh', 'automatic_production_promotion': False})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--intent-name', required=True)
    run(parser.parse_args().intent_name)
