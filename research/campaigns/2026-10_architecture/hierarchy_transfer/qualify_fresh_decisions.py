"""Decision semantics on synthetic failures and already exposed full-query data.

Fixture thresholds are not nomination, acceptance margins or fresh evidence.
No source vectors or new placement/scoring are needed by this qualification.
"""
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, read, write, sha, now, guard
from audit_validation_preparation import Audit
from fresh_decision_rules import SCHEMA, decide

INTENT = 'fresh-decision-qualification-intent-v1.json'


def fixture_rule(record, candidate):
    columns = [c for c in record['contrasts'] if c['candidate'] == candidate]
    return {'schema': SCHEMA, 'name': record['name'], 'dimension': record['dimension'],
        'candidate': candidate, 'references': record['references'], 'budgets': record['budgets'],
        'controls': list(dict.fromkeys(c['control'] for c in columns)),
        'contrasts': [{'control': c['control'], 'budget': c['budget'], 'minimum_delta': c['minimum_delta'],
            'comparison': 'lower_bound_gt' if c['budget'] == 15 else 'lower_bound_ge'} for c in columns],
        'cohort_guard': {'axes': list(record['cohorts']), 'minimum_queries': 40, 'minimum_descriptive_delta': -.01},
        'maximum_query_loss_fraction': .35,
        'transition_guard': {'maximum_loss_fraction': .05, 'minimum_mean_delta': 0.},
        'cost_limits': {'fit_row_epochs': 150.},
        'scope': 'Illustrative qualification fixtures only; never a nomination or final acceptance margin.'}


def semantic_checks():
    budgets = [15, 250, 2000, 16000]
    base = {'status': 'complete', 'name': 'fixture', 'dimension': 2, 'references': 262144,
        'queries': 100, 'budgets': budgets, 'contrasts': [{'candidate': 'candidate', 'control': 'control',
            'budget': b, 'minimum_delta': 0. if b == 15 else -.005,
            'conditional_family_adjusted95_percentile_interval': [.02, .04],
            'clears_frozen_conditional_margin': True, 'loss_fraction': .1} for b in budgets],
        'cohorts': {'density': {'groups': {
            'dense': {'queries': 60, 'eligible': True, 'delta_means': [.03]*4},
            'sparse': {'queries': 40, 'eligible': True, 'delta_means': [.03]*4}}}},
        'transitions': {'candidate': [{'from_budget': a, 'to_budget': b, 'loss_fraction': .01,
             'delta_mean': .1} for a, b in zip(budgets[:-1], budgets[1:])]}}
    rule = fixture_rule(base, 'candidate'); cost = {'fit_row_epochs': 100.}; results = []
    def check(name, mutate, expected, predicate=None):
        record, spec, expense = copy.deepcopy(base), copy.deepcopy(rule), copy.deepcopy(cost)
        mutate(record, spec, expense)
        try: result = decide(record, spec, expense)
        except AssertionError:
            assert expected == 'reject_malformed', name
        else:
            assert result['status'] == expected, (name, result['status'])
            if predicate: assert predicate(result), name
        results.append({'fixture': name, 'status': 'passed'})
    passing, failing, unknown = 'meets_assessed_frozen_requirements', 'does_not_meet_frozen_requirements', 'not_established'
    check('fully_assessed_requirements', lambda r,s,c: None, passing)
    def interval(r, lo, hi):
        r['contrasts'][0]['conditional_family_adjusted95_percentile_interval'] = [lo, hi]
        r['contrasts'][0]['clears_frozen_conditional_margin'] = lo >= 0
    check('positive_upper_bound_does_not_prove_gain', lambda r,s,c: interval(r, -.01, .04), unknown)
    check('interval_below_gain_margin', lambda r,s,c: interval(r, -.04, -.01), failing)
    check('equality_is_not_strict_improvement', lambda r,s,c: interval(r, 0., 0.), failing)
    check('equality_can_meet_explicit_nonstrict_rule', lambda r,s,c: (interval(r,0.,0.), s['contrasts'][0].update(comparison='lower_bound_ge')), passing)
    def missing(r,s,c):
        r['contrasts'].pop()
        for g in r['cohorts']['density']['groups'].values(): g['delta_means'].pop()
    check('missing_required_budget_is_unassessed', missing, unknown)
    check('small_cohort_loss_blocks_despite_average_gain', lambda r,s,c: r['cohorts']['density']['groups']['sparse']['delta_means'].__setitem__(0,-.02), failing)
    def rare(r,s,c):
        r['cohorts']['density']['groups']['sparse'].update(queries=39, eligible=False)
        r['cohorts']['density']['groups']['dense']['queries'] = 61
    check('below_minimum_cohort_remains_explicit_scope_gap', rare, passing,
          lambda x: len(x['scope_gaps']) == 1 and x['scope_gaps'][0]['queries'] == 39)
    def noeligible(r,s,c):
        r['cohorts']['density']['groups'] = {str(i): {'queries': n, 'eligible': False, 'delta_means': [.03]*4}
                                            for i,n in enumerate([34,33,33])}
    check('entire_axis_below_minimum_is_unassessable', noeligible, unknown)
    check('missing_cohort_axis_is_unassessable', lambda r,s,c: r['cohorts'].clear(), unknown)
    check('query_loss_guard_blocks', lambda r,s,c: r['contrasts'][0].update(loss_fraction=.4), failing)
    check('transition_loss_guard_blocks', lambda r,s,c: r['transitions']['candidate'][0].update(loss_fraction=.06), failing)
    check('transition_mean_guard_blocks', lambda r,s,c: r['transitions']['candidate'][0].update(delta_mean=-.01), failing)
    check('missing_transition_is_unassessable', lambda r,s,c: r['transitions']['candidate'].pop(), unknown)
    check('unknown_cost_not_zero', lambda r,s,c: c.update(fit_row_epochs=None), unknown)
    check('missing_cost_not_zero', lambda r,s,c: c.clear(), unknown)
    check('known_excess_cost_blocks', lambda r,s,c: c.update(fit_row_epochs=151), failing)
    check('duplicate_report_contrast_rejected', lambda r,s,c: r['contrasts'].append(copy.deepcopy(r['contrasts'][0])), 'reject_malformed')
    check('wrong_reference_population_rejected', lambda r,s,c: r.update(references=217782), 'reject_malformed')
    check('incomplete_rule_budget_inventory_rejected', lambda r,s,c: s['contrasts'].pop(), 'reject_malformed')
    check('forged_report_margin_boolean_rejected', lambda r,s,c: r['contrasts'][0].update(clears_frozen_conditional_margin=False), 'reject_malformed')
    check('nonfinite_limit_rejected', lambda r,s,c: s['cost_limits'].update(fit_row_epochs=float('nan')), 'reject_malformed')
    check('unfrozen_cohort_axis_rejected', lambda r,s,c: r['cohorts'].update(extra=copy.deepcopy(r['cohorts']['density'])), 'reject_malformed')
    check('changed_report_margin_rejected', lambda r,s,c: r['contrasts'][0].update(minimum_delta=.01), 'reject_malformed')
    return results


def score_array(a, root, label, kind):
    if kind == 'main':
        mapping = {'mature_fine15': (root, 'mature_fine15-recall.f64.npy'),
            'flat263_long': (H/'large-evaluation-v1'/root.name, 'flat263-long-recall.f64.npy'),
            'small_fine15': (H/'zoom-evaluation-v1'/root.name, 'fine15-recall.f64.npy'),
            'small_whole250': (H/'static-evaluation-v2'/root.name, 'whole250-recall.f64.npy')}
        folder, f = mapping[label]
    else:
        folder, f = root, ('retained-incumbent-recall.f64.npy' if label.startswith('retained_')
                          else label+'-recall.f64.npy')
    return a.array(folder, f)


def real_case(a, root, kind):
    r = a.receipt(root); inf = r.get('inference', r); columns = inf['contrasts']
    budgets = [15,250,2000,16000]+([64000] if kind == 'wide' else [])
    references = {'main':262144, 'wide':1048576, 'retained':217782}[kind]
    labels = list(dict.fromkeys(x for c in columns for x in [c['candidate'], c['control']]))
    arrays = {label: score_array(a, root, label, kind) for label in labels}
    assert all(x.shape == (2048,len(budgets)) for x in arrays.values())
    delta = np.column_stack([arrays[c['candidate']][:,budgets.index(c['budget'])]-arrays[c['control']][:,budgets.index(c['budget'])] for c in columns])
    samples = a.array(root, 'paired-bootstrap-delta.f64.npy'); assert samples.shape == (20000,len(columns))
    bounds = np.quantile(samples, [.025/len(columns), 1-.025/len(columns)], axis=0).T
    converted = []
    for i,c in enumerate(columns):
        np.testing.assert_allclose(c['conditional_family_adjusted95_interval'], bounds[i], atol=2e-13,rtol=0)
        assert abs(c['delta']-math.fsum(delta[:,i])/2048)<2e-13
        margin = 0. if c['budget']==15 else -.005
        converted.append({**c, 'minimum_delta':margin,
            'conditional_family_adjusted95_percentile_interval':bounds[i].tolist(),
            'clears_frozen_conditional_margin':bool(bounds[i,0]>=margin),
            'loss_fraction':sum(float(x)<-1e-13 for x in delta[:,i])/2048})
    cohortroot=H/'cohorts-v1'/r['name']; cr=a.receipt(cohortroot)
    a.bind(cohortroot/'labels.json',cr['files']['labels.json']); axes=read(cohortroot/'labels.json')
    boundary=a.array(H/'static-evaluation-v2'/root.name,'query-boundary.bool.npy')
    axes['boundary']=np.where(boundary,'boundary','interior').tolist()
    cohorts=inf['cohorts']; scalar_cells=0
    assert set(axes)==set(cohorts)
    for axis,groups in cohorts.items():
        labels=np.asarray(axes[axis]); assert set(np.unique(labels))==set(groups['groups'])
        for label,g in groups['groups'].items():
            mask=labels==label; count=int(mask.sum()); assert g['queries']==count and g['eligible']==(count>=40)
            values=[math.fsum(delta[mask,i])/count for i in range(len(columns))]
            np.testing.assert_allclose(values,g['delta_means'],atol=2e-13,rtol=0);scalar_cells+=len(values)
    transitions={}
    for label,values in arrays.items():
        transitions[label]=[{'from_budget':lo,'to_budget':hi,
            'loss_fraction':sum(float(x)<-1e-13 for x in values[:,j+1]-values[:,j])/2048,
            'delta_mean':math.fsum(values[:,j+1]-values[:,j])/2048}
            for j,(lo,hi) in enumerate(zip(budgets[:-1],budgets[1:]))]
    record={'status':'complete','mode':'exposed_development_fixture','name':r['name'],'dimension':r['dimension'],
        'references':references,'queries':2048,'budgets':budgets,'contrasts':converted,'cohorts':cohorts,'transitions':transitions}
    checks=0; outputs=[]
    for candidate in dict.fromkeys(c['candidate'] for c in columns):
        rule=fixture_rule(record,candidate);result=decide(record,rule,{'fit_row_epochs':None})
        assert any(x['kind']=='lifecycle_cost' and x['state']=='unassessable' and x['observed'] is None for x in result['checks'])
        assert result['status']!='meets_assessed_frozen_requirements'
        checks+=len(result['checks']);outputs.append(result)
    digest=hashlib.sha256(json.dumps(outputs,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return {'case':root.name,'scenario':kind,'original_contrast_family':len(columns),
        'candidate_paths':len(outputs),'scalar_cohort_cells_recomputed':scalar_cells,'decision_checks_exercised':checks,
        'fixture_output_sha256':digest,'source_receipt_sha256':a.bind(root/'complete.json'),
        'scope':'Original intervals and query scores, with illustrative fixture margins only. No new recipe ranking, inference family, cost estimate, nomination or acceptance claim.'}


def run():
    tick=time.monotonic();out=Path(os.environ['TRANSFER_OUT']);a=Audit();a.bind(H/INTENT);intent=read(H/INTENT)
    assert intent['status']=='decision_implementation_qualification_not_nomination';write(out/'intent.json',intent)
    for p,d in intent['completed_audits'].items():a.bind(p,d)
    semantic=semantic_checks();records=[]
    for kind,stage,prioraudit in [('main','mature-transfer-evaluation-v1','mature-transfer-audit-v1'),
            ('wide','scaled-wide-evaluation-v2','scaled-wide-audit-v1'),
            ('retained','incumbent-evaluation-v3','retained-replay-audit-v1')]:
        a.stage(prioraudit);root,_=a.stage(stage)
        for path in sorted(root.glob('*-?d/complete.json')):
            guard();records.append(real_case(a,path.parent,kind))
    assert len(records)==18 and sum(x['candidate_paths'] for x in records)==42
    write(out/'semantic-checks.json',semantic);write(out/'exposed-input-qualification.json',records);write(out/'bindings.json',a.bindings)
    write(out/'summary.json',{'status':'complete','utc':now(),'seconds':time.monotonic()-tick,
        'semantic_fixtures':len(semantic),'completed_development_cases':len(records),'candidate_paths':42,
        'original_contrasts_checked':sum(x['original_contrast_family'] for x in records),
        'scalar_cohort_cells_recomputed':sum(x['scalar_cohort_cells_recomputed'] for x in records),
        'decision_checks_exercised':sum(x['decision_checks_exercised'] for x in records),
        'verified_bindings':len(a.bindings),'bindings_sha256':sha(out/'bindings.json'),
        'decision_module_sha256':sha(Path(__file__).parent/'fresh_decision_rules.py'),
        'files':{f:sha(out/f) for f in ['semantic-checks.json','exposed-input-qualification.json']},
        'fresh_queries_opened':False,'new_quality_results':0,'final_margins_frozen':False,
        'scope':'Implementation qualification only. Final rules, exact nominated cases, full cost sources, original inference families and code qualification must be frozen together before fresh opening. Independent fresh score/report audit remains required.'})
    assert sum(p.stat().st_blocks*512 for p in out.rglob('*') if p.is_file())<20*2**20


if __name__=='__main__':
    with threadpool_limits(limits=2):run()
