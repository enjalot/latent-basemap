"""Exercise final report functions on complete, previously exposed query sets.

No fresh workflow is opened. Fixture margins and unknown cost placeholders are
not scientific decisions. Source scores, cohorts and original bootstrap families
remain those of the already audited development studies.
"""
import copy
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, guard, read, write, sha, now
from audit_validation_preparation import Audit
from qualify_fresh_decisions import score_array, fixture_rule
from fresh_decision_rules import decide
from fresh_report_verification import verify, close
from fresh_validation_report import case as main_case
from fresh_wide_report import case as wide_case

INTENT = 'fresh-report-qualification-intent-v1.json'


class ExposedInputs:
    """Only the narrow reader interface used by the actual case reporters."""
    def __init__(self, audit, recipes, contract):
        self.a = audit; self.recipes = recipes; self.contract = contract
        self.mode = 'exposed_report_qualification_fixture'
    def receipt(self, root): return self.a.receipt(root)
    def local_array(self, root, name): return self.a.array(root, name)
    def bind(self, path, expected=None): return self.a.bind(path, expected)


def link(a, origin, destination):
    a.bind(origin); os.link(origin, destination)
    assert sha(destination) == a.bind(origin)


def source_inputs(a, name, destination):
    if destination.exists(): return
    destination.mkdir(parents=True)
    origin = H/'evaluation-panels-v1'/name; r = a.receipt(origin)
    a.bind(origin/'query-family.npy', r['files']['query-family.npy'])
    link(a, origin/'query-family.npy', destination/'query-family.npy')
    cohort = H/'cohorts-v1'/name; cr = a.receipt(cohort)
    a.bind(cohort/'labels.json', cr['files']['labels.json'])
    link(a, cohort/'labels.json', destination/'labels.json')
    for d in [2, 3]:
        root = H/'static-evaluation-v2'/f'{name}-{d}d'; rr = a.receipt(root)
        a.bind(root/'query-boundary.bool.npy', rr['files']['query-boundary.bool.npy'])
        link(a, root/'query-boundary.bool.npy', destination/f'boundary-{d}d.bool.npy')
    write(destination/'complete.json', {'status': 'complete', 'mode': 'exposed_report_qualification_fixture',
        'files': {p.name: sha(p) for p in destination.iterdir() if p.is_file()}})


def evaluation_inputs(a, values, folder, budgets):
    folder.mkdir(parents=True); link(a, Path(values.filename), folder/'recall.f64.npy')
    diff = np.diff(values, axis=1)
    receipt = {'status': 'complete', 'queries': len(values),
        'placement_seconds': None, 'score_seconds': None, 'reused_main_placement_seconds': None,
        'cost_scope': 'Qualification fixture: costs deliberately unknown; not a deployment cost estimate.',
        'transitions': [{'from_budget': lo, 'to_budget': hi,
            'gain_fraction': float(np.mean(diff[:, j] > 1e-13)),
            'loss_fraction': float(np.mean(diff[:, j] < -1e-13)),
            'delta_mean': float(diff[:, j].mean()),
            'delta_quantiles': np.quantile(diff[:, j], [0, .05, .5, .95, 1]).tolist()}
            for j, (lo, hi) in enumerate(zip(budgets[:-1], budgets[1:]))],
        'files': {'recall.f64.npy': sha(folder/'recall.f64.npy')}}
    write(folder/'complete.json', receipt); return receipt


def reject_changes(record, arrays, axes, families, samples, expected, receipts):
    """Damage production report outputs without changing their bound inputs."""
    label = next(iter(arrays)); axis = next(iter(axes)); group = next(iter(record['cohorts'][axis]['groups']))
    cases = [
        ('wrong_population', lambda r,s,f: r.update(references=262143)),
        ('dropped_contrast', lambda r,s,f: r['contrasts'].pop()),
        ('changed_frozen_margin', lambda r,s,f: r['contrasts'][0].update(minimum_delta=.123)),
        ('wrong_conditional_interval', lambda r,s,f: r['contrasts'][0]['conditional_family_adjusted95_percentile_interval'].__setitem__(0,.314)),
        ('forged_margin_flag', lambda r,s,f: r['contrasts'][0].update(clears_frozen_conditional_margin=not r['contrasts'][0]['clears_frozen_conditional_margin'])),
        ('bootstrap_boundary_draw_corrupted', lambda r,s,f: s.__setitem__((128,0),s[128,0]+.1)),
        ('duplicate_query_family', lambda r,s,f: f.__setitem__(1,f[0])),
        ('wrong_cohort_count', lambda r,s,f: r['cohorts'][axis]['groups'][group].update(queries=17)),
        ('wrong_cohort_mean', lambda r,s,f: r['cohorts'][axis]['groups'][group]['delta_means'].__setitem__(0,.321)),
        ('missing_cohort_axis', lambda r,s,f: r['cohorts'].pop(axis)),
        ('wrong_transition_loss', lambda r,s,f: r['transitions'][label][0].update(loss_fraction=.456)),
        ('unknown_cost_replaced_with_zero', lambda r,s,f: r['query_only_cost'][label].update(placement_seconds=0.)),
        ('wrong_query_quantile', lambda r,s,f: r['maps'][label]['query_score_quantiles'][2].__setitem__(0,.987)),
    ]
    result = []
    for name, mutate in cases:
        guard(); rr, ss, ff = copy.deepcopy(record), np.array(samples), np.array(families)
        mutate(rr, ss, ff)
        try: verify(rr, arrays, axes, ff, ss, expected, receipts)
        except AssertionError: result.append({'fixture': name, 'status': 'rejected_as_required'})
        else: raise AssertionError(f'Malformed report accepted: {name}')
    return result


def run():
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); a = Audit()
    a.bind(H/INTENT); intent = read(H/INTENT)
    assert intent['status'] == 'production_report_arithmetic_qualification_not_nomination'
    write(out/'intent.json', intent); results = []; negatives = []
    for descriptor in intent['completed_audits']:
        root, _ = a.stage(descriptor['stage']); a.bind(root/'summary.json', descriptor['summary_sha256'])
    for kind, stage in [('main','mature-transfer-evaluation-v1'), ('wide','scaled-wide-evaluation-v2'),
                        ('retained','incumbent-evaluation-v3')]:
        original, _ = a.stage(stage); source = out/'inputs'/kind/'source'; evaluation = out/'inputs'/kind/'evaluation'
        report = out/kind; report.mkdir()
        for path in sorted(original.glob('*-?d/complete.json')):
            guard(); root = path.parent; r = a.receipt(root); name, d = r['name'], r['dimension']
            inf = r.get('inference', r); columns = inf['contrasts']
            labels = list(dict.fromkeys(x for c in columns for x in [c['candidate'], c['control']]))
            arrays = {label: score_array(a, root, label, kind) for label in labels}
            budgets = [15,250,2000,16000]+([64000] if kind == 'wide' else [])
            nref = {'main':262144, 'wide':1048576, 'retained':217782}[kind]
            assert all(v.shape == (2048,len(budgets)) for v in arrays.values())
            source_inputs(a, name, source/name)
            receipts = {label: evaluation_inputs(a, values, evaluation/root.name/label, budgets)
                        for label, values in arrays.items()}
            fixed = [{'candidate': c['candidate'], 'control': c['control'], 'budget': c['budget'],
                'minimum_delta': 0. if c['budget'] == 15 else -.005} for c in columns]
            inference = {k: inf['bootstrap'][k] for k in ['seed', 'draws', 'unit']}
            contract = {'contrasts': {root.name: fixed}, 'inference': inference,
                'decision_rule': 'Qualification fixture only, not a campaign acceptance rule.',
                'scope_limits': ['Previously exposed scores; original family and seed; no fresh evidence or cost estimate.']}
            w = ExposedInputs(a, [{'name':name,'dimension':d,'label':label} for label in labels], contract)
            record = (wide_case(w,name,d,source,evaluation,report) if kind == 'wide' else
                      main_case(w,name,d,evaluation,source,report,reference_rows=nref))
            produced = report/root.name
            samples = a.array(produced, 'paired-bootstrap-delta.f64.npy')
            original_samples = a.array(root, 'paired-bootstrap-delta.f64.npy')
            close(samples, original_samples)
            for old, new in zip(columns, record['contrasts']):
                close(old['delta'], new['delta'])
                close(old['conditional_family_adjusted95_interval'], new['conditional_family_adjusted95_percentile_interval'])
            families = a.array(source/name,'query-family.npy'); axes = read(source/name/'labels.json')
            axes['boundary'] = np.where(a.array(source/name,f'boundary-{d}d.bool.npy'),'boundary','interior').tolist()
            expected = {'name':name,'dimension':d,'references':nref,'queries':2048,'budgets':budgets,
                        'contrasts':fixed,'inference':inference}
            check = verify(record, arrays, axes, families, samples, expected, receipts)
            paths = 0; decisions = 0
            for candidate in dict.fromkeys(c['candidate'] for c in fixed):
                decision = decide(record, fixture_rule(record,candidate), {'fit_row_epochs':None})
                assert decision['status'] != 'meets_assessed_frozen_requirements'
                assert any(c['kind']=='lifecycle_cost' and c['state']=='unassessable' for c in decision['checks'])
                paths += 1; decisions += len(decision['checks'])
            if not negatives: negatives = reject_changes(record,arrays,axes,families,samples,expected,receipts)
            results.append({'scenario':kind,'case':root.name,'original_receipt_sha256':a.bind(path),
                'produced_report_receipt_sha256':a.bind(produced/'complete.json'),
                'original_bootstrap_max_error':float(np.max(np.abs(samples-original_samples))),
                'candidate_decision_paths':paths,'decision_checks':decisions,**check})
            write(out/'progress.json',{'status':'report_arithmetic_qualification','utc':now(),'complete':len(results),'total':18})
    assert len(results)==18 and len(negatives)==13
    write(out/'case-qualification.json',results);write(out/'negative-checks.json',negatives);write(out/'bindings.json',a.bindings)
    write(out/'summary.json',{'status':'complete','utc':now(),'seconds':time.monotonic()-tick,
        'production_report_cases':len(results),'negative_checks':len(negatives),
        'totals':{k:sum(r[k] for r in results) for k in ['contrasts','cohort_delta_cells','cohort_map_mean_cells',
            'transition_records','bootstrap_draws_independently_replayed','bootstrap_scalar_values','candidate_decision_paths','decision_checks']},
        'verified_bindings':len(a.bindings),'bindings_sha256':sha(out/'bindings.json'),
        'implementation_bindings':{str(Path(__file__).parent/f):sha(Path(__file__).parent/f) for f in
            ['fresh_validation_report.py','fresh_wide_report.py','fresh_incumbent_report.py','fresh_report_verification.py','fresh_decision_rules.py']},
        'files':{f:sha(out/f) for f in ['case-qualification.json','negative-checks.json']},
        'fresh_queries_opened':False,'new_quality_results':0,'final_rules_and_margins_frozen':False,
        'scope':'Actual main/wide case report functions on old2048-query data; retained wrapper uses the same main case function at217782 references. Original intervals/draws replayed. Report-to-audit-to-decision qualification only. Gate/source/geometric score/lifecycle cost audits and final nominated execution remain separate requirements.'})
    assert sum(p.stat().st_blocks*512 for p in out.rglob('*') if p.is_file())<128*2**20


if __name__=='__main__':
    with threadpool_limits(limits=2): run()
