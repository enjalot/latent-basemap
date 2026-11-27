"""Common-reference retained comparison of every frozen depth recipe."""
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, guard, read, write, sha, now
from depth_retained_math import PREFIX, NREF, Q, BUDGETS, SEED, Inputs, columns, case_inputs, cost_records, bytes_guard
from depth_wide_math import completed, routed_scores, scalar_geometry
from depth_context_math import view_scores, scalar_view
from score_math import map_recall, audit
from followup_stats import analyze


def one(dimension, out):
    tick = time.monotonic(); key = f'openalex-{dimension}d'; root = out/key; root.mkdir(); a = Inputs()
    data = case_inputs(a, dimension); truth = data['truth']; points = data['points']; routes = data['routes']
    scores, coverage, witnesses = {}, {}, {}
    for label in ['fine16', 'fine64']:
        scores[label], coverage[label], witnesses[label] = routed_scores(points[label], routes[label], truth, nref=NREF, budgets=BUDGETS)
    scores['overlap'] = np.empty((Q, 4)); old_scores = np.empty((Q, 4)); coverage['overlap'] = np.empty(Q)
    seen = np.zeros(Q, np.uint8); overlap_checks = []
    for window, (extra_ids, extra_points) in enumerate(data['windows']):
        guard(); refs = np.flatnonzero(routes['fine64'][:NREF] == window); qids = np.flatnonzero(routes['fine64'][NREF:] == window)
        allrefs = np.r_[refs, extra_ids]; allpoints = np.r_[points['fine64'][refs], extra_points]
        if len(qids):
            values, old, cov, check = view_scores(allrefs, allpoints, len(refs), qids, points['fine64'][NREF+qids], truth, nref=NREF)
            scores['overlap'][qids], old_scores[qids], coverage['overlap'][qids] = values, old, cov
        else: check = dict(no_queries=True)
        seen[qids] += 1; overlap_checks.append(dict(window=window, references=len(allrefs), extra_references=len(extra_ids), queries=len(qids), checks=check))
    assert np.all(seen == 1)
    assert np.all(coverage['fine64'] <= coverage['overlap']+1e-13) and np.all(coverage['overlap'] <= coverage['fine16']+1e-13)
    assert np.all(old_scores <= scores['fine64']+1e-13)
    for label in ['parent263', 'flat563', 'retained_incumbent']:
        scores[label], ties = map_recall(points[label][:NREF], points[label][NREF:], *truth, workers=2, budgets=BUDGETS)
        witnesses[label] = dict(ties=ties, scalar=audit(points[label][:NREF], points[label][NREF:], *truth, scores[label], count=32, budgets=BUDGETS))
    legacyroot = H/'incumbent-evaluation-v3'/key; legacy = a.receipt(legacyroot)
    for label, filename in [('parent263', 'large_flat263long-recall.f64.npy'), ('retained_incumbent', 'retained-incumbent-recall.f64.npy')]:
        np.testing.assert_array_equal(scores[label], a.array(legacyroot, filename, legacy))
    intent = read(H/(PREFIX+'intent-v1.json'))
    policies = ['policy16', 'policy64', 'policy_three', 'overlap_policy', 'overlap_three']
    transitions = {}
    for policy in policies:
        definitions = [x.split('@') for x in intent['arms'][policy]]
        assert [int(b) for _, b in definitions] == BUDGETS
        scores[policy] = np.column_stack([scores[label][:, j] for j, (label, _) in enumerate(definitions)])
        diff = np.diff(scores[policy], axis=1)
        transitions[policy] = [dict(from_budget=x, to_budget=y, mean_delta=float(diff[:, j].mean()), loss_fraction=float(np.mean(diff[:, j] < -1e-13)),
                                    quantiles=np.quantile(diff[:, j], [0, .05, .5, .95, 1]).tolist()) for j, (x, y) in enumerate(zip(BUDGETS[:-1], BUDGETS[1:]))]
    for label, values in scores.items(): np.save(root/f'{label}-recall.f64.npy', values)
    for label, values in coverage.items(): np.save(root/f'{label}-coverage.f64.npy', values)
    np.save(root/'overlap-old-truth-recall.f64.npy', old_scores)
    delta = np.column_stack([scores[c['candidate']][:, BUDGETS.index(c['budget'])]-scores[c['control']][:, BUDGETS.index(c['budget'])] for c in columns()])
    assert delta.shape == (Q, 32); np.save(root/'query-delta.f64.npy', delta)
    inference = analyze('openalex', key, delta, columns(), SEED, root)
    for j, c in enumerate(inference['contrasts']):
        c['loss_fraction'] = float(np.mean(delta[:, j] < -1e-13)); c['gain_fraction'] = float(np.mean(delta[:, j] > 1e-13))
    competition, recovery = old_scores-scores['fine64'], scores['overlap']-old_scores
    assert np.all(recovery >= -1e-13)
    np.testing.assert_allclose(competition+recovery, scores['overlap']-scores['fine64'], atol=1e-15, rtol=0)
    costs = cost_records(data['main'], data['context'], data['parent_fit'], data['copies'], dimension)
    assert set(costs) == set(scores)
    record = dict(status='complete', utc=now(), name='openalex', dimension=dimension, references=NREF, queries=Q, seconds=time.monotonic()-tick,
                  inference=inference, transitions=transitions, full_recipe_costs=costs,
                  score_means={k:v.mean(0).tolist() for k,v in scores.items()}, source_coverage_means={k:float(v.mean()) for k,v in coverage.items()},
                  competition_delta_mean=competition.mean(0).tolist(), newly_eligible_truth_recovery_mean=recovery.mean(0).tolist(),
                  geometric_witnesses=witnesses, overlap_checks=overlap_checks, retained_and_parent_legacy_scores_bitexact=True,
                  query_motion_unchanged=True, main_query_motion_receipt_sha256=data['main_receipt_sha256'], extra_reference_copies=data['copies'],
                  bindings=a.bindings, files={p.name:sha(p) for p in root.glob('*.npy')}, new_fits=0, new_placements=0, new_source_searches=0,
                  fresh_query_access=False, scope=intent['scope'])
    write(root/'complete.json', record); bytes_guard()
    return dict(name='openalex', dimension=dimension, seconds=record['seconds'], receipt_sha256=sha(root/'complete.json'))


def run():
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); a = Inputs()
    intent = read(H/(PREFIX+'intent-v1.json')); write(out/'intent.json', intent); assert intent['contrasts'] == columns()
    for stage in ['depth-resolution-audit-v1', 'depth-context-audit-v1', 'retained-replay-audit-v1']: completed(a, stage)
    write(out/'space-admission.json', bytes_guard(admission=True))
    cases = []
    for dimension in intent['dimensions']:
        cases.append(one(dimension, out)); write(out/'progress.json', dict(status='retained_depth_evaluation', utc=now(), complete=len(cases), total=2))
    write(out/'summary.json', dict(status='complete', utc=now(), seconds=time.monotonic()-tick, cases=cases, contrasts=64,
                                   stage_bindings=a.bindings, artifact_bytes=bytes_guard(), new_fits=0, new_placements=0, new_source_searches=0,
                                   fresh_query_access=False, scope=intent['scope']))


if __name__ == '__main__':
    with threadpool_limits(limits=2): run()
