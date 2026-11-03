"""Exploratory boundary-confidence blending using exposed development roles."""
import math
import os
from pathlib import Path
import time
import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from common import H, guard, now, read, write, sha
from audit_validation_preparation import Audit
from confidence_blend_math import OLD, NQ, ARMS, PAIRS, inputs, gate, shuffle, compose, columns, fixtures
from followup_stats import analyze
from score_math import map_recall, audit
from static_blend_competition import boundaries, credit

INTENT = 'confidence-blend-intent-v1.json'


def bytes_guard():
    guard(); seen = set(); total = 0
    for root in H.glob('confidence-blend-*-v1'):
        if not root.is_dir(): continue
        for path in root.rglob('*'):
            if not path.is_file(): continue
            try: st = path.stat()
            except FileNotFoundError: continue
            key = st.st_dev, st.st_ino
            if key not in seen: total += st.st_blocks*512; seen.add(key)
    assert total < .8*2**30, 'confidence-blend0.8GiBcap'
    return total


def hit_components(points, route, truth, nref, budgets):
    reference = np.asarray(points[:nref], np.float64); queries = np.asarray(points[nref:], np.float64)
    inner, outer, weight, _ = boundaries(cKDTree(reference), queries, budgets)
    ip, ids, mass = truth; result = np.zeros((NQ, len(budgets), 2), np.float64)
    for q in range(NQ):
        a, b = ip[q:q+2]; chosen = ids[a:b]
        distances = np.linalg.norm(reference[chosen]-queries[q], axis=1)
        values = mass[a:b, None]*credit(distances, inner[q], outer[q], weight[q])/15
        same = route[chosen] == route[nref+q]
        result[q, :, 0] = values[same].sum(0); result[q, :, 1] = values[~same].sum(0)
    return result


def one(kind, name, d, out, intent):
    tick = time.monotonic(); case = f'{name}-{d}d'; folder = out/kind/case; folder.mkdir(parents=True)
    a = Audit(); data = inputs(a, kind, name, d); nref = data['nref']; budgets = intent['budgets'][kind]
    weights = gate(data['confidence']); shuffled = shuffle(weights, data['route'], nref, d, intent['permutation_seed'])
    for filename, values in [('confidence-weights.f64.npy', weights), ('shuffled-weights.f64.npy', shuffled)]:
        np.save(folder/filename, values)
    baseline = a.array(data['controls'], 'local_fraction0.5-projected.f32.npy')
    np.testing.assert_array_equal(compose(data['parent'], data['raw'], data['route'], data['transforms'], .5), baseline)
    scores = dict(data['scores']); arm_receipts = {}
    for label in ARMS:
        guard(); start = time.monotonic()
        alpha = {'confidence_gated': weights, 'within_route_shuffled': shuffled,
                 'training_mean': data['training_mean']}[label]
        points = compose(data['parent'], data['raw'], data['route'], data['transforms'], alpha)
        compose_seconds = time.monotonic()-start
        if kind == 'wide':
            old = a.array(out/'main'/case, label+'-projected.f32.npy')
            np.testing.assert_array_equal(points[:OLD], old[:OLD]); np.testing.assert_array_equal(points[nref:], old[OLD:])
        np.save(folder/(label+'-projected.f32.npy'), points)
        start = time.monotonic()
        values, ties = map_recall(points[:nref], points[nref:], *data['truth'], workers=2, budgets=budgets)
        score_seconds = time.monotonic()-start
        witnesses = audit(points[:nref], points[nref:], *data['truth'], values, count=32, budgets=budgets)
        components = hit_components(points, data['route'], data['truth'], nref, budgets)
        np.testing.assert_allclose(components.sum(2), values, atol=1e-13, rtol=0)
        assert np.all(np.diff(values, axis=1) >= -1e-13)
        scores[label] = values; np.save(folder/(label+'-hit-components.f64.npy'), components)
        arm_receipts[label] = dict(composition_seconds=compose_seconds, score_seconds=score_seconds,
            scalar_score_witnesses=witnesses, ties=ties, monotone_static_recall=True,
            reference_prefix_and_query_replay_bitexact=kind == 'wide')
    comparisons = columns(budgets)
    delta = np.column_stack([scores[c['candidate']][:, budgets.index(c['budget'])]-
                            scores[c['control']][:, budgets.index(c['budget'])] for c in comparisons])
    inference = analyze(name, case, delta, comparisons, intent['bootstrap']['seed'], folder)
    labels = np.where(weights[nref:] > 0, 'strict_majority', 'no_strict_majority')
    groups = {}; eligible = []
    for label in np.unique(labels):
        mask = labels == label; count = int(mask.sum()); means = delta[mask].mean(0)
        groups[str(label)] = dict(queries=count, eligible=count >= 40, delta_means=means.tolist())
        if count >= 40: eligible.append(means)
    inference['cohorts']['gate_active'] = dict(groups=groups,
        eligible_macro=np.mean(eligible, axis=0).tolist() if eligible else None,
        worst_eligible=np.min(eligible, axis=0).tolist() if eligible else None,
        unassessable_groups=[label for label, group in groups.items() if not group['eligible']],
        scope='Descriptive status of the fixed strict-majority gate; not a significance or fresh-selection axis.')
    for label, values in scores.items(): np.save(folder/(label+'-recall.f64.npy'), values)
    np.save(folder/'query-delta.f64.npy', delta)
    record = dict(status='complete', utc=now(), name=name, dimension=d, population=kind,
        references=nref, queries=NQ, budgets=budgets, inference=inference, arms=arm_receipts,
        training_only_constant_fraction=data['training_mean'],
        gated_reference_fraction_mean=float(weights[:nref].mean()), gated_query_fraction_mean=float(weights[nref:].mean()),
        reference_weight_quantiles=np.quantile(weights[:nref], [0,.1,.5,.9,1]).tolist(),
        query_weight_quantiles=np.quantile(weights[nref:], [0,.1,.5,.9,1]).tolist(),
        all_fixed_half_coordinates_replayed_bitexact=True,
        query_loss_fractions=(delta < -1e-13).mean(0).tolist(),
        means={label: values.mean(0).tolist() for label, values in scores.items()},
        bindings=a.bindings, files={p.name: sha(p) for p in folder.glob('*.npy')}, seconds=time.monotonic()-tick,
        cost_scope='No new fit, graph search or query placement. Reuses both full parent/local placement branches and their full training/preparation costs. New composition, scoring and diagnostic time are incremental, not end-to-end serving latency.',
        scope='Exposed development queries only. Fixed confidence rule and controls; no fresh validation, recipe nomination or tuning. Shuffled weights are a transductive allocation diagnostic. Each population uses its own source15 truth; old-prefix and query coordinates remain identical.')
    write(folder/'complete.json', record); bytes_guard()
    return dict(population=kind, name=name, dimension=d, receipt_sha256=sha(folder/'complete.json'), seconds=record['seconds'])


def run():
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); intent = read(H/INTENT); a = Audit()
    a.bind(H/INTENT); write(out/'intent.json', intent); write(out/'fixtures.json', fixtures())
    assert intent['comparisons'] == [list(pair) for pair in PAIRS]
    for path, digest in intent['evidence_dependencies'].items(): a.bind(path, digest)
    cases = [(kind, name, d) for kind in ['main','wide'] for name in intent[kind+'_panels'] for d in [2,3]]
    records = []
    for kind, name, d in cases:
        records.append(one(kind, name, d, out, intent))
        write(out/'progress.json', dict(status='confidence_blend_development', utc=now(), complete=len(records), total=len(cases)))
    assert len(records) == 24
    write(out/'summary.json', dict(status='complete', utc=now(), seconds=time.monotonic()-tick,
        intent_sha256=a.bind(H/INTENT), cases=records, original_contrasts=624,
        bindings=a.bindings, incremental_physical_bytes=bytes_guard(),
        fresh_roles_or_outcomes_read=False, final_fresh_design_changed=False, automatic_recipe_selection=False))


if __name__ == '__main__':
    with threadpool_limits(limits=2): run()
