"""Fixed static blends at1M references with unchanged fits and query placements."""
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, read, write, sha, now, guard
from audit_validation_preparation import Audit
from score_math import map_recall, audit
from followup_stats import analyze
from scaled_math import timing_gate
from fresh_static_composition import compose, fixture as composition_fixture
from backbone_static_blend import label, ALPHAS, CONTROLS

PREFIX = 'backbone-wide-blend-'
INTENT = PREFIX+'intent-v1.json'
NREF, OLD, NQ = 1048576, 262144, 2048
BUDGETS = [15, 250, 2000, 16000, 64000]
SEED = 202610183900


def columns():
    direct = [{'candidate': label(alpha), 'control': control, 'space': 'static_global', 'truth': 'current1M', 'budget': b}
              for alpha in ALPHAS for control in CONTROLS for b in BUDGETS]
    interactions = [{'candidate': label(alpha), 'control': 'flat413_long', 'space': 'static_global',
        'truth': 'population_specific_source15', 'contrast': 'reference_expansion_interaction', 'budget': b, 'old_budget': b}
        for alpha in ALPHAS for b in BUDGETS[:-1]]
    return direct+interactions


def contrasts(wide, narrow):
    values = []
    for c in columns():
        j = BUDGETS.index(c['budget']); delta = wide[c['candidate']][:, j]-wide[c['control']][:, j]
        if c.get('contrast') == 'reference_expansion_interaction':
            delta = delta-(narrow[c['candidate']][:, j]-narrow[c['control']][:, j])
        values.append(delta)
    return np.column_stack(values)


def fixture():
    rng = np.random.default_rng(202610183901)
    wide = {k: rng.random((17, 5)) for k in [label(x) for x in ALPHAS]+CONTROLS}
    narrow = {k: rng.random((17, 4)) for k in wide}
    values = contrasts(wide, narrow); assert values.shape == (17, 56)
    assert len({tuple(sorted(c.items())) for c in columns()}) == 56
    for j, c in enumerate(columns()):
        b = BUDGETS.index(c['budget']); expected = []
        for q in range(17):
            v = float(wide[c['candidate']][q, b])-float(wide[c['control']][q, b])
            if c.get('contrast'): v -= float(narrow[c['candidate']][q, b])-float(narrow[c['control']][q, b])
            expected.append(v)
        np.testing.assert_allclose(values[:, j], expected, atol=1e-14, rtol=0)
    return {'status': 'passed', 'composition_fixture': composition_fixture(),
            'independent_scalar_contrast_values': values.size, 'unique_columns': 56,
            'interaction_direction': '(wide blend-wide flat413)-(narrow blend-narrow flat413)'}


def bytes_guard():
    guard()
    size = sum(p.stat().st_blocks*512 for root in H.glob(PREFIX+'*') if root.is_dir()
               for p in root.rglob('*') if p.is_file())
    assert size < 2**30, 'wide static-blend1GiB incremental cap'
    return size


def one(name, d, out):
    tick = time.monotonic(); case = f'{name}-{d}d'; folder = out/case; folder.mkdir()
    a = Audit(); main = H/'backbone-static-blend-evaluation-v1'/case; mr = a.receipt(main)
    extension = H/'hierarchy-wide-extension-evaluation-v2'/case; er = a.receipt(extension)
    local = extension/'fine263long'; lr = a.receipt(local)
    parent = a.array(H/'wide-evaluation-v2'/case, 'large_flat263long-projected.f32.npy')
    raw, route = a.array(local, 'per-view-raw.f32.npy'), a.array(local, 'route.u8.npy')
    assert raw.shape == parent.shape == (NREF+NQ, d) and len(route) == NREF+NQ
    fit = a.receipt(H/'backbone-hierarchy-maps-v1'/case/'parent263_local100')
    transforms = [v['alignment'] for v in fit['fits']]
    truthroot = H/'wide-source-v2'/name
    truth = [a.array(truthroot, f) for f in ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy']]
    scores = {c: a.array(extension, c+'-recall.f64.npy') for c in CONTROLS}
    narrow = {c: a.array(main, c+'-recall.f64.npy') for c in [label(x) for x in ALPHAS]+CONTROLS}
    np.testing.assert_array_equal(compose(parent, raw, route, transforms, 0), parent)
    zero, zero_ties = map_recall(parent[:NREF], parent[NREF:], *truth, workers=2, budgets=BUDGETS)
    np.testing.assert_array_equal(zero, scores['flat263_long'])
    radius = mr['parent_RMS_radius']; assert radius > 0
    arms = {}
    for alpha in ALPHAS:
        guard(); lab = label(alpha); start = time.monotonic()
        points = compose(parent, raw, route, transforms, alpha)
        composition_seconds = time.monotonic()-start
        original = a.array(main, lab+'-projected.f32.npy')
        np.testing.assert_array_equal(points[:OLD], original[:OLD])
        np.testing.assert_array_equal(points[NREF:], original[OLD:])
        np.save(folder/(lab+'-projected.f32.npy'), points)
        start = time.monotonic()
        values, ties = map_recall(points[:NREF], points[NREF:], *truth, workers=2, budgets=BUDGETS)
        witness = audit(points[:NREF], points[NREF:], *truth, values, count=32, budgets=BUDGETS)
        scoring_seconds = time.monotonic()-start
        assert np.all(np.diff(values, axis=1) >= -1e-13)
        scores[lab] = values
        displacement = np.linalg.norm(points.astype(np.float64)-parent, axis=1)/radius
        np.save(folder/(lab+'-normalized-displacement.f64.npy'), displacement)
        arms[lab] = {'local_fraction': alpha, 'ties': ties, 'full_distance_witnesses': witness,
            'composition_seconds': composition_seconds, 'scoring_seconds': scoring_seconds, 'static_recall_monotone': True,
            'old_reference_prefix_and_query_coordinates_bitexact': True,
            'query_displacement_quantiles': np.quantile(displacement[NREF:], [0, .1, .5, .9, .95, 1]).tolist(),
            'reference_displacement_quantiles': np.quantile(displacement[:NREF], [0, .1, .5, .9, .95, 1]).tolist()}
    delta = contrasts(scores, narrow); assert delta.shape == (NQ, 56)
    for lab, values in scores.items(): np.save(folder/(lab+'-recall.f64.npy'), values)
    np.save(folder/'query-delta.f64.npy', delta)
    inference = analyze(name, case, delta, columns(), SEED, folder)
    write(folder/'complete.json', {'status': 'complete', 'utc': now(), 'name': name, 'dimension': d,
        'references': NREF, 'old_references': OLD, 'queries': NQ, 'budgets': BUDGETS, 'inference': inference,
        'means': {k: v.mean(0).tolist() for k, v in scores.items()}, 'arms': arms,
        'parent_RMS_radius': radius, 'zero_coordinate_and_score_replay_bitexact': True, 'zero_map_ties': zero_ties,
        'new_fits': 0, 'new_source_searches': 0, 'new_query_or_reference_placement_calls': 0,
        'old_prefix_and_all_query_coordinates_bitexact': True,
        'main_case_receipt_sha256': a.bind(main/'complete.json'),
        'wide_extension_case_receipt_sha256': a.bind(extension/'complete.json'),
        'bindings': a.bindings, 'files': {p.name: sha(p) for p in folder.glob('*.npy')}, 'seconds': time.monotonic()-tick,
        'scope': 'Population-specific source15truth at1M. Fits, raw insertions, routes andoldquerycoordinates remainfixed. Reference-expansion interaction is an effect difference between differenttruthpopulations, not pure density causality. One storedFP32staticmap peralpha.'})
    bytes_guard()
    return {'name': name, 'dimension': d, 'seconds': time.monotonic()-tick, 'receipt_sha256': sha(folder/'complete.json')}


def run():
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); a = Audit(); a.bind(H/INTENT)
    intent = read(H/INTENT); write(out/'intent.json', intent); write(out/'fixtures.json', fixture())
    assert intent['contrasts'] == columns() and intent['inference']['family_size'] == 56 and intent['inference']['seed'] == SEED
    assert intent['local_fractions'] == ALPHAS and intent['budgets'] == BUDGETS
    for stage in intent['dependencies']: a.stage(stage)
    for stage in ['backbone-static-blend-evaluation-v1', 'hierarchy-wide-extension-evaluation-v2', 'wide-source-v2']: a.stage(stage)
    cases = [(n, d) for n in intent['panels'] for d in intent['dimensions']]
    records = [one(*cases[0], out)]
    gate = timing_gate(records[0]['seconds'], sum(d/2 for _, d in cases[1:]), 1, 10800)
    write(out/'first-case-timing.json', {'status': 'passed', 'utc': now(), **gate})
    for name, d in cases[1:]:
        records.append(one(name, d, out))
        write(out/'progress.json', {'status': 'wide_static_blend_evaluation', 'utc': now(), 'complete': len(records), 'total': 8})
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
        'cases': records, 'first_case_timing_gate': gate, 'bindings': a.bindings, 'artifact_bytes': bytes_guard(),
        'fresh_roles_closed': True, 'automatic_recipe_selection': False})


if __name__ == '__main__':
    with threadpool_limits(limits=2): run()
