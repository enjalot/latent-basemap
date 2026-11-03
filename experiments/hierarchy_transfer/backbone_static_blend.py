"""Fixed stronger-parent static blends after qualified raw-frame placement."""
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, guard, read, write, sha, now
from audit_validation_preparation import Audit
from score_math import map_recall, audit
from scaled_math import timing_gate
from followup_stats import analyze

PREFIX = 'backbone-static-blend-'
INTENT = PREFIX+'intent-v1.json'
BUDGETS = [15, 250, 2000, 16000]
ALPHAS = [.25, .5, .75, 1.]
CONTROLS = ['flat263_long', 'flat413_long']
SEED = 202610183800


def label(alpha): return 'local_fraction'+format(alpha, 'g')


def columns():
    return [{'candidate': label(alpha), 'control': control, 'budget': b, 'space': 'static_global'}
            for alpha in ALPHAS for control in CONTROLS for b in BUDGETS]


def contrasts(scores):
    return np.column_stack([scores[c['candidate']][:, BUDGETS.index(c['budget'])]-
                            scores[c['control']][:, BUDGETS.index(c['budget'])] for c in columns()])


def blend(parent, aligned, alpha):
    return np.asarray((1-alpha)*np.asarray(parent, np.float64)+alpha*np.asarray(aligned, np.float64), np.float32)


def bytes_guard():
    guard()
    size = sum(p.stat().st_blocks*512 for root in H.glob(PREFIX+'*') if root.is_dir()
               for p in root.rglob('*') if p.is_file())
    assert size < 1.25*2**30, 'static-blend incremental cap'
    return size


def fixture():
    parent = np.array([[1, 2], [3, 4]], np.float32)
    aligned = np.array([[5, 6], [7, 8]], np.float64)
    np.testing.assert_array_equal(blend(parent, aligned, 0), parent)
    np.testing.assert_array_equal(blend(parent, aligned, 1), aligned.astype(np.float32))
    np.testing.assert_array_equal(blend(parent, aligned, .25), [[2, 3], [4, 5]])
    return {'status': 'passed', 'local_fraction_orientation': True, 'endpoints_exact': True, 'scored_storage_dtype': 'float32'}


def one(name, d, out):
    tick = time.monotonic(); case = f'{name}-{d}d'; folder = out/case; folder.mkdir()
    a = Audit(); old = H/'backbone-hierarchy-evaluation-v1'/case; er = a.receipt(old)
    parent_root = H/'large-evaluation-v1'/case; pr = a.receipt(parent_root)
    parent = a.array(parent_root, 'flat263-long-projected.f32.npy')
    raw, routes = a.array(old, 'per-view-raw.f32.npy'), a.array(old, 'route.u8.npy')
    fits = a.receipt(H/'backbone-hierarchy-maps-v1'/case/'parent263_local100')
    assert raw.shape == parent.shape == (264192, d) and len(routes) == 264192
    aligned = np.empty(raw.shape, np.float64); seen = np.zeros(len(raw), np.uint8)
    for w, fit in enumerate(fits['fits']):
        selected = np.flatnonzero(routes == w); transform = fit['alignment']
        aligned[selected] = transform['scale']*raw[selected].astype(np.float64)@np.asarray(transform['rotation'])+np.asarray(transform['offset'])
        seen[selected] += 1
    np.testing.assert_array_equal(seen, np.ones_like(seen)); assert np.isfinite(aligned).all()
    np.testing.assert_array_equal(blend(parent, aligned, 0), parent)
    truthroot = H/'source-search-v1'/name
    truth = [a.array(truthroot, f) for f in ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy']]
    scores = {c: a.array(old, c+'-recall.f64.npy') for c in CONTROLS}
    zero, zero_ties = map_recall(parent[:262144], parent[262144:], *truth, workers=2, budgets=BUDGETS)
    np.testing.assert_array_equal(zero, scores['flat263_long'])
    radius = er['geometry_transition']['parent_RMS_radius']; assert radius > 0
    start = time.monotonic(); arms = {}
    for alpha in ALPHAS:
        guard(); lab = label(alpha); stamp = time.monotonic(); points = blend(parent, aligned, alpha)
        np.save(folder/(lab+'-projected.f32.npy'), points)
        values, ties = map_recall(points[:262144], points[262144:], *truth, workers=2, budgets=BUDGETS)
        witness = audit(points[:262144], points[262144:], *truth, values, count=32, budgets=BUDGETS)
        assert np.all(np.diff(values, axis=1) >= -1e-13), 'single static map must be nested in retrieval budget'
        scores[lab] = values
        displacement = np.linalg.norm(points.astype(np.float64)-parent, axis=1)/radius
        np.save(folder/(lab+'-normalized-displacement.f64.npy'), displacement)
        arms[lab] = {'local_fraction': alpha, 'ties': ties, 'full_distance_witnesses': witness,
            'seconds': time.monotonic()-stamp, 'static_recall_monotone': True,
            'query_displacement_quantiles': np.quantile(displacement[262144:], [0, .1, .5, .9, .95, 1]).tolist(),
            'reference_displacement_quantiles': np.quantile(displacement[:262144], [0, .1, .5, .9, .95, 1]).tolist()}
    composition_and_scoring_seconds = time.monotonic()-start
    delta = contrasts(scores); assert delta.shape == (2048, 32)
    for lab, values in scores.items(): np.save(folder/(lab+'-recall.f64.npy'), values)
    np.save(folder/'query-delta.f64.npy', delta)
    inference = analyze(name, case, delta, columns(), SEED, folder)
    write(folder/'complete.json', {'status': 'complete', 'utc': now(), 'name': name, 'dimension': d,
        'references': 262144, 'queries': 2048, 'budgets': BUDGETS, 'inference': inference,
        'means': {k: v.mean(0).tolist() for k, v in scores.items()}, 'arms': arms,
        'zero_coordinate_and_score_replay_bitexact': True, 'zero_map_ties': zero_ties,
        'parent_RMS_radius': radius, 'composition_and_scoring_seconds': composition_and_scoring_seconds,
        'reused_projection_seconds': {'global': pr['maps']['flat263-long']['projection_seconds'], 'local': er['fine_projection_seconds']},
        'bindings': a.bindings, 'files': {p.name: sha(p) for p in folder.glob('*.npy')},
        'seconds': time.monotonic()-tick,
        'scope': 'One stored FP32 map per fixed alpha; all scoring uses these exact coordinates. Raw-frame query insertion precedes training-only similarity alignment. No query fitting, clipping, additional placement or weight selection.'})
    bytes_guard()
    return {'name': name, 'dimension': d, 'receipt_sha256': sha(folder/'complete.json'), 'seconds': time.monotonic()-tick}


def run():
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); intent = read(H/INTENT)
    write(out/'intent.json', intent); write(out/'fixtures.json', fixture())
    assert intent['local_fractions'] == ALPHAS and intent['controls'] == CONTROLS and intent['budgets'] == BUDGETS
    a = Audit(); a.bind(H/INTENT)
    for stage in intent['dependencies']: a.stage(stage)
    cases = [(n, d) for n in intent['panels'] for d in [2, 3]]
    records = [one(*cases[0], out)]
    gate = timing_gate(records[0]['seconds'], sum(d/2 for _, d in cases[1:]), 1, 10800)
    write(out/'first-case-timing.json', {'status': 'passed', 'utc': now(), **gate})
    for name, d in cases[1:]:
        records.append(one(name, d, out))
        write(out/'progress.json', {'status': 'static_blend_evaluation', 'utc': now(), 'complete': len(records), 'total': 16})
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
        'cases': records, 'first_case_timing_gate': gate, 'bindings': a.bindings,
        'artifact_bytes': bytes_guard(), 'fresh_roles_closed': True, 'automatic_recipe_selection': False})


if __name__ == '__main__':
    with threadpool_limits(limits=2): run()
