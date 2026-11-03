"""Keep maps and original placements fixed; change only reference context."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
from pathlib import Path
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, guard, now, read, sha, write
from projection import project
from scaled_math import placement_check, timing_gate
from followup_stats import analyze
from family_context_math import (BUDGETS, MAPS, POPULATIONS, bound, bytes_guard,
    columns, contrasts, component_scores, component_view)


def one(name, d, output):
    numba.set_num_threads(2)
    with threadpool_limits(limits=2):
        return inner(name, d, Path(output))


def inner(name, d, out):
    tick = time.monotonic()
    key = f'{name}-{d}d'
    folder = out/key
    folder.mkdir()
    source = H/'family-context-source-v1'/name
    sr = read(source/'complete.json')
    roles = H/'family-context-roles-v1'/name
    assert sr['role_receipt_sha256'] == sha(roles/'complete.json')
    n = sr['added_rows_each']
    bindings = {str(p/'complete.json'): sha(p/'complete.json') for p in [source, roles]}
    def load(root, filename):
        bindings[str(root/'complete.json')] = sha(root/'complete.json')
        bindings[str(root/filename)] = sha(root/filename)
        return bound(root, filename)
    static, large = H/'static-evaluation-v2'/key, H/'large-evaluation-v1'/key
    parent, largefit = H/'parent-maps-v2'/key, H/'large-maps-v1'/key
    zoom = H/'zoom-evaluation-v1'/key
    old = {
        'small_whole250': load(static, 'whole250-projected.f32.npy'),
        'large_flat263long': load(large, 'flat263-long-projected.f32.npy'),
        'parent100': load(static, 'parent100-projected.f32.npy'),
        'fine': load(zoom, 'per-view-raw.f32.npy'),
    }
    baseline = {
        'small_whole250': load(static, 'whole250-recall.f64.npy'),
        'large_flat263long': load(large, 'flat263-long-recall.f64.npy'),
        'small_fine15_policy': load(zoom, 'fine15-recall.f64.npy'),
    }
    assert all(p.shape == (264192, d) for p in old.values())
    fits = {'small_whole250': (parent, 'whole250-restart.f32.npy', 'small'),
            'large_flat263long': (largefit, 'flat263-long.f32.npy', 'large'),
            'parent100': (parent, 'parent100.f32.npy', 'small')}
    extra, placements = {}, {}
    for label, (root, f, size) in fits.items():
        fixed = load(root, f)
        nn, cosine = load(source, size+'-nearest.i32.npy'), load(source, size+'-cosine.f64.npy')
        chosen, expected, check = placement_check(fixed, nn, cosine)
        start = time.monotonic()
        extra[label] = project(fixed, nn, cosine, batch=256, parallel=True)
        seconds = time.monotonic()-start
        np.testing.assert_array_equal(extra[label][chosen], expected)
        placements[label] = {'qualification': check, 'incremental_projection_seconds': seconds, 'rows': 2*n}
        np.save(folder/(label+'-extra.f32.npy'), extra[label])
    source_d = source/f'{d}d'
    assert sr['dimension_receipts'][str(d)] == sha(source_d/'complete.json')
    dr = read(source_d/'complete.json')
    old_source = H/'zoom-neighbors-v1'/key
    assert dr['old_zoom_source_receipt_sha256'] == sha(old_source/'complete.json')
    old_route = np.load(old_source/'route.u8.npy')
    assert sha(old_source/'route.u8.npy') == read(old_source/'complete.json')['route_sha256']
    bindings[str(old_source/'complete.json')] = sha(old_source/'complete.json')
    bindings[str(old_source/'route.u8.npy')] = sha(old_source/'route.u8.npy')
    route = load(source_d, 'route.u8.npy')
    assert route.shape == (2*n,)
    extra['fine'] = np.empty((2*n, d), np.float32)
    seen = np.zeros(2*n, np.uint8)
    fine_checks, fine_seconds = [], 0.
    for w in range(16):
        guard()
        root = source_d/f'w{w:02d}'
        assert dr['windows'][w]['receipt_sha256'] == sha(root/'complete.json')
        wr = read(root/'complete.json')
        assert wr['training_window_ids_sha256'] == sha(parent/f'window{w:02d}-ids.i32.npy')
        positions = load(root, 'assigned-positions.i32.npy')
        np.testing.assert_array_equal(positions, np.flatnonzero(route == w))
        fixed = load(H/'local-maps-v2'/key, f'w{w:02d}-raw.f32.npy')
        nn, cosine = load(root, 'nearest.i32.npy'), load(root, 'cosine.f64.npy')
        chosen, expected, check = placement_check(fixed, nn, cosine)
        start = time.monotonic()
        points = project(fixed, nn, cosine, batch=256, parallel=True)
        fine_seconds += time.monotonic()-start
        np.testing.assert_array_equal(points[chosen], expected)
        extra['fine'][positions] = points
        seen[positions] += 1
        fine_checks.append({'window': w, 'placement_check': check})
    assert np.all(seen == 1) and np.isfinite(extra['fine']).all()
    placements['fine'] = {'windows': fine_checks, 'incremental_projection_seconds': fine_seconds, 'rows': 2*n}
    np.save(folder/'fine-extra.f32.npy', extra['fine'])
    components, score_checks, strata = {}, {}, {}
    retained = load(roles, 'retained-companion-count.i32.npy')
    for p, pop in enumerate(POPULATIONS):
        guard()
        start = time.monotonic()
        truthroot = source/pop
        assert sr['population_receipts'][pop] == sha(truthroot/'complete.json')
        truth = [load(truthroot, f) for f in ['truth-indptr.i64.npy', 'truth-indices.i32.npy',
            'truth-weights.f64.npy', 'truth-within-family-weights.f64.npy']]
        current, checks = {}, {}
        section = slice(p*n, (p+1)*n)
        for label in fits:
            refs = np.concatenate([old[label][:262144], extra[label][section]])
            np.testing.assert_array_equal(refs[:262144], old[label][:262144])
            values, check = component_scores(refs, old[label][262144:], *truth)
            current[label], checks[label] = values, check
        allroute = np.r_[old_route[:262144], route[section]]
        allfine = np.concatenate([old['fine'][:262144], extra['fine'][section]])
        np.testing.assert_array_equal(allfine[:262144], old['fine'][:262144])
        fine, coverage, qseen = np.empty((2048, 2, 3)), np.empty(2048), np.zeros(2048, np.uint8)
        fine_checks = []
        for w in range(16):
            refids = np.flatnonzero(allroute == w).astype(np.int32)
            qids = np.flatnonzero(old_route[262144:] == w).astype(np.int32)
            if len(qids):
                values, cov, check = component_view(refids, allfine[refids], qids,
                    old['fine'][262144:][qids], *truth, 262144+n)
                fine[qids], coverage[qids] = values, cov
                qseen[qids] += 1
            else:
                check = {'no_queries': True}
            fine_checks.append({'window': w, 'components': check})
        assert np.all(qseen == 1)
        current['small_fine15_policy'] = np.concatenate([fine[:, :1, :], current['parent100'][:, 1:, :]], axis=1)
        del current['parent100']
        components[pop] = current
        checks['fine'] = {'windows': fine_checks, 'mean_route_coverage': float(coverage.mean())}
        checks['scoring_seconds'] = time.monotonic()-start
        for label in MAPS:
            values = current[label]
            for j, suffix in enumerate(['recall', 'within-family-recall', 'outside-family-recall']):
                np.save(folder/f'{pop}-{label}-{suffix}.f64.npy', values[:, :, j])
            if n == 0:
                np.testing.assert_array_equal(values[:, :, 0], baseline[label])
                np.testing.assert_array_equal(values[:, :, 1], np.zeros_like(baseline[label]))
                np.testing.assert_array_equal(values[:, :, 2], baseline[label])
        np.save(folder/(pop+'-fine-components.f64.npy'), fine)
        np.save(folder/(pop+'-route-coverage.f64.npy'), coverage)
        source_mass = load(truthroot, 'query-within-family-source-mass.f64.npy')
        masks = {'retained_companions_0': retained == 0, 'retained_companions_1': retained == 1,
            'retained_companions_2_to_4': (retained >= 2)&(retained <= 4), 'retained_companions_5_to_16': retained >= 5,
            'source_family_mass_0': source_mass == 0, 'source_family_mass_0_to_half': (source_mass > 0)&(source_mass < .5),
            'source_family_mass_half_to_one': (source_mass >= .5)&(source_mass < 1-1e-13), 'source_family_mass_one': source_mass >= 1-1e-13}
        strata[pop] = {label: {'queries': int(mask.sum()), 'eligible': bool(mask.sum() >= 40),
            'component_means': {m: v[mask].mean(0).tolist() if mask.any() else None for m, v in current.items()}}
            for label, mask in masks.items()}
        score_checks[pop] = checks
        write(folder/'progress.json', {'status': 'family_context_populations', 'utc': now(), 'complete': p+1, 'total': 2})
    scores = {pop: {m: v[:, :, 0] for m, v in values.items()} for pop, values in components.items()}
    delta = contrasts(scores)
    inference = analyze(name, key, delta, columns(), 202610182810, folder)
    np.save(folder/'query-delta.f64.npy', delta)
    for label, v in baseline.items():
        np.save(folder/('base-'+label+'-recall.f64.npy'), v)
    record = {'status': 'complete', 'utc': now(), 'name': name, 'dimension': d, 'references': 262144+n,
        'added_rows_each': n, 'means': {p: {m: v.mean(0).tolist() for m, v in x.items()} for p, x in scores.items()},
        'component_means': {p: {m: v.mean(0).tolist() for m, v in x.items()} for p, x in components.items()},
        'base_means': {m: v.mean(0).tolist() for m, v in baseline.items()}, 'descriptive_strata': strata,
        'inference': inference, 'placements': placements, 'score_checks': score_checks,
        'unchanged_original_query_and_reference_coordinates': True, 'zero_addition_exact_score_replay': n == 0,
        'bindings': bindings, 'files': {p.name: sha(p) for p in folder.glob('*.npy')},
        'seconds': time.monotonic()-tick, 'new_fits': 0, 'fresh_validation_quality_opened': False,
        'scope': 'Bounded same-family reference intervention, changed source15 task, fixed maps and original placements. Five corpus families; model pairs not independent corpora. Finepolicy is multiview.'}
    write(folder/'complete.json', record)
    bytes_guard()
    return {'name': name, 'dimension': d, 'seconds': record['seconds'], 'receipt_sha256': sha(folder/'complete.json')}


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'family-context-intent-v1.json')
    write(out/'intent.json', intent)
    cases = [('jina-pile', 2)]+[(n, d) for n in intent['panels'] for d in [2, 3] if (n, d) != ('jina-pile', 2)]
    results = [one(*cases[0], str(out))]
    firstn = read(H/'family-context-roles-v1/jina-pile/complete.json')['added_rows_each']
    units = sum(d/2*max(1, read(H/'family-context-roles-v1'/n/'complete.json')['added_rows_each']/firstn) for n, d in cases[1:])
    gate = timing_gate(results[0]['seconds'], units, 2, 3600)
    write(out/'first-case-timing.json', {'status': 'passed', 'utc': now(), 'first': list(cases[0]), **gate})
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
        pending = [pool.submit(one, n, d, str(out)) for n, d in cases[1:]]
        for future in as_completed(pending):
            results.append(future.result())
            write(out/'progress.json', {'status': 'family_context_evaluation', 'utc': now(), 'complete': len(results), 'total': 16})
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'cases': results,
        'seconds': time.monotonic()-tick, 'first_case_timing_gate': gate, 'artifact_bytes': bytes_guard()})


if __name__ == '__main__':
    run()
