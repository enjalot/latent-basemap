"""Reuse fixed fits/query coordinates; project only 786432 extra references."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, guard, read, write, sha, now
from projection import project
from scaled_math import placement_check, view_scores, timing_gate
from wide_evaluation import qualify_placement
from wide_context_math import bound, sparse_scores, OLD, NREF, NQ
from hierarchy_wide_math import PREFIX, INTENT, BUDGETS, SEED, CORE, columns, contrasts, bytes_guard
from followup_stats import analyze

TRUTH = ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy']


def receipt(root, bindings):
    path = root/'complete.json'; bindings[str(path)] = sha(path)
    result = read(path); assert result['status'] == 'complete'
    return result


def fine(name, d, output, label):
    tick = time.monotonic(); key = f'{name}-{d}d'; folder = output/label; folder.mkdir()
    bindings = {}
    if label == 'fine200long':
        base = 'parent200_local33'; cell = 'parent200_local100'
        source = H/'scaled-wide-source-v1'/key/base
        oldsource = H/'scaled-local-source-v1'/key/base
        fits = H/'hierarchy-duration-maps-v1'/key/cell
        old = H/'hierarchy-duration-evaluation-v1'/key
        oldpointsfile, oldscorefile = cell+'-per-view.f32.npy', cell+'-fine-recall.f64.npy'
    else:
        assert label == 'fine263long'; base = 'parent263_local100'
        source = H/(PREFIX+'source-v2')/key/base
        oldsource = H/'backbone-hierarchy-source-v1'/key/base
        fits = H/'backbone-hierarchy-maps-v1'/key/base
        old = H/'backbone-hierarchy-evaluation-v1'/key
        oldpointsfile, oldscorefile = 'per-view-raw.f32.npy', 'fine263-recall.f64.npy'
    sr, osr, fr, er = [receipt(p, bindings) for p in [source, oldsource, fits, old]]
    assert sr['old_source_allocation_receipt_sha256'] == sha(oldsource/'complete.json')
    route = bound(source, 'route.u8.npy', sr)
    oldroute = bound(oldsource, 'route.u8.npy', osr)
    np.testing.assert_array_equal(route[:OLD], oldroute[:OLD])
    np.testing.assert_array_equal(route[NREF:], oldroute[OLD:])
    oldpoints = bound(old, oldpointsfile, er)
    assert oldpoints.shape == (OLD+NQ, d)
    points = np.empty((NREF+NQ, d), np.float32)
    points[:OLD], points[NREF:] = oldpoints[:OLD], oldpoints[OLD:]
    truthroot, prefixroot = H/'wide-source-v2'/name, H/'source-search-v1'/name
    tr, ptr = receipt(truthroot, bindings), receipt(prefixroot, bindings)
    truth, prefix_truth = [tuple(bound(root, f, r) for f in TRUTH) for root, r in [(truthroot, tr), (prefixroot, ptr)]]
    values, replay, coverage = np.empty((NQ, 2)), np.empty((NQ, 2)), np.empty(NQ)
    seen, seenq = np.zeros(NREF-OLD, np.uint8), np.zeros(NQ, np.uint8)
    checks, projection_seconds, score_seconds = [], 0., 0.
    for w in range(16):
        guard(); root, oldroot = source/f'w{w:02d}', oldsource/f'w{w:02d}'
        r, oldr = receipt(root, bindings), receipt(oldroot, bindings)
        assert r == sr['windows'][w] and oldr == osr['windows'][w]
        assert r['original_window_receipt_sha256'] == sha(oldroot/'complete.json')
        assert r['window_ids_sha256'] == oldr['window_ids_sha256']
        fit = fr['fits'][w]
        ancestry = fit.get('graph_receipt_sha256') or fit['ancestry']['bindings'][str(oldroot/'complete.json')]
        assert ancestry == sha(oldroot/'complete.json')
        assert fit['fit']['epochs'] == 100 and fit['fit']['row_epochs'] == 24576*100
        positions = bound(root, 'extra-positions.i32.npy', r)
        np.testing.assert_array_equal(positions, np.flatnonzero(route[OLD:NREF] == w)+OLD)
        nn, cosine = bound(root, 'nearest.i32.npy', r), bound(root, 'cosine.f64.npy', r)
        oldpos = bound(oldroot, 'assigned-positions.i32.npy', oldr)
        oldnn, oldcos = bound(oldroot, 'nearest.i32.npy', oldr, mmap=True), bound(oldroot, 'support-cosine.f64.npy', oldr, mmap=True)
        fixed = bound(fits, f'w{w:02d}-raw.f32.npy', fr)
        chosen, expected, check = placement_check(fixed, nn, cosine)
        a, b = min(4, len(oldnn)), min(4, len(nn))
        mixed = qualify_placement(fixed, np.r_[oldnn[:a], nn[:b]], np.r_[oldcos[:a], cosine[:b]], oldpoints[oldpos[:a]], a) if a+b else {'empty_window': True}
        start = time.monotonic()
        extra = project(fixed, nn, cosine, batch=256, parallel=True) if len(nn) else np.empty((0, d), np.float32)
        projection_seconds += time.monotonic()-start
        np.testing.assert_array_equal(extra[chosen], expected)
        points[positions] = extra; seen[positions-OLD] += 1
        refs, qids = np.flatnonzero(route[:NREF] == w), np.flatnonzero(route[NREF:] == w)
        if len(qids):
            start = time.monotonic()
            values[qids], coverage[qids], witness = view_scores(refs, points[refs], qids, points[NREF+qids], *truth, global_references=NREF)
            prefix = refs[refs < OLD]
            replay[qids], _, oldwitness = view_scores(prefix, points[prefix], qids, points[NREF+qids], *prefix_truth, global_references=NREF)
            score_seconds += time.monotonic()-start; seenq[qids] += 1
        else: witness, oldwitness = {'no_queries': True}, {'no_queries': True}
        checks.append({'window': w, 'extra_references': len(positions), 'references': len(refs), 'queries': len(qids),
            'placement_check': check, 'mixed_placement': mixed, 'production_witnesses_bitexact': True,
            'score_audit': witness, 'prefix_score_audit': oldwitness})
        write(output/'progress.json', {'status': 'extension_fine_projection', 'utc': now(), 'label': label, 'complete': w+1, 'total': 16})
    assert np.all(seen == 1) and np.all(seenq == 1) and np.isfinite(points).all()
    np.testing.assert_array_equal(points[:OLD], oldpoints[:OLD]); np.testing.assert_array_equal(points[NREF:], oldpoints[OLD:])
    np.testing.assert_array_equal(replay, bound(old, oldscorefile, er))
    for filename, value in [('per-view-raw.f32.npy', points), ('fine-recall.f64.npy', values), ('source-route-coverage.f64.npy', coverage)]:
        np.save(folder/filename, value)
    os.link(source/'route.u8.npy', folder/'route.u8.npy')
    write(folder/'complete.json', {'status': 'complete', 'utc': now(), 'label': label, 'name': name, 'dimension': d,
        'references': NREF, 'queries': NQ, 'windows': checks, 'old_prefix_query_coordinates_and_scores_bitexact': True,
        'projection_seconds': projection_seconds, 'score_seconds': score_seconds, 'seconds': time.monotonic()-tick,
        'bindings': bindings, 'files': {p.name: sha(p) for p in folder.glob('*.npy')}})
    return values


def flat(name, d, folder, bindings):
    key = f'{name}-{d}d'; root = H/'backbone-hierarchy-flat-v1'/key
    old = H/'backbone-hierarchy-evaluation-v1'/key
    source = H/'wide-source-v2'/name
    fr, er, sr = [receipt(p, bindings) for p in [root, old, source]]
    fixed = bound(root, 'flat413-long.f32.npy', fr)
    oldpoints = bound(old, 'flat413-long-projected.f32.npy', er)
    nn, cosine = bound(source, 'large-nearest.i32.npy', sr, mmap=True), bound(source, 'large-cosine.f64.npy', sr, mmap=True)
    chosen, expected, check = placement_check(fixed, nn[OLD:NREF], cosine[OLD:NREF])
    mixedids = np.r_[np.arange(4), NREF+np.arange(4), OLD+np.arange(4)]
    mixed = qualify_placement(fixed, nn[mixedids], cosine[mixedids], np.r_[oldpoints[:4], oldpoints[OLD:OLD+4]], 8)
    points = np.empty((NREF+NQ, d), np.float32); points[:OLD], points[NREF:] = oldpoints[:OLD], oldpoints[OLD:]
    start = time.monotonic()
    def progress(done, total):
        write(folder/'progress.json', {'status': 'extension_flat_projection', 'utc': now(), 'complete': done, 'total': total})
    points[OLD:NREF] = project(fixed, nn[OLD:NREF], cosine[OLD:NREF], batch=256, parallel=True, progress=progress)
    seconds = time.monotonic()-start; np.testing.assert_array_equal(points[OLD+chosen], expected)
    np.testing.assert_array_equal(points[:OLD], oldpoints[:OLD]); np.testing.assert_array_equal(points[NREF:], oldpoints[OLD:])
    prefixroot = H/'source-search-v1'/name; ptr = receipt(prefixroot, bindings)
    truth, prefix_truth = [tuple(bound(r, f, v) for f in TRUTH) for r, v in [(source, sr), (prefixroot, ptr)]]
    replay, prefix_check = sparse_scores(points[:OLD], points[NREF:], prefix_truth, BUDGETS[:4], witness_count=32)
    np.testing.assert_array_equal(replay, bound(old, 'flat413_long-recall.f64.npy', er))
    values, score_check = sparse_scores(points[:NREF], points[NREF:], truth, BUDGETS, witness_count=32)
    np.save(folder/'flat413_long-projected.f32.npy', points)
    return values, {'projection_seconds': seconds, 'placement_check': check, 'mixed_placement': mixed,
        'production_witnesses_bitexact': True, 'old_prefix_query_coordinates_and_scores_bitexact': True,
        'prefix_score_audit': prefix_check, 'score_audit': score_check}


def one(name, d, output, mode):
    numba.set_num_threads(2)
    with threadpool_limits(limits=2):
        tick = time.monotonic(); key = f'{name}-{d}d'; folder = Path(output)/key; folder.mkdir()
        if mode == 'local200':
            fine(name, d, folder, 'fine200long')
            write(folder/'complete.json', {'status': 'complete', 'utc': now(), 'name': name, 'dimension': d,
                'fine_receipt_sha256': sha(folder/'fine200long'/'complete.json'), 'seconds': time.monotonic()-tick})
        else:
            assert mode == 'evaluate'; bindings = {}
            earlier = H/(PREFIX+'local200-v1')/key; er = receipt(earlier, bindings)
            receipt(earlier/'fine200long', bindings)
            assert er['fine_receipt_sha256'] == sha(earlier/'fine200long'/'complete.json')
            shutil.copytree(earlier/'fine200long', folder/'fine200long', copy_function=os.link)
            scores = {'fine200long': bound(folder/'fine200long', 'fine-recall.f64.npy')}
            scores['fine263long'] = fine(name, d, folder, 'fine263long')
            scores['flat413_long'], flatcheck = flat(name, d, folder, bindings)
            wide = H/'wide-evaluation-v2'/key; wr = receipt(wide, bindings)
            for label, oldlabel in [('parent200', 'large_coarse200'), ('flat263_long', 'large_flat263long')]:
                assert wr['budgets'] == BUDGETS
                scores[label] = bound(wide, oldlabel+'-recall.f64.npy', wr)
                os.link(wide/(oldlabel+'-projected.f32.npy'), folder/(label+'-projected.f32.npy'))
            mature = H/'scaled-wide-evaluation-v2'/key/'parent200_local33'
            mr = receipt(mature, bindings); scores['fine200short'] = bound(mature, 'fine-recall.f64.npy', mr)
            for policy, fine_label, parent in [('long_local_fine15', 'fine200long', 'parent200'), ('backbone_fine15', 'fine263long', 'flat263_long')]:
                scores[policy] = np.column_stack([scores[fine_label][:, 0], scores[parent][:, 1:]])
                np.testing.assert_array_equal(scores[policy][:, 1:], scores[parent][:, 1:])
            for label, values in scores.items(): np.save(folder/(label+'-recall.f64.npy'), values)
            delta = contrasts(scores); assert delta.shape == (NQ, 20)
            np.save(folder/'query-delta.f64.npy', delta)
            inference = analyze(name, key, delta, columns(), SEED, folder)
            diagnostics = {}
            for label, fine_label in [('long_local_fine15', 'fine200long'), ('backbone_fine15', 'fine263long')]:
                transition = np.diff(scores[label], axis=1)
                diagnostics[label] = {'nonmonotone_query_fraction': float(np.mean(np.any(transition < -1e-13, axis=1))),
                    'mean_route_source_coverage': float(bound(folder/fine_label, 'source-route-coverage.f64.npy').mean()),
                    'transitions': [{'from_budget': a, 'to_budget': b, 'loss_fraction': float(np.mean(transition[:, j] < -1e-13)),
                        'mean_delta': float(transition[:, j].mean()), 'quantiles': np.quantile(transition[:, j], [0, .05, .5, .95, 1]).tolist()}
                        for j, (a, b) in enumerate(zip(BUDGETS[:-1], BUDGETS[1:]))]}
            write(folder/'complete.json', {'status': 'complete', 'utc': now(), 'name': name, 'dimension': d,
                'references': NREF, 'queries': NQ, 'budgets': BUDGETS, 'inference': inference,
                'means': {k: v.mean(0).tolist() for k, v in scores.items()}, 'flat_checks': flatcheck, 'policy_diagnostics': diagnostics,
                'fine_receipts': {k: sha(folder/k/'complete.json') for k in ['fine200long', 'fine263long']},
                'bindings': bindings, 'files': {p.name: sha(p) for p in folder.glob('*.npy')}, 'seconds': time.monotonic()-tick,
                'scope': read(H/INTENT)['interpretation_limits']})
        bytes_guard()
        return {'name': name, 'dimension': d, 'seconds': time.monotonic()-tick, 'receipt_sha256': sha(folder/'complete.json')}


def run(mode):
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); intent = read(H/INTENT)
    assert intent['status'] == 'registered_before_new_reference_outcomes'
    write(out/'intent.json', intent); jobs = [(n, d) for n in CORE for d in [2, 3]]
    for stage in intent['dependencies'][mode]:
        t = read(H/stage/'terminal.json'); assert t['status'] == 'complete' and t['summary_sha256'] == sha(H/stage/'summary.json')
    if mode in ['source', 'evaluate']:
        amendment = read(H/'hierarchy-wide-extension-source-recovery-v1.json')
        assert amendment['status'] == 'invalid_empty_source_replaced_before_downstream_outcomes'
        assert amendment['original_science_intent_sha256'] == sha(H/INTENT)
        if mode == 'evaluate':
            t = read(H/(PREFIX+'source-v2')/'terminal.json')
            assert t['status'] == 'complete' and t['summary_sha256'] == sha(H/(PREFIX+'source-v2')/'summary.json')
            for name, d in jobs:
                root = H/(PREFIX+'source-v2')/f'{name}-{d}d'
                r = read(root/'complete.json'); assert set(r['allocation_receipts']) == {'parent263_local100'}
                part = root/'parent263_local100'; assert r['allocation_receipts']['parent263_local100'] == sha(part/'complete.json')
                pr = read(part/'complete.json'); assert len(pr['windows']) == 16
                assert sum(x['extra_references'] for x in pr['windows']) == NREF-OLD
    if mode == 'qualify':
        from scaled_math import fixture
        numba.set_num_threads(2)
        checked = fixture(); bindings = {}; records = []
        assert len(columns()) == len({(c['candidate'], c['control'], c['space'], c['budget']) for c in columns()}) == 20
        for name, d in jobs:
            key = f'{name}-{d}d'; base = 'parent200_local33'; cell = 'parent200_local100'
            source = H/'scaled-wide-source-v1'/key/base
            oldsource = H/'scaled-local-source-v1'/key/base
            fits = H/'hierarchy-duration-maps-v1'/key/cell
            old = H/'hierarchy-duration-evaluation-v1'/key
            sr, osr, fr, er = [receipt(p, bindings) for p in [source, oldsource, fits, old]]
            route, oldroute = bound(source, 'route.u8.npy', sr), bound(oldsource, 'route.u8.npy', osr)
            np.testing.assert_array_equal(route[:OLD], oldroute[:OLD]); np.testing.assert_array_equal(route[NREF:], oldroute[OLD:])
            w = 0; root, oldroot = source/'w00', oldsource/'w00'
            nr, onr = receipt(root, bindings), receipt(oldroot, bindings)
            fixed = bound(fits, 'w00-raw.f32.npy', fr)
            ids = bound(oldroot, 'assigned-positions.i32.npy', onr)[:4]
            assert len(ids) == 4
            nn, cos = bound(root, 'nearest.i32.npy', nr)[:4], bound(root, 'cosine.f64.npy', nr)[:4]
            oldnn, oldcos = bound(oldroot, 'nearest.i32.npy', onr, mmap=True)[:4], bound(oldroot, 'support-cosine.f64.npy', onr, mmap=True)[:4]
            expected = bound(old, cell+'-per-view.f32.npy', er)[ids]
            q = qualify_placement(fixed, np.r_[oldnn, nn], np.r_[oldcos, cos], expected, 4)
            assert fr['fits'][0]['ancestry']['bindings'][str(oldroot/'complete.json')] == sha(oldroot/'complete.json')
            records.append({'name': name, 'dimension': d, 'whole_original_routes_bitexact': True, 'actual_old_new_placement': q})
        write(out/'bindings.json', bindings)
        extra = {'sparse_scoring_fixture': checked, 'verified_bindings': len(bindings), 'bindings_sha256': sha(out/'bindings.json')}
    elif mode == 'source':
        import torch
        from gpu import Lease
        from wide_source import qualify_normalization
        from scaled_wide_source import one as source_one
        normalization = qualify_normalization(); torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        records = []
        with Lease('hierarchy-transfer-wide-backbone-source') as lease:
            torch.cuda.set_per_process_memory_fraction(.8)
            for i, (name, d) in enumerate(jobs):
                records.append(source_one(name, d, out, lease, 'backbone-hierarchy-parents-v1', 'backbone-hierarchy-source-v1', ['parent263_local100']))
                root = out/f'{name}-{d}d'
                actual = read(root/'complete.json')
                assert set(actual['allocation_receipts']) == {'parent263_local100'}
                ar = read(root/'parent263_local100'/'complete.json')
                assert len(ar['windows']) == 16 and sum(x['extra_references'] for x in ar['windows']) == NREF-OLD
                bytes_guard()
                if i == 0:
                    dims = {n: read(H/'training-panels-v1'/n/'complete.json')['dim'] for n in CORE}
                    gate = timing_gate(records[0]['seconds'], sum(dims[n] for n, _ in jobs[1:])/dims[name], 1, 21600)
                    write(out/'first-case-timing.json', {'status': 'passed', 'utc': now(), **gate})
                write(out/'progress.json', {'status': 'extension_source', 'utc': now(), 'complete': len(records), 'total': 8})
        extra = {'normalization_qualification': normalization}
    else:
        workers = 4; assert int(os.environ['TRANSFER_THREADS']) == 8
        records = [one(*jobs[0], str(out), mode)]
        reserve = 21600 if mode == 'local200' else 10800
        gate = timing_gate(records[0]['seconds'], sum(d/2 for _, d in jobs[1:]), workers, reserve)
        write(out/'first-case-timing.json', {'status': 'passed', 'utc': now(), **gate})
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
            futures = [pool.submit(one, n, d, str(out), mode) for n, d in jobs[1:]]
            for future in as_completed(futures):
                records.append(future.result())
                write(out/'progress.json', {'status': 'extension_'+mode, 'utc': now(), 'complete': len(records), 'total': 8})
        extra = {'first_case_timing_gate': gate}
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'mode': mode, 'cases': records,
        'seconds': time.monotonic()-tick, 'artifact_bytes': bytes_guard(), 'fresh_roles_closed': True, **extra})


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--mode', choices=['qualify', 'source', 'local200', 'evaluate'], required=True)
    a = p.parse_args()
    with threadpool_limits(limits=2): run(a.mode)
