"""Replay retained conditional and local engines on query-only inputs."""
import argparse
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, C, PRIOR, guard, write, sha, now
from incumbent_helpers import conditional_math, validate_dependencies, legacy
from fresh_incumbent_math import Strong

def conditional(s, out):
    tick = time.monotonic(); native, _ = s.upstream('native'); source, sr = s.upstream('source')
    assert sr['source_rebuild_qualified']
    evaluation = validate_dependencies(); checks = []
    oldnn = np.load(C/'support4m-graph-v1/placement-search/nearest.u32.npy', mmap_mode='r')[:32]
    oldcos = np.load(C/'support4m-graph-v1/placement-search/cosine.f32.npy', mmap_mode='r')[:32]
    nn = s.old_array(source/'global', 'nearest.u32.npy'); cos = s.old_array(source/'global', 'cosine.f32.npy')
    for d in [2, 3]:
        helper = conditional_math(d, evaluation)
        oldnative = s.old_array(native, f'old32-native-{d}d.f32.npy', True)
        direct = s.old_array(native, f'native-{d}d.f32.npy', True)
        for mode in ['cold32', 'mixed32plus_queries']:
            guard()
            if mode == 'cold32': x, n, c = oldnative, oldnn, oldcos
            else: x, n, c = np.concatenate([oldnative, direct]), np.concatenate([oldnn, nn]), np.concatenate([oldcos, cos])
            affine, selected, record = helper.place(x, n, c)
            for label, coordinates in [('affine4M', affine), ('selected', selected)]:
                np.testing.assert_array_equal(coordinates[:32], np.load(evaluation.controls(d)[label][0], mmap_mode='r')[:32])
                if mode != 'cold32':
                    if s.mode == 'development_canary':
                        np.testing.assert_array_equal(coordinates[32:], s.old_array(H/'incumbent-conditional-v2', f'{label}-{d}d.f32.npy', True)[s.nref+s.positions])
                    np.save(out/f'{label}-{d}d.f32.npy', coordinates[32:])
            checks.append({'dimension': d, 'mode': mode, 'old32_bitexact': True, 'record': record})
    s.finish(out, seconds=time.monotonic()-tick, queries=len(s.positions), checks=checks,
        conditional_bitexact=s.mode == 'development_canary', source_summary_sha256=sha(source/'summary.json'))

def local(s, out):
    import numba
    from incumbent_local import replay_geometry_mixture
    numba.set_num_threads(1)
    tick = time.monotonic(); native, _ = s.upstream('native'); source, _ = s.upstream('source'); cond, _ = s.upstream('conditional')
    replay_geometry_mixture(out)
    helper = legacy('openalex_confirmation_local'); helper.check = guard
    for f, digest in __import__('common').read(helper.VENDOR/'manifest.json').items(): s.w.bind(helper.VENDOR/f, digest)
    base = s.old_array(native, 'native-2d.f32.npy', True)
    route = s.old_array(source, 'geometry-route.i16.npy', True)
    result = np.empty_like(base); seen = np.zeros(len(base), np.uint8); checks = []
    for window in range(128):
        guard(); key = f'2d-w{window:03d}'; search = source/key; sr = s.w.receipt(search)
        positions = s.old_array(search, 'query-rows.u32.npy')
        np.testing.assert_array_equal(positions, np.flatnonzero(route == window))
        if not len(positions): continue
        fit = PRIOR/'openalex-4m-full-fit-v1'/key; fr = s.w.receipt(fit)
        assert sr['graph_receipt_sha256'] == fr['graph_receipt_sha256']
        raw = np.array(s.old_array(fit, 'local.f32.npy'), copy=True)
        np.testing.assert_array_equal(helper.aligned(raw, fr['alignment']), s.old_array(fit, 'aligned.f64.npy'))
        nn, cosine = s.old_array(search, 'nearest-local.i32.npy'), s.old_array(search, 'cosine.f64.npy')
        for start in range(0, len(positions), 256):
            p = positions[start:start+256]; n, c = nn[start:start+256], cosine[start:start+256]
            placed, record = helper.insert(raw, n, c, mode='standard', check=guard)
            assert record['fixed_reference_unchanged']
            proposed = helper.aligned(placed, fr['alignment']).astype(np.float32)
            capped, _ = helper.totalcap(base[p], proposed)
            np.testing.assert_allclose(helper.scalar_cap(base[p], proposed), capped, atol=2e-6, rtol=1e-7)
            for edge in [0, len(p)-1]:
                single, _ = helper.insert(raw, n[edge:edge+1], c[edge:edge+1], mode='standard', check=guard)
                np.testing.assert_array_equal(single[0], placed[edge])
                if start == 0:
                    public = helper.wrapper_single(raw, n[edge:edge+1], c[edge:edge+1])
                    np.testing.assert_array_equal(public[0], placed[edge])
            if s.mode == 'development_canary':
                previous = H/'incumbent-local-v3'/key
                oldpositions = s.old_array(previous, 'positions.u32.npy')
                chosen = np.searchsorted(oldpositions, s.nref+s.positions[p])
                np.testing.assert_array_equal(oldpositions[chosen], s.nref+s.positions[p])
                np.testing.assert_array_equal(capped, s.old_array(previous, 'coordinates.f32.npy')[chosen])
            result[p] = capped; seen[p] += 1
        checks.append({'window': window, 'queries': len(positions), 'serial_public_batch_edges_bitexact': True,
            'fit_receipt_sha256': s.w.bind(fit/'complete.json'), 'old_query_bitexact': s.mode == 'development_canary'})
        write(out/'progress.json', {'status': 'retained_local_query_placement', 'utc': now(), 'windows': window+1})
    np.testing.assert_array_equal(seen, np.ones_like(seen))
    conditional_points = s.old_array(cond, 'selected-2d.f32.npy', True)
    mixture = helper.mix(conditional_points, result, base)
    proposal = (.15*conditional_points.astype(np.float64)+.85*result.astype(np.float64)).astype(np.float32)
    np.testing.assert_allclose(helper.scalar_cap(base, proposal), mixture, atol=2e-6, rtol=1e-7)
    if s.mode == 'development_canary':
        np.testing.assert_array_equal(mixture, s.old_array(H/'incumbent-local-v3', 'selected085-2d.f32.npy', True)[s.nref+s.positions])
    np.save(out/'selected085-2d.f32.npy', mixture); np.save(out/'local-2d.f32.npy', result)
    s.finish(out, seconds=time.monotonic()-tick, queries=len(base), checks=checks,
        local_mix_bitexact=s.mode == 'development_canary', all_queries_assigned_once=True,
        scope='Recorded-input canary; fresh mode uses qualified rebuilt global/local neighbors. Same retained geometry route and85percent local15percent conditional cap5 rule.')

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--intent-name', required=True); p.add_argument('--mode', choices=['conditional', 'local'], required=True)
    args = p.parse_args()
    with threadpool_limits(limits=2):
        s = Strong(args.intent_name); out = Path(os.environ['TRANSFER_OUT'])
        (conditional if args.mode == 'conditional' else local)(s, out)
