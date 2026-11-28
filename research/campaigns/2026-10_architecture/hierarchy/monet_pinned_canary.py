"""Numerically qualify pinned/free raw-frame continuation; no query quality."""
import os
import time
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, read, write, sha, now, checked, guard
from monet_fit_canary import parameters, VENDOR
from monet_pinned_core import fuzzy_graph, continue_layout, align, GraphOnlyUMAP

OUT = H / 'monet-pinned-canary-v1'


def check():
    guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def run():
    started = time.monotonic(); plan = read(H / 'monet-pinned-canary-intent-v1.json')
    write(OUT / 'contract.json', plan)
    for path, digest in plan['input_sha256'].items(): checked(path, digest)
    for name, digest in read(VENDOR / 'manifest.json').items(): checked(VENDOR/name, digest)
    records = []
    for d in [2, 3]:
        check(); key = f'{d}d-w00'; parent = H / 'monet-parent-fits-v1' / key
        pr = read(parent/'complete.json')
        for name, digest in pr['files'].items(): checked(parent/name, digest)
        graphroot = H / 'monet-child-graphs-v2' / key
        gr = read(graphroot/'complete.json')
        for name, digest in gr['files'].items(): checked(graphroot/name, digest)
        child = graphroot/'child0'; cr = read(child/'complete.json')
        for name, digest in cr['files'].items(): checked(child/name, digest)
        idx = np.load(child/'parent-indices.u32.npy'); owner = np.load(graphroot/'owner.i8.npy')
        raw = np.load(parent/'parent100-local.f32.npy')
        np.testing.assert_array_equal(align(raw, pr['alignment']['parent100']), np.load(parent/'parent100-aligned.f64.npy'))
        initial = np.ascontiguousarray(raw[idx]); pinned = owner[idx] != 0
        knn = np.load(child/'neighbors-with-self.i32.npy')[:, :15].copy()
        dd = np.load(child/'cosdist-with-self.f32.npy')[:, :15].copy()
        seed = 2026101903+d*100
        graph, sigma, rho = fuzzy_graph(knn, dd, seed)
        public = GraphOnlyUMAP(**parameters(d, seed, initial.copy()), precomputed_knn=(knn.copy(), dd.copy(), None))
        public.fit(np.zeros((len(idx), 1), np.float32))
        oracle = public.graph_.tocsr(); oracle.sort_indices()
        np.testing.assert_array_equal(graph.indptr, oracle.indptr)
        np.testing.assert_array_equal(graph.indices, oracle.indices)
        np.testing.assert_array_equal(graph.data, oracle.data)
        np.testing.assert_array_equal(sigma, public._sigmas); np.testing.assert_array_equal(rho, public._rhos)
        write(OUT/'progress.json', {'status': 'qualifying_pin_constraints', 'utc': now(), 'dimension': d})
        free, free_record = continue_layout(initial, graph, 71, seed, None, check)
        wrapped, wrapped_record = continue_layout(initial, graph, 71, seed, np.zeros(len(idx), bool), check)
        np.testing.assert_array_equal(free, wrapped)
        all_fixed, all_record = continue_layout(initial, graph, 71, seed, np.ones(len(idx), bool), check)
        np.testing.assert_array_equal(all_fixed, initial)
        actual, actual_record = continue_layout(initial, graph, 71, seed, pinned, check)
        np.testing.assert_array_equal(actual[pinned], initial[pinned])
        assert np.any(actual[~pinned] != initial[~pinned]) and np.any(free[pinned] != initial[pinned])
        destination = OUT/key; destination.mkdir()
        np.save(destination/'free.f32.npy', free); np.save(destination/'pinned.f32.npy', actual)
        record = {'status': 'complete', 'dimension': d, 'window': 0, 'child': 0,
                  'public_fuzzy_graph_bit_exact': True, 'free_wrapper_bit_exact': True,
                  'all_pins_bit_exact_initial': True, 'halo_fixed_every_epoch': True,
                  'core_moved': True, 'parent_alignment_replayed': True,
                  'runs': {'free': free_record, 'wrapped_free': wrapped_record, 'all_pins': all_record, 'halo': actual_record},
                  'parent_receipt_sha256': sha(parent/'complete.json'),
                  'child_graph_receipt_sha256': sha(child/'complete.json'),
                  'files': {p.name: sha(p) for p in destination.glob('*.npy')},
                  'candidate_quality_computed': False}
        write(destination/'complete.json', record); records.append(record)
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-started,
          'cases': records, 'qualification_passed': True, 'candidate_quality_computed': False,
          'scope': 'Numerical constraint qualification only; no heldout data, no quality comparison.'})


if __name__ == '__main__':
    with threadpool_limits(limits=4): run()
