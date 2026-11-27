"""Qualify full-context core updates against the all-row unchanged optimizer."""
import os
import time
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, read, write, now, sha, checked, guard
from monet_pinned_core import fuzzy_graph, continue_layout
from monet_full_context_core import continue_core
from monet_fit_canary import VENDOR

OUT = H/'monet-full-context-canary-v1'


def check():
    guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def run():
    started = time.monotonic(); plan = read(H/'monet-full-context-canary-intent-v1.json')
    write(OUT/'contract.json', plan)
    for path, digest in plan['input_sha256'].items(): checked(path, digest)
    for name, digest in read(VENDOR/'manifest.json').items(): checked(VENDOR/name, digest)
    records = []
    for d in [2, 3]:
        check(); key = f'{d}d-w00'; parent = H/'monet-parent-fits-v1'/key
        pr = read(parent/'complete.json'); checked(parent/'parent100-local.f32.npy', pr['files']['parent100-local.f32.npy'])
        raw = np.load(parent/'parent100-local.f32.npy')
        graphroot = H/'monet-local-graphs-v1'/key; gr = read(graphroot/'complete.json')
        for name in ['neighbors-with-self.i32.npy', 'cosdist-with-self.f32.npy']: checked(graphroot/name, gr['files'][name])
        seed = 2026101943+d*100
        graph, _, _ = fuzzy_graph(np.load(graphroot/'neighbors-with-self.i32.npy'), np.load(graphroot/'cosdist-with-self.f32.npy'), seed)
        write(OUT/'progress.json', {'status': 'qualifying_full_parent_context', 'utc': now(), 'dimension': d})
        reference, reference_record = continue_layout(raw, graph, 100, seed, None, check)
        all_core, all_record = continue_core(raw, graph, np.arange(len(raw), dtype=np.int32), 100, seed, check)
        np.testing.assert_array_equal(reference, all_core)
        geometry = H/'monet-child-graphs-v2'/key; geometry_record = read(geometry/'complete.json')
        checked(geometry/'owner.i8.npy', geometry_record['files']['owner.i8.npy'])
        owner = np.load(geometry/'owner.i8.npy'); core = np.flatnonzero(owner == 0).astype(np.int32)
        partial, partial_record = continue_core(raw, graph, core, 100, seed, check)
        assert np.any(partial != raw[core])
        # Independently enumerate every retained attractive edge for every core
        # row and compare against the row-sliced full graph's CSR representation.
        pruned = graph.copy(); pruned.data[pruned.data < pruned.data.max()/100] = 0; pruned.eliminate_zeros()
        subset = pruned[core].tocsr()
        for i, row in enumerate(core):
            left, right = pruned.indptr[row:row+2]; lo, hi = subset.indptr[i:i+2]
            np.testing.assert_array_equal(subset.indices[lo:hi], pruned.indices[left:right])
            np.testing.assert_array_equal(subset.data[lo:hi], pruned.data[left:right])
        destination = OUT/key; destination.mkdir()
        np.save(destination/'all-core.f32.npy', all_core); np.save(destination/'partial-core.f32.npy', partial)
        np.save(destination/'core-indices.i32.npy', core)
        record = {'status': 'complete', 'dimension': d, 'window': 0,
                  'all_core_bit_exact_unchanged_full_optimizer': True,
                  'all_retained_core_edges_enumerated_exactly': True, 'core_moved': True,
                  'reference': reference_record, 'all_core': all_record, 'partial_core': partial_record,
                  'files': {p.name: sha(p) for p in destination.glob('*.npy')},
                  'parent_receipt_sha256': sha(parent/'complete.json'), 'graph_receipt_sha256': sha(graphroot/'complete.json'),
                  'candidate_quality_computed': False}
        write(destination/'complete.json', record); records.append(record)
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-started,
          'dimensions': records, 'qualification_passed': True, 'candidate_quality_computed': False,
          'scope': 'Numerical qualification of core-only updates with full parent attraction/negative context. No query data read or quality scored.'})


if __name__ == '__main__':
    with threadpool_limits(limits=4): run()
