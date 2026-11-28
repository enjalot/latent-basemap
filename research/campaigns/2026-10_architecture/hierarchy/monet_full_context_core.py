"""Optimize disjoint core rows while retaining the complete parent's context."""
import time
import numpy as np
from monet_fit_canary import umap
from umap import layouts
from umap.umap_ import make_epochs_per_sample, find_ab_params


def continue_core(initial, full_graph, core, epochs, seed, check=lambda: None,
                  *, negative_range=200000, negative_scale=None, adaptation_samples=128):
    check(); started = time.monotonic()
    initial = np.ascontiguousarray(initial, np.float32)
    core = np.asarray(core, np.int32); n = len(initial)
    assert len(core) > 1024 and len(np.unique(core)) == len(core) and core.min() >= 0 and core.max() < n
    head = np.ascontiguousarray(initial[core]); tail = initial.copy()
    pinned = np.ones(n, bool); pinned[core] = False; fixed = tail[pinned].copy()
    graph = full_graph.copy().tocsr(); graph.sort_indices()
    graph.data[graph.data < graph.data.max()/float(epochs if epochs > 10 else 200)] = 0
    graph.eliminate_zeros(); sub = graph[core].tocsr(); sub.sort_indices()
    assert sub.shape == (len(core), n) and sub.nnz > 0
    eps = make_epochs_per_sample(sub.data, epochs)
    rng = np.random.RandomState(seed)
    state = rng.randint(np.iinfo(np.int32).min+1, np.iinfo(np.int32).max-1, 3).astype(np.int64)
    a, b = find_ab_params(1., .1)
    original = layouts.optimize_layout_euclidean_single_epoch_adam
    count = 0

    def synchronized_epoch(*args, **kwargs):
        nonlocal count
        check()
        assert args[0] is head and args[1] is tail and not np.shares_memory(head, tail)
        assert kwargs['block_size'] == n and int(args[4]) == n
        assert len(args[2]) == len(core)+1 and int(args[14]) == count
        np.testing.assert_array_equal(head, tail[core])
        np.testing.assert_array_equal(tail[pinned], fixed)
        original(*args, **kwargs)
        # Every core gradient has been evaluated before this synchronization.
        # All outgoing/incoming fuzzy neighbors and negative candidates remain
        # in the full parent index space; only these core coordinates move.
        tail[core] = head; count += 1

    layouts.optimize_layout_euclidean_single_epoch_adam = synchronized_epoch
    try:
        result = layouts.optimize_layout_euclidean(
            head, tail, None, None, epochs, n, eps, a, b, state,
            gamma=1., initial_alpha=1., negative_sample_rate=60., parallel=False,
            verbose=False, move_other=False, csr_indptr=sub.indptr,
            csr_indices=sub.indices, csr_data=sub.data, optimizer='adam',
            good_initialization=False, random_state=rng,
            negative_selection_range=negative_range, negative_sample_scale=negative_scale,
            exclude_graph_neighbors=False, negative_sample_scale_adaptation_samples=adaptation_samples,
            densmap=False)
    finally:
        layouts.optimize_layout_euclidean_single_epoch_adam = original
    assert result is head and np.isfinite(head).all() and count == epochs
    np.testing.assert_array_equal(tail[core], head); np.testing.assert_array_equal(tail[pinned], fixed)
    return head, {'seconds': time.monotonic()-started, 'core_rows': len(core), 'context_rows': n,
                  'epochs': epochs, 'core_row_epochs': len(core)*epochs,
                  'directed_core_edges': sub.nnz, 'parent_directed_edges': graph.nnz,
                  'fixed_context_entry_checks': count, 'context_outside_core_fixed_exactly': True,
                  'all_parent_attractive_edges_for_core_retained_after_same_pruning': True,
                  'negative_candidates': 'full parent' if negative_range >= n else 'localized within parent',
                  'negative_selection_range': negative_range, 'negative_sample_scale': negative_scale,
                  'negative_sample_scale_adaptation_samples': adaptation_samples,
                  'kernel_restored': layouts.optimize_layout_euclidean_single_epoch_adam is original}
