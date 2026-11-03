"""Constrained child continuation in its parent's raw UMAP coordinate frame.

The frozen Adam kernel computes every gradient before updating any position
when block_size == n_vertices. Restoring pinned positions after that single
block therefore leaves them fixed for every subsequent gradient computation.
This wrapper does not change the vendor files or the free-row optimizer.
"""
import time
import numpy as np
from monet_fit_canary import umap
from umap import layouts
from umap.umap_ import fuzzy_simplicial_set, make_epochs_per_sample, find_ab_params


def fuzzy_graph(knn, distances, seed):
    knn = np.ascontiguousarray(knn[:, :15], dtype=np.int32)
    distances = np.ascontiguousarray(distances[:, :15], dtype=np.float32)
    n = len(knn)
    assert n > 1024 and np.isfinite(distances).all() and distances.max() < 2
    np.testing.assert_array_equal(knn[:, 0], np.arange(n))
    graph, sigma, rho = fuzzy_simplicial_set(
        np.zeros((n, 1), np.float32), 15, np.random.RandomState(seed),
        'cosine', {}, knn, distances, False, 1., 1., True, False, False)[:3]
    graph = graph.tocsr(); graph.sum_duplicates(); graph.sort_indices()
    return graph, sigma, rho


def continue_layout(initial, graph, epochs, seed, pinned=None, check=lambda: None,
                    *, negative_range=200000, negative_scale=None, adaptation_samples=128):
    check(); start = time.monotonic()
    points = np.array(initial, dtype=np.float32, order='C', copy=True)
    n = len(points); assert n > 1024 and np.isfinite(points).all()
    graph = graph.copy().tocsr(); graph.sort_indices()
    graph.data[graph.data < graph.data.max()/float(epochs if epochs > 10 else 200)] = 0
    graph.eliminate_zeros()
    eps = make_epochs_per_sample(graph.data, epochs)
    rng = np.random.RandomState(seed)
    state = rng.randint(np.iinfo(np.int32).min+1, np.iinfo(np.int32).max-1, 3).astype(np.int64)
    a, b = find_ab_params(1., .1)
    original_kernel = layouts.optimize_layout_euclidean_single_epoch_adam
    count = 0; fixed = None
    if pinned is not None:
        pinned = np.asarray(pinned, bool)
        assert pinned.shape == (n,)
        fixed = points[pinned].copy()

        def constrained_epoch(*args, **kwargs):
            nonlocal count
            check()
            assert kwargs['block_size'] == n and int(args[4]) == n
            assert len(args[2]) == n+1 and np.shares_memory(args[0], args[1])
            assert args[0] is points and int(args[14]) == count
            np.testing.assert_array_equal(points[pinned], fixed)
            original_kernel(*args, **kwargs)
            points[pinned] = fixed
            count += 1

        layouts.optimize_layout_euclidean_single_epoch_adam = constrained_epoch
    try:
        result = layouts.optimize_layout_euclidean(
            points, points, None, None, epochs, n, eps, a, b, state,
            gamma=1., initial_alpha=1., negative_sample_rate=60., parallel=False,
            verbose=False, move_other=False, csr_indptr=graph.indptr,
            csr_indices=graph.indices, csr_data=graph.data, optimizer='adam',
            good_initialization=False, random_state=rng,
            negative_selection_range=negative_range, negative_sample_scale=negative_scale,
            exclude_graph_neighbors=False, negative_sample_scale_adaptation_samples=adaptation_samples,
            densmap=False)
    finally:
        layouts.optimize_layout_euclidean_single_epoch_adam = original_kernel
    assert result is points and np.isfinite(points).all()
    if pinned is not None:
        assert count == epochs
        np.testing.assert_array_equal(points[pinned], fixed)
    return points, {'seconds': time.monotonic()-start, 'rows': n, 'epochs': epochs,
                    'direct_raw_parent_initialization': True,
                    'pinned_rows': 0 if pinned is None else int(pinned.sum()),
                    'pin_entry_checks': count, 'pruned_directed_graph_edges': graph.nnz,
                    'negative_selection_range': negative_range, 'negative_sample_scale': negative_scale,
                    'negative_sample_scale_adaptation_samples': adaptation_samples,
                    'kernel_restored': layouts.optimize_layout_euclidean_single_epoch_adam is original_kernel}


def align(points, transform):
    return transform['scale']*np.asarray(points, np.float64) @ np.asarray(transform['rotation'])+transform['offset']


class GraphOnlyUMAP(umap.UMAP):
    """Exercise the public graph path without fitting or reading quality."""
    def _fit_embed_data(self, X, n_epochs, init, random_state, **kwargs):
        return np.array(init, dtype=np.float32, copy=True), {}
