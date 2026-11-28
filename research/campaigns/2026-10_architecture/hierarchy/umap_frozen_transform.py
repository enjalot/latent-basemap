"""Batch-independent frozen-reference UMAP-SGD insertion from exact neighbors.

The standard membership mode reproduces single-query vendor transform. Its
bandwidth, pruning and edge schedule are computed per query. The compiled
compatibility kernel runs sequentially to avoid shared-query edge races.
The optional symmetric mode is an experimental insertion graph, not the public
UMAP transform: outgoing14+self convention and bounded incoming30 membership.
"""
import hashlib
import sys
import numpy as np
from scipy import sparse
from hierarchy_common import C

VENDOR = C / 'window-umap-source-v1'
sys.path.insert(0, str(VENDOR))
from umap import umap_ as uu
from umap import layouts as ul


def digest(a):
    return hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast('B')).hexdigest()


def membership(nearest, cosine, reference_distances=None, mode='standard'):
    nearest = np.asarray(nearest, np.int32)
    distances = np.maximum(0., 1-np.asarray(cosine, np.float64)).astype(np.float32)
    assert nearest.shape == distances.shape and nearest.shape[1] >= 15
    if mode == 'standard':
        nn = nearest[:, :15].copy(); distances = distances[:, :15].copy()
        sigmas = np.empty(len(nn), np.float32); rhos = np.empty(len(nn), np.float32)
        for q in range(len(nn)):
            sigmas[q], rhos[q] = [a[0] for a in uu.smooth_knn_dist(distances[q:q+1], 15., local_connectivity=0.)]
        rows, cols, weights, _ = uu.compute_membership_strengths(nn, distances, sigmas, rhos, bipartite=True)
        return rows, cols, weights, {'query_sigmas': sigmas, 'query_rhos': rhos}
    assert mode == 'symmetric30' and reference_distances is not None and nearest.shape[1] == 30
    training = np.asarray(reference_distances[:, :15], np.float32)
    assert np.all(training[:, 0] == 0)
    rsigma, rrho = uu.smooth_knn_dist(training, 15., local_connectivity=1.)
    qdist = np.concatenate([np.zeros((len(nearest), 1), np.float32), distances[:, :14]], axis=1)
    sigma = np.empty(len(nearest), np.float32); rho = np.empty(len(nearest), np.float32)
    for q in range(len(nearest)):
        sigma[q], rho[q] = [a[0] for a in uu.smooth_knn_dist(qdist[q:q+1], 15., local_connectivity=1.)]
    outgoing = np.zeros_like(distances)
    outgoing[:, :14] = np.exp(-np.maximum(0., distances[:, :14]-rho[:, None])/sigma[:, None])
    reverse = np.exp(-np.maximum(0., distances-rrho[nearest])/rsigma[nearest])
    reverse *= distances <= training[nearest, -1]
    weights = outgoing+reverse-outgoing*reverse
    assert np.isfinite(weights).all() and np.all((weights >= 0) & (weights <= 1))
    return np.repeat(np.arange(len(nearest), dtype=np.int32), 30), nearest.ravel(), weights.ravel(), {
        'query_sigmas': sigma, 'query_rhos': rho, 'reference_sigmas': rsigma, 'reference_rhos': rrho,
        'reverse_positive_counts': (reverse > 0).sum(1).astype(np.int32),
        'reverse_truncated_to30_exact_candidates': True}


def insert(reference, nearest, cosine, *, mode='standard', reference_distances=None,
           epochs=100, negative_sample_rate=60, seed=42, check=lambda: None,
           query_parallel=False):
    check(); reference = np.ascontiguousarray(reference, dtype=np.float32)
    fixed = digest(reference); nq = len(nearest)
    rows, cols, weights, meta = membership(nearest, cosine, reference_distances, mode)
    graph = sparse.coo_matrix((weights, (rows, cols)), shape=(nq, len(reference)))
    initial_graph = graph.tocsr(); initial_graph.eliminate_zeros()
    if mode == 'standard':
        initial = uu.init_graph_transform(initial_graph, reference)
    else:
        # rho=nearest-distance makes real, nonidentical neighbors have weight1.
        # The public transform initializer interprets1 as exact source identity;
        # that shortcut is inappropriate for this experimental symmetric graph.
        initial = np.empty((nq, reference.shape[1]), np.float32)
        for q in range(nq):
            begin, end = initial_graph.indptr[q:q+2]
            weight = initial_graph.data[begin:end].astype(np.float64)
            index = initial_graph.indices[begin:end]
            initial[q] = np.sum(weight[:, None]*reference[index].astype(np.float64), axis=0)/weight.sum()
    heads = []; tails = []; schedules = []
    for q in range(nq):
        take = rows == q; weight = weights[take]; column = cols[take]
        keep = weight >= weight.max()/float(epochs)
        weight = weight[keep]; column = column[keep]
        assert len(weight) and np.all(weight > 0)
        heads.append(np.full(len(weight), q, np.int32)); tails.append(column.astype(np.int32))
        schedules.append(uu.make_epochs_per_sample(weight, epochs))
    head = np.concatenate(heads); tail = np.concatenate(tails); schedule = np.concatenate(schedules)
    points = np.ascontiguousarray(initial.copy(), dtype=np.float32)
    rng = np.random.RandomState(seed).randint(uu.INT32_MIN, uu.INT32_MAX, 3).astype(np.int64)
    state = ul._initialize_euclidean_compatibility(points, rng, False, None, len(reference))
    state['optimize_fn'] = ul._get_optimize_layout_euclidean_single_epoch_fn(parallel=False)
    if query_parallel:
        from umap_query_parallel import query_epoch
        assert np.all(head[:-1] <= head[1:]) and len(np.unique(head)) == nq
        state['optimize_fn'] = query_epoch
    a, b = uu.find_ab_params(1., .1)
    negative = schedule/negative_sample_rate; next_negative = negative.copy(); next_positive = schedule.copy()
    alpha = ul._create_alpha_schedule('compatibility', epochs, .25, False)
    for n in range(epochs):
        if n % 5 == 0: check()
        ul._run_euclidean_compatibility_epoch(state, points, reference, head, tail, len(reference),
            schedule, a, b, 1., points.shape[1], False, alpha[n], negative, next_negative,
            next_positive, n, False, 0., 0., 0.)
    assert digest(reference) == fixed and np.isfinite(points).all()
    return points, {'initial': initial, 'head': head, 'tail': tail, 'epochs_per_sample': schedule,
                    'fixed_reference_sha256': fixed, 'fixed_reference_unchanged': True,
                    'a': a, 'b': b, 'membership': meta}


def wrapper_single(reference, nearest, cosine, epochs=100, negative_sample_rate=60):
    """Public transform with one thread, avoiding the frozen vendor's edge race.

    Its compatibility initializer selects a parallel edge kernel even when
    transform passes parallel=False. Keep this reference check serial and restore
    the caller's thread count; independent-query insertion uses its own kernel.
    """
    assert len(nearest) == 1
    model = uu.UMAP(n_components=reference.shape[1], n_neighbors=15, metric='precomputed',
        n_epochs=epochs*3, negative_sample_rate=negative_sample_rate, n_jobs=1,
        min_dist=.1, spread=1., learning_rate=1., transform_seed=42, random_state=42,
        optimizer='compatibility', compatibility_layout=True, tqdm_kwds={})
    model._raw_data = np.empty((len(reference), 0), np.float32)
    model._input_hash = 'not-a-training-input'; model._n_neighbors = 15
    model._disconnection_distance = np.inf; model._initial_alpha = 1.
    model._a, model._b = uu.find_ab_params(1., .1)
    model.embedding_ = np.asarray(reference, np.float32)
    distance = np.maximum(0., 1-np.asarray(cosine[:, :15], np.float64)).astype(np.float32)
    data = sparse.csr_matrix((distance.ravel(), nearest[:, :15].ravel(), np.array([0, 15], np.int32)), shape=(1, len(reference)))
    import numba
    threads = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        return model.transform(data)
    finally:
        numba.set_num_threads(threads)


def scalar_gradient_fixture():
    """Independent one-epoch scalar replay, including RNG and bounded forces."""
    from umap.utils import tau_rand_int
    output = {}
    for d in [2, 3]:
        rng = np.random.default_rng(2026101896+d)
        reference = rng.normal(size=(29, d)).astype(np.float32)
        initial = rng.normal(size=(2, d)).astype(np.float32)
        head = np.array([0, 0, 1, 1], np.int32); tail = np.array([3, 7, 2, 5], np.int32)
        schedule = np.array([1., 1.5, 1.2, 1.8]); neg = schedule/5
        next_pos = schedule.copy(); next_neg = neg.copy(); states = np.array([[345, 781, 1873], [918, 491, 371]], np.int64)
        points = initial.copy(); oracle = initial.copy(); scalar_states = states.copy()
        a, b = uu.find_ab_params(1., .1); n = 2; alpha = .125
        ul._get_optimize_layout_euclidean_single_epoch_fn(False)(points, reference, head, tail,
            len(reference), schedule, a, b, states, 1., d, False, alpha, neg,
            next_neg, next_pos, n, False, np.zeros(1, np.float32), np.zeros(1, np.float32),
            0., 0., 0., 0., np.zeros(1, np.float32), np.zeros(1, np.float32), 0.)
        for i in range(len(head)):
            j = head[i]; difference = oracle[j].astype(np.float64)-reference[tail[i]]
            norm = sum(v*v for v in difference)
            gradient = -2*a*b*norm**(b-1)/(a*norm**b+1)
            oracle[j] = (oracle[j]+alpha*np.clip(gradient*difference, -4, 4)).astype(np.float32)
            for _ in range(int((n-neg[i])/neg[i])):
                k = tau_rand_int(scalar_states[j]) % len(reference)
                difference = oracle[j].astype(np.float64)-reference[k]
                norm = sum(v*v for v in difference)
                gradient = 2*b/((.001+norm)*(a*norm**b+1)) if norm > 0 else 0.
                oracle[j] = (oracle[j]+alpha*np.clip(gradient*difference, -4, 4)).astype(np.float32)
        np.testing.assert_allclose(points, oracle, atol=2e-6, rtol=1e-6)
        np.testing.assert_array_equal(states, scalar_states)
        output[str(d)] = {'independent_scalar_epoch_max_error': float(abs(points-oracle).max()), 'rng_states_exact': True}
    return output
