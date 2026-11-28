"""Training-only 3D compact-state and transport checks before admission."""
import pickle
from openTSNE import affinity, nearest_neighbors
from threadpoolctl import threadpool_limits
from refinement_3d_common import *
from fit_refinement_3d import make_embedding
from compact_tsne_state import capture, restore, same, save
from refinement_transport import transport
from qualify_refinement_transport import scalar


def run():
    started = time.monotonic(); plan = qualify(False)
    deadline = min(time.time()+120, 1792283127)
    check = lambda: guard(deadline, 4)
    out = STUDY/'preparation-checks'; out.mkdir(exist_ok=False)
    for path in [NATIVE, DIRECT, RADIUS, SEARCH/'nearest.u32.npy', SEARCH/'cosine.f32.npy']:
        check(); checked(path, plan['input_sha256'][str(path)])
    rng = np.random.default_rng(2026101759)
    direct = rng.normal(size=(71, 3)).astype(np.float32); direct[0, 0] = -0.
    moves = rng.normal(size=(512, 3))*.3
    neighbors = rng.integers(0, 512, size=(71, 30), dtype=np.int32)
    similarity = rng.uniform(.2, .9, size=(71, 30)).astype(np.float32)
    radius = rng.uniform(0, .2, size=71); radius[0] = 0
    witnesses = []
    for cap in [None, 2.]:
        points, fraction = transport(direct, moves, neighbors, similarity, radius, cap)
        expected = scalar(direct, moves, neighbors, similarity, radius, cap)
        np.testing.assert_allclose(points, expected, atol=2e-7, rtol=1e-7)
        zeros, _ = transport(direct, np.zeros_like(moves), neighbors, similarity, radius, cap)
        np.testing.assert_array_equal(zeros.view(np.uint32), direct.view(np.uint32))
        if cap:
            length = np.linalg.norm(points.astype(np.float64)-direct, axis=1)
            rounding = 2*np.finfo(np.float32).eps*np.maximum(1, np.linalg.norm(direct.astype(np.float64), axis=1))
            assert np.all(length <= cap*radius+rounding)
            np.testing.assert_array_equal(points[0], direct[0])
            assert (fraction < 1).any() and (fraction == 1).any()
        witnesses.append({'cap': cap, 'scalar_max_absolute_error': float(abs(points-expected).max())})
    translation = np.array([.25, -.5, .125])
    translated, _ = transport(direct, np.tile(translation, (512, 1)), neighbors, similarity)
    np.testing.assert_allclose(translated, (direct.astype(np.float64)+translation).astype(np.float32), atol=2e-7, rtol=1e-7)
    base = np.load(DIRECT, mmap_mode='r'); nn = np.load(SEARCH/'nearest.u32.npy', mmap_mode='r')
    sim = np.load(SEARCH/'cosine.f32.npy', mmap_mode='r'); fixed_radius = np.load(RADIUS, mmap_mode='r')
    assert base.shape == (2005000, 3) and nn.shape == sim.shape == (2005000, 30)
    zero = np.zeros((2000000, 3), dtype=np.float64)
    for begin in range(0, len(base), 16384):
        check(); end = min(begin+16384, len(base))
        for cap in [None, 2.]:
            points, _ = transport(base[begin:end], zero, nn[begin:end], sim[begin:end], fixed_radius[begin:end], cap)
            np.testing.assert_array_equal(points.view(np.uint32), base[begin:end].view(np.uint32))
    # A small actual3D Barnes-Hut restart supplements the earlier2D FFT canary.
    x = np.asarray(np.load(C/'large-tsne-2m-v1/graph/anchor-vectors.f32.npy', mmap_mode='r')[:512], dtype=np.float64)
    distances = np.maximum(0, np.sum(x*x, axis=1)[:, None]+np.sum(x*x, axis=1)[None]-2*x@x.T)
    np.fill_diagonal(distances, np.inf)
    nn = np.argsort(distances, axis=1)[:, :90]
    dist = np.sqrt(np.take_along_axis(distances, nn, axis=1))
    source = affinity.PerplexityBasedNN(perplexity=30,
        knn_index=nearest_neighbors.PrecomputedNeighbors(nn, dist), n_jobs=4, random_state=0)
    aff = affinity.PrecomputedAffinities(source.P, normalize=False)
    fingerprints = {name: array_sha(getattr(aff.P, name)) for name in ['data', 'indices', 'indptr']}
    native = np.asarray(np.load(NATIVE)[:512], dtype=np.float64)
    initial = native-native.mean(axis=0)
    binding = {'scope': 'discarded_512_training_3D_BH_canary', 'contract_sha256': sha256(STUDY/'contract.json')}
    full, split = [make_embedding(aff, initial, jobs=16) for _ in range(2)]
    full.optimize(20, exaggeration=1, momentum=.8, learning_rate='auto', inplace=True)
    split.optimize(10, exaggeration=1, momentum=.8, learning_rate='auto', inplace=True)
    middle = capture(split, 10, binding); caller = pickle.dumps(middle, protocol=pickle.HIGHEST_PROTOCOL)
    save(out/'middle.pkl', middle)
    with (out/'middle.pkl').open('rb') as f:
        loaded = pickle.load(f)
    same(middle, loaded)
    split = restore(loaded, aff, binding)
    split.optimize(10, exaggeration=1, momentum=.8, learning_rate='auto', inplace=True)
    kl_error = same(capture(full, 20, binding), capture(split, 20, binding), kl_atol=1e-10)
    same(middle, loaded); assert pickle.dumps(middle, protocol=pickle.HIGHEST_PROTOCOL) == caller
    for name, digest in fingerprints.items():
        assert array_sha(getattr(aff.P, name)) == digest
    check()
    write_json(out/'complete.json', {'status': 'passed_3d_transport_and_small_BH_restart',
        'completed_utc': now(), 'contract_sha256': sha256(STUDY/'contract.json'),
        'worker_sha256': sha256(Path(__file__)), 'transport_scalar_witnesses': witnesses,
        'all2005000_zero_step_outputs_bit_identical_in_both_modes': True,
        'translation_and_zero_radius_checks': True,
        '512_anchor_20_vs10_serialized10_optimizer_arrays_exact': True,
        'canary_threads': 16, 'KL_scalar_tolerance': 1e-10, 'KL_absolute_difference': kl_error,
        'caller_loaded_state_and_affinities_unchanged': True,
        'qualification_updates_discarded': True, 'full2M_restart_pending': True,
        'new_quality_scores_computed': False, 'GPU_used': False, 'final_test_queries_used': False,
        'seconds': time.monotonic()-started})


if __name__ == '__main__':
    with threadpool_limits(limits=4, user_api='blas'):
        run()
