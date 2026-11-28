"""Independent scalar, invariance and all-row zero-motion qualification."""
from threadpoolctl import threadpool_limits
from affine_transfer_common import *
from affine_displacement import affine_displacement, scalar_lstsq
from refinement_transport import transport


def run():
    started = time.monotonic(); plan = qualify(); deadline = min(time.time()+180, 1792283127)
    check = lambda: guard(deadline, 4)
    if (STUDY/'math-qualification.json').exists():
        raise FileExistsError('Preserve affine qualification')
    rng = np.random.default_rng(2026101763)
    p = rng.normal(size=(512, 3)); delta = rng.normal(size=p.shape)*.3
    initial_p,initial_delta=p.copy(),delta.copy()
    v = rng.normal(size=(71, 3)).astype(np.float32); v[0, 0] = -0.
    ids = rng.integers(0, len(p), size=(len(v), 30), dtype=np.int32)
    sim = rng.uniform(.2, .9, size=ids.shape).astype(np.float32)
    rows = []
    for ridge in RIDGES:
        actual, stats = affine_displacement(v, p, delta, ids, sim, ridge)
        assert np.all(stats['linear_norm']<=stats['cap_limit']+1e-14)
        expected = scalar_lstsq(v, p, delta, ids, sim, ridge)
        np.testing.assert_allclose(actual, expected, atol=2e-7, rtol=1e-7)
        zero, _ = affine_displacement(v, p, np.zeros_like(delta), ids, sim, ridge)
        np.testing.assert_array_equal(zero.view(np.uint32), v.view(np.uint32))
        permuted, _ = affine_displacement(v, p, delta, ids[:, ::-1], sim[:, ::-1], ridge)
        np.testing.assert_allclose(permuted, actual, atol=2e-7, rtol=1e-7)
        rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        rotated, _ = affine_displacement((v@rotation).astype(np.float32), p@rotation, delta@rotation, ids, sim, ridge)
        np.testing.assert_allclose(rotated, actual@rotation, atol=2e-7, rtol=1e-7)
        scaled, _ = affine_displacement(v*2, p*2, delta*2, ids, sim, ridge)
        np.testing.assert_array_equal(scaled, actual*2)
        offset = np.array([8., -4., 2.])
        shifted, _ = affine_displacement((v+offset).astype(np.float32), p+offset, delta, ids, sim, ridge)
        np.testing.assert_allclose(shifted-offset, actual, atol=2e-6, rtol=1e-6)
        shift = np.array([.25, -.5, .125])
        translated, _ = affine_displacement(v, p, np.tile(shift, (len(p), 1)), ids, sim, ridge)
        np.testing.assert_array_equal(translated, (v.astype(np.float64)+shift).astype(np.float32))
        degenerate, stats = affine_displacement(v, np.ones_like(p)*3, delta, ids, sim, ridge)
        reference, _ = transport(v, delta, ids, sim)
        np.testing.assert_allclose(degenerate, reference, atol=2e-7, rtol=1e-7)
        assert stats['zero_geometry_rows'] == len(v)
        # Collinear support is regularized, rather than silently inverted.
        line = np.column_stack([p[:, 0], np.zeros(len(p)), np.zeros(len(p))])
        result, _ = affine_displacement(v, line, delta, ids, sim, ridge)
        oracle = scalar_lstsq(v, line, delta, ids, sim, ridge)
        np.testing.assert_allclose(result, oracle, atol=2e-7, rtol=1e-7)
        rows.append({'ridge': ridge, 'scalar_max_absolute_error': float(abs(actual-expected).max()),
                     'zero_motion_permutation_frame_rotation_scale_translation_and_degeneracy_pass': True})
    np.testing.assert_array_equal(p,initial_p);np.testing.assert_array_equal(delta,initial_delta)
    angle=np.linspace(0,2*np.pi,30,endpoint=False)
    ring=np.column_stack([np.cos(angle),np.sin(angle),np.zeros(30)])
    far=np.array([[100.,0.,0.]],dtype=np.float32)
    bounded,stats=affine_displacement(far,ring,.5*ring+np.array([.25,-.5,.125]),
        np.arange(30)[None,:],np.ones((1,30)),.1)
    np.testing.assert_allclose(bounded,np.array([[101.25,-.5,.125]],dtype=np.float32),atol=2e-7,rtol=0)
    assert stats['cap_active'][0] and abs(stats['linear_norm'][0]-1)<1e-14
    matrix = np.array([[.2, -.1, .07], [.3, .15, -.1], [.05, .2, -.15]]); shift = np.array([.25, -.5, .125])
    exact, _ = affine_displacement(v, p, p@matrix+shift, ids, sim, 0., cap_factor=None)
    np.testing.assert_allclose(exact, (v.astype(np.float64)+v@matrix+shift).astype(np.float32), atol=2e-7, rtol=1e-7)
    strong, _ = affine_displacement(v, p, delta, ids, sim, 1e12)
    constant, _ = transport(v, delta, ids, sim)
    np.testing.assert_allclose(strong, constant, atol=2e-7, rtol=1e-7)
    native, movements = geometry(); base = np.load(DIRECT, mmap_mode='r')
    nn = np.load(SEARCH/'nearest.u32.npy', mmap_mode='r')
    cosine = np.load(SEARCH/'cosine.f32.npy', mmap_mode='r')
    zeros = np.zeros_like(native)
    for begin in range(0, len(base), 8192):
        check(); end = min(begin+8192, len(base))
        for ridge in RIDGES:
            result, _ = affine_displacement(base[begin:end], native, zeros, nn[begin:end], cosine[begin:end], ridge)
            np.testing.assert_array_equal(result.view(np.uint32), base[begin:end].view(np.uint32))
    witness_rows = np.array([0, 271, 249999, 250000, 791874, 1883107, 1967327, 1999999, 2000000, 2000271, 2004999])
    actual_witnesses = []
    for ridge in RIDGES:
        actual, _ = affine_displacement(base[witness_rows], native, movements, nn[witness_rows], cosine[witness_rows], ridge)
        oracle = scalar_lstsq(base[witness_rows], native, movements, nn[witness_rows], cosine[witness_rows], ridge)
        np.testing.assert_allclose(actual, oracle, atol=2e-6, rtol=1e-6)
        actual_witnesses.append({'ridge':ridge, 'max_absolute_error':float(abs(actual-oracle).max())})
    check()
    write_json(STUDY/'math-qualification.json', {'status':'passed', 'completed_utc':now(),
        'contract_sha256':sha256(STUDY/'contract.json'), 'worker_sha256':sha256(Path(__file__)),
        'fixtures':rows, 'unregularized_unbounded_known_affine_oracle':True, 'strong_ridge_translation_limit':True,
        'far_query_linear_bound_preserves_constant_translation':True,
        'all2005000_zero_motion_rows_bit_identical':True,
        'actual_geometry_scalar_witnesses':actual_witnesses,
        'evaluation_labels_or_truth_used_to_choose_geometry':False, 'quality_scores_computed':False,
        'seconds':time.monotonic()-started, 'GPU_used':False, 'final_test_queries_used':False})


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        run()
