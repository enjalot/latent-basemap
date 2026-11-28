"""Independent dense heavy-tail forces and exact-tree limit for local refinement."""
from .common import *
from .joint_bh_core import initial_coordinates, layout
import numpy as np


def run():
    from threadpoolctl import threadpool_limits
    from scipy.sparse import csr_matrix
    from openTSNE import TSNEEmbedding, affinity
    from openTSNE.tsne import kl_divergence_bh
    with threadpool_limits(limits=1):
        rng = np.random.default_rng(43024)
        x = rng.normal(size=(96, 17))
        d = np.sum((x[:, None]-x[None])**2, axis=2)
        neighbors = np.argsort(d, axis=1, kind='stable')[:, :91]
        directed = np.zeros((96, 96))
        for row in range(96):
            directed[row, neighbors[row, 1:16]] = 1
        dense = directed+directed.T
        dense /= dense.sum()
        P = csr_matrix(dense)
        z = rng.normal(size=(96, 2))*2
        def oracle(value):
            delta = value[:, None]-value[None]
            inverse = 1/(1+np.sum(delta**2, axis=2)/.7)
            raw = inverse**.7
            np.fill_diagonal(raw, 0)
            q = raw/raw.sum()
            used = dense > 0
            error = np.sum(dense[used]*np.log(dense[used]/q[used]))
            gradient = np.sum(((dense-q)*inverse)[:, :, None]*delta, axis=1)
            return error, gradient
        expected_error, expected_gradient = oracle(z)
        error, gradient = kl_divergence_bh(z.copy(), P, .7, {'theta': 0.}, should_eval_error=True, n_jobs=1)
        np.testing.assert_allclose(error, expected_error, atol=1e-10, rtol=0)
        np.testing.assert_allclose(gradient, expected_gradient, atol=1e-12, rtol=0)
        finite_errors = []
        for row, col in [(0, 0), (17, 1), (95, 0)]:
            plus, minus = z.copy(), z.copy()
            plus[row, col] += 1e-5
            minus[row, col] -= 1e-5
            finite = (oracle(plus)[0]-oracle(minus)[0])/2e-5
            finite_errors.append(abs(finite-4*gradient[row, col]))
        assert max(finite_errors) < 1e-8
        approx_error, approx_gradient = kl_divergence_bh(z.copy(), P, .7, {'theta': .5}, should_eval_error=True, n_jobs=1)
        approximation = float(np.linalg.norm(approx_gradient-gradient)/np.linalg.norm(gradient))
        assert approximation < .1
        transform = dict(scale=.03, world_center=[3., -2.])
        initial, factor = initial_coordinates(z, transform, 192, 'density')
        aff = affinity.PrecomputedAffinities(csr_matrix(directed+directed.T), normalize=True)
        direct = np.asarray(TSNEEmbedding(initial, aff, n_jobs=1, random_state=42,
            dof=.7, negative_gradient_method='bh', theta=.5).optimize(250, exaggeration=1., momentum=.8), np.float32)
        actual = layout(initial, neighbors, 42)
        np.testing.assert_array_equal(actual, direct)
    write(ROOT/'reports/round43-bh-qualification-v1.json', dict(status='passed',
        dense_exact_tree_force_max_error=float(abs(gradient-expected_gradient).max()),
        dense_exact_tree_objective_error=float(abs(error-expected_error)),
        objective_finite_difference_errors=finite_errors, implementation_gradient_is_quarter_objective_gradient=True,
        theta_half_fixture_relative_force_error=approximation, direct_normal_phase_replay_bitwise=True,
        core=bind(Path(__file__).with_name('joint_bh_core.py')), source=bind(Path(__file__)),
        registration=bind(ROOT/'registrations/round43-v1.json'), completed_utc=now()))
    print('LOCAL TREE SOLVER QUALIFIED', approximation, flush=True)


if __name__ == '__main__':
    run()
