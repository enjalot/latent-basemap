"""Primal/dual subspace, scalar projection, and independent request witnesses."""
from .common import *
from .prepare import setup
from .tangent_core import frames, directions
import numpy as np


def run():
    torch = setup()
    rng = np.random.default_rng(32024)
    n, d = 7, 768
    center = rng.normal(size=(n, d)).astype(np.float32)
    neighbors = center[:, None]+rng.normal(size=(n, 15, d)).astype(np.float32)
    target = rng.normal(size=(n, 15, 2)).astype(np.float32)
    mask = rng.random((n, 15)) > .2
    mask[0] = False
    neighbors[1] = center[1]+np.arange(15, dtype=np.float32)[:, None]*rng.normal(size=(d,)).astype(np.float32)
    neighbors[2] = center[2]
    query = center+rng.normal(size=(n, d)).astype(np.float32)
    basis = np.linalg.qr(rng.normal(size=(d, 2)))[0].astype(np.float32)
    tb = torch.from_numpy(basis).cuda()
    def make(rows):
        return frames(torch, torch.from_numpy(neighbors[rows]-center[rows, None]).cuda(),
            torch.from_numpy(target[rows]).cuda(), torch.from_numpy(mask[rows]).cuda(), tb)
    allrows = np.arange(n)
    f = make(allrows)
    back = make(allrows[::-1])
    for key in f:
        np.testing.assert_array_equal(back[key], f[key][::-1])
        for row in range(n):
            np.testing.assert_array_equal(make(np.array([row]))[key][0], f[key][row])
    subspace_errors, scalar_errors = [], []
    for row in range(3, n):
        delta = (neighbors[row]-center[row]).astype(np.float64)*mask[row, :, None]
        _, _, vh = np.linalg.svd(delta, full_matrices=False)
        primal = vh[:2].T
        dual = delta.T@f['coefficient'][row].astype(np.float64)
        error = np.linalg.norm(dual.T@dual-np.eye(2))
        subspace_errors.append(float(error))
        assert error < 1e-4
        assert np.linalg.norm(primal@primal.T-dual@dual.T) < 1e-4
    for method in ('micro_tangent', 'micro_randomproj'):
        def evaluate(rows):
            return directions(torch, query[rows].copy(), torch.from_numpy(center[rows]).cuda(),
                torch.from_numpy(neighbors[rows]).cuda(), torch.from_numpy(f['coefficient'][rows]).cuda(),
                f['scale2'][rows], torch.from_numpy(f['random_rotation'][rows]).cuda(),
                f['random_scale2'][rows], tb, method)
        result = evaluate(allrows)
        assert np.isfinite(result).all() and (np.linalg.norm(result, axis=1) <= 1).all()
        np.testing.assert_array_equal(evaluate(allrows[::-1]), result[::-1])
        for row in range(n):
            np.testing.assert_array_equal(evaluate(np.array([row]))[0], result[row])
            delta = (neighbors[row]-center[row]).astype(np.float64)
            residual = (query[row]-center[row]).astype(np.float64)
            if method == 'micro_tangent':
                projected = residual@(delta.T@f['coefficient'][row].astype(np.float64))
                scale = f['scale2'][row]
            else:
                projected = residual@basis.astype(np.float64)@f['random_rotation'][row].astype(np.float64)
                scale = f['random_scale2'][row]
            expected = projected/np.sqrt(max(scale, 1e-24)+sum(projected**2))
            error = float(np.max(abs(expected-result[row])))
            scalar_errors.append(error)
            assert error < 2e-5
        if method == 'micro_tangent':
            assert not result[[0, 2]].any()
    write(ROOT/'reports/round32-tangent-qualification-v1.json', dict(status='passed',
        core=bind(Path(__file__).with_name('tangent_core.py')), source=bind(Path(__file__)),
        primal_dual_subspace_max_orthogonality_error=max(subspace_errors),
        independent_fp64_projection_max_error=max(scalar_errors), zero_and_rank_one_fixtures=True,
        preparation_and_inference_single_permuted_bitwise=True,
        registration=bind(ROOT/'registrations/round32-v1.json'), completed_utc=now()))
    print('TANGENT MICROCHART QUALIFIED', flush=True)


if __name__ == '__main__':
    run()
