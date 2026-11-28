"""3D solver equivalence, source-chart algebra and immutable-voxel witnesses."""
from .common import *
from .reference_core import cold_layout
from experiments.openalex_windows_20261024.scale_voxel_layout import task as previous_task
from experiments.openalex_windows_20261024.source_micro_core import source_chart, TRI
from experiments.openalex_windows_20261024.scale_geometry import Rectangles
from experiments.openalex_windows_20261024.train import pack
import numpy as np
import tempfile


def run():
    from threadpoolctl import threadpool_limits
    rng = np.random.default_rng(2026102418)
    with tempfile.TemporaryDirectory(dir=ROOT/'data') as folder, threadpool_limits(limits=1):
        folder = Path(folder)
        x = rng.normal(size=(64, 9))
        distance = ((x[:, None]-x[None])**2).sum(axis=-1)
        indices = np.argsort(distance, axis=1, kind='stable').astype(np.int32)
        initial = rng.normal(size=(64, 3))
        np.save(folder/'initial.npy', initial)
        np.savez(folder/'graph.npz', rows=np.arange(64), indices=indices, distances=np.take_along_axis(distance, indices, axis=1))
        value = cold_layout(initial, indices[:, :16], 42)
        inherited = previous_task((str(folder/'graph.npz'), str(folder/'initial.npy'), 'tsne15_heavy', 42))[1]
        np.testing.assert_array_equal(value, inherited)
        np.testing.assert_array_equal(value, cold_layout(initial, indices[:, :16], 42))
        lo = np.array([[-2., -1., -1.], [0., -1., -1.]])
        hi = np.array([[0., 1., 1.], [2., 1., 1.]])
        np.save(folder/'lo.npy', lo)
        np.save(folder/'hi.npy', hi)
        p = dict(method='metis', lower=bind(folder/'lo.npy'), upper=bind(folder/'hi.npy'),
                 geometry=dict(nodes=[
                     dict(lo=[-2., -1., -1.], hi=[2., 1., 1.], depth=0, leaf_owner=None,
                          axis=0, threshold=0., children=[1, 2]),
                     dict(lo=lo[0].tolist(), hi=hi[0].tolist(), depth=1, leaf_owner=0),
                     dict(lo=lo[1].tolist(), hi=hi[1].tolist(), depth=1, leaf_owner=1)]))
        owner = np.repeat(np.arange(2), 32)
        world, transforms = pack(value, p, owner)
        geo = Rectangles(p)
        np.testing.assert_array_equal(geo.route(world)[0][:, 1], owner)
        export = world.astype(np.float32)
        audit = geo.audit(world, export)
        assert audit['ownership_violations'] == audit['outside_original_bounds'] == 0
        for cell in range(2):
            rows = np.flatnonzero(owner == cell)
            np.testing.assert_allclose(world[rows]-world[rows[0]],
                transforms[cell]['scale']*(value[rows].astype(np.float64)-value[rows[0]].astype(np.float64)), atol=1e-13, rtol=1e-13)
        source = rng.normal(size=(31, 15, 23))
        query = rng.normal(size=(31, 23))
        target = rng.normal(size=(31, 15, 3))
        source[2, 1:] = source[2, :1]
        query[3] = source[3, 0]
        mask = rng.random((31, 15)) > .3
        mask[0] = False
        mask[1] = False
        mask[1, 5] = True
        z = source-query[:, None]
        gram = np.einsum('bid,bjd->bij', z, z)
        packed = gram[:, TRI[0], TRI[1]]
        result = source_chart(packed, target, mask, .1)
        error = []
        np.testing.assert_array_equal(source_chart(packed[::-1], target[::-1], mask[::-1], .1), result[::-1])
        for row in range(len(query)):
            first = int(np.argmax(mask[row]))
            u, v = source[row]-source[row, first], target[row]-target[row, first]
            w = mask[row]/(np.arange(15)+1)
            w /= max(sum(w), 1e-300)
            a = sum(w[i]*np.outer(u[i], u[i]) for i in range(15))
            c = sum(w[i]*np.outer(u[i], v[i]) for i in range(15))
            ridge = max(.1*np.trace(a)/max(mask[row].sum()-1, 1), 1e-6*max(np.trace(gram[row])/15, 1e-12))
            d = (query[row]-source[row, first])@np.linalg.solve(a+ridge*np.eye(23), c)
            scale2 = sum(w[i]*sum(v[i]**2) for i in range(15))
            expected = d/np.sqrt(max(scale2, 1e-24)+sum(d*d))
            np.testing.assert_allclose(result[row], expected, atol=3e-8, rtol=0)
            np.testing.assert_array_equal(source_chart(packed[row:row+1], target[row:row+1], mask[row:row+1], .1)[0], result[row])
            error.append(float(abs(result[row]-expected).max()))
        quantized = source_chart(packed.astype(np.float32), target, mask, .1)
        assert np.isfinite(quantized).all() and (np.linalg.norm(quantized, axis=1) <= 1+1e-14).all()
    write(ROOT/'reports/support-voxel-qualification-v1.json', dict(status='passed',
        core=bind(Path(__file__).with_name('reference_core.py')),
        source_chart_core=bind(REPO/'experiments/openalex_windows_20261024/source_micro_core.py'),
        old_3d_solver_bitwise=True, repeated_solver_bitwise=True, voxel_packing_isotropic=True,
        voxel_fp32_containment=audit, source_chart_primal_max_abs_error=max(error),
        source_chart_no_anchor_single_anchor_duplicates_and_exact_anchor=True,
        source_chart_request_independence_bitwise=True, source=bind(Path(__file__)), completed_utc=now()))
    print('SUPPORT VOXELS QUALIFIED', max(error), flush=True)


if __name__ == '__main__':
    run()
