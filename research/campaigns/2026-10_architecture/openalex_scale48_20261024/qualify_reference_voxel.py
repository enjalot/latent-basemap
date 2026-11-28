"""Three-dimensional reference filtering, PCA, packing and rank witnesses."""
from .common import *
from . import reference_voxel_core as core
from . import reference_core
from . import adaptive_reference_core as adaptive
from experiments.openalex_windows_20261024.train import pack
from experiments.openalex_windows_20261024.scale_geometry import Rectangles
import itertools
import numpy as np
import subprocess
import sys
import tempfile


QUAL = ROOT/'reports/reference-voxel-qualification-v1.json'
TSNE_PY = '/data/latent-basemap/sandbox/hier-relayout-20261017/env/bin/python'


def cold(directory):
    folder = Path(directory); n = 192
    values = []
    for graph, initial in [('graph.npz', 'initial.npy'), ('graph.npz', 'altered-initial.npy'),
                           ('altered-graph.npz', 'altered-initial.npy')]:
        value = reference_core.task((str(folder/graph), str(folder/initial), {}, n, n, 42, 'cold1000'))
        assert value[1].shape == (n, 3); values.append(value)
    for result in values[1:]:
        np.testing.assert_array_equal(result[0], values[0][0])
        np.testing.assert_array_equal(result[1], values[0][1])
        np.testing.assert_array_equal(result[2], values[0][2])
    assert not np.array_equal(values[0][3], values[2][3])
    np.save(folder/'fitted-local.npy', values[0][1])
    immutable(folder/'cold-qualified.json', dict(status='passed', reference_rows=n, dimension=3,
        query_coordinate_and_query_neighbor_changes_leave_reference_fit_bitwise_unchanged=True,
        changed_query_anchors_confirmed=True, original_task=bind(reference_core.__file__)))


def dense_recall(points, source):
    result = []
    for row in range(len(points)):
        delta = np.asarray(points, np.float64)-np.asarray(points[row], np.float64)
        distance = np.square(delta).sum(axis=1); distance[row] = np.inf
        cutoff = np.partition(distance, 14)[14]
        strict = distance < cutoff; ties = distance == cutoff
        mass = np.where(strict, 1., np.where(ties, (15-int(strict.sum()))/int(ties.sum()), 0.))
        keep = source[row] >= 0
        result.append(float(mass[source[row][keep]].sum()/15))
    return np.asarray(result)


def run():
    from threadpoolctl import threadpool_limits
    rng = np.random.default_rng(251026)
    with tempfile.TemporaryDirectory(dir=ROOT/'data') as temp, threadpool_limits(limits=1):
        folder = Path(temp); n = 192; nq = 13
        rows = rng.permutation(n+nq).astype(np.int32); rp = np.flatnonzero(rows < n); qp = np.flatnonzero(rows >= n)
        features = rng.normal(size=(n+nq, 23)); indices = np.empty((n+nq, 91), np.int32)
        indices[:, 0] = np.arange(n+nq)
        for local, global_row in enumerate(rows):
            distance = np.square(features[rows[rp]]-features[global_row]).sum(axis=1)
            distance[rows[rp] == global_row] = np.inf
            order = np.lexsort((rows[rp], distance)); indices[local, 1:] = rp[order[:90]]
        initial = rng.uniform(.05, .95, (n+nq, 3)); changed = initial.copy(); changed[n:] += 1000
        altered = indices.copy(); altered[qp, 1:] = indices[qp, 1:][:, ::-1]
        np.save(folder/'initial.npy', initial); np.save(folder/'altered-initial.npy', changed)
        np.savez(folder/'graph.npz', rows=rows, indices=indices)
        np.savez(folder/'altered-graph.npz', rows=rows, indices=altered)
        subprocess.run([TSNE_PY, '-m', MODULE+'.qualify_reference_voxel', 'cold', str(folder)], cwd=REPO, check=True)
        fitted = np.load(folder/'fitted-local.npy'); cold_check = read(folder/'cold-qualified.json')
        grid = np.asarray(list(itertools.product([-3., 0., 3.], [-2., 0., 2.], [-1., 0., 1.])))
        projected, detail = core.pca_plane(grid)
        np.testing.assert_array_equal(projected, grid[:, :2].astype(np.float32))
        rank_checks = []; plane_checks = []
        fixtures = [fitted, rng.normal(size=(96, 3)), np.zeros((96, 3)),
                    np.column_stack([np.arange(96), np.zeros((96, 2))])]
        fixtures[1][3:9] = fixtures[1][2]
        for points in fixtures:
            plane, metadata = core.pca_plane(points); replay, repeated = core.pca_plane(points)
            np.testing.assert_array_equal(plane, replay); assert metadata == repeated
            a = np.asarray(points, np.float64); delta = a[:, None]-a[None]
            original = np.square(delta).sum(axis=2)
            transformed = np.square(plane.astype(np.float64)[:, None]-plane[None]).sum(axis=2)
            assert np.all(transformed <= original+2e-6*max(float(original.max()), 1.))
            source = np.asarray([rng.choice(np.delete(np.arange(len(points)), row), 15, replace=False)
                                 for row in range(len(points))], np.int32)
            source[0, :3] = -1
            for dimension, coordinates in [(3, points), (2, plane)]:
                np.testing.assert_allclose(adaptive.recall(coordinates, source), dense_recall(coordinates, source), rtol=0, atol=2e-15)
                rank_checks.append(dict(rows=len(points), dimension=dimension, exact_dense_fractional_ties=True))
                lower = np.asarray([[-2.]+[-1.]*(dimension-1), [0.]+[-1.]*(dimension-1)])
                upper = np.asarray([[0.]+[1.]*(dimension-1), [2.]+[1.]*(dimension-1)])
                np.save(folder/'lo.npy', lower); np.save(folder/'hi.npy', upper)
                p = dict(method='metis', lower=bind(folder/'lo.npy'), upper=bind(folder/'hi.npy'),
                    geometry=dict(nodes=[dict(lo=lower[0].tolist(), hi=upper[1].tolist(), depth=0,
                        leaf_owner=None, axis=0, threshold=0., children=[1, 2]),
                        *[dict(lo=lower[k].tolist(), hi=upper[k].tolist(), depth=1, leaf_owner=k) for k in range(2)]]))
                owner = np.arange(len(points))%2; world, transforms = pack(coordinates, p, owner)
                np.testing.assert_array_equal(Rectangles(p).route(world)[0][:, 1], owner)
                assert np.all((world >= lower[owner]) & (world < upper[owner]))
            plane_checks.append(dict(rows=len(points), replay_bitwise=True, distances_contract_before_packing=True,
                pca_variance_fraction=metadata['retained_variance_fraction'], degenerate_eigenvalues=metadata['tied_eigenvalues']))
    prior = ROOT/'reports/support-voxel-qualification-v1.json'; assert read(prior)['status'] == 'passed'
    immutable(QUAL, dict(status='passed', source=bind(Path(__file__)), core=bind(core.__file__),
        reference_task_core=bind(reference_core.__file__), source_recall_core=bind(adaptive.__file__),
        bound_cores=[bind(REPO/'experiments/openalex_windows_20261024'/n) for n in
            ['train.py', 'scale_geometry.py', 'slot_swap.py', 'adaptive_defect_core.py']],
        inherited_three_dimensional_solver_and_source_chart_qualification=bind(prior),
        cold_task_check=cold_check, pca_known_diagonal_covariance_oracle=True,
        pca_fixtures=plane_checks, dense_rank_fixtures=rank_checks,
        packing_is_original_and_membership_preserved=True, reference_only_initialization=True,
        no_research_layout_or_query_outcome_read=True, completed_utc=now()))
    print('Reference voxel core qualified: query exclusion, PCA, packing and eight dense rank checks', flush=True)


if __name__ == '__main__':
    {'run': run, 'cold': cold}[sys.argv[1]](*sys.argv[2:])
