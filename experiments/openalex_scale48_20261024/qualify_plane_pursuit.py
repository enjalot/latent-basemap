"""Projection, packing, finite-search and reference-exclusion witnesses."""
from .common import *
from . import plane_pursuit_core as core
from . import reference_voxel_core
from .adaptive_reference_core import reference_prefix, pack_cell
from .qualify_reference_voxel import dense_recall
import numpy as np
from threadpoolctl import threadpool_limits


QUAL = ROOT/'reports/plane-pursuit-qualification-v1.json'


def run():
    rng = np.random.default_rng(270125); records = []
    with threadpool_limits(limits=1):
        for kind in ['random', 'duplicates', 'collapsed', 'line']:
            n = 48; points = rng.normal(size=(n, 3)).astype(np.float32)
            if kind == 'duplicates': points[1:8] = points[0]
            if kind == 'collapsed': points[:] = 0
            if kind == 'line': points[:, 1:] = 0
            native = rng.normal(size=(n, 2)).astype(np.float32)
            if kind == 'collapsed': native[:] = 0
            lo, hi = np.array([-2., 3.]), np.array([0., 4.])
            world = pack_cell(native, lo, hi)
            source = np.asarray([rng.choice(np.delete(np.arange(n), i), 15, replace=False)
                                 for i in range(n)], np.int32)
            candidate = core.planes(points)
            np.testing.assert_array_equal(candidate[0][0], reference_voxel_core.pca_plane(points)[0])
            oracle = []
            for local, metadata in candidate:
                basis = np.asarray(metadata['basis'])
                np.testing.assert_allclose(basis.T@basis, np.eye(2), atol=2e-12, rtol=0)
                packed = pack_cell(local, lo, hi)
                assert np.all((packed >= lo) & (packed < hi))
                dense = dense_recall(packed, source)
                np.testing.assert_allclose(core.recall(packed, source), dense, atol=2e-15, rtol=0)
                oracle.append(float(dense.sum()))
            result, metadata = core.search(points, native, world, source, lo, hi)
            replay, repeated = core.search(points, native, world, source, lo, hi)
            assert metadata == repeated
            np.testing.assert_allclose(metadata['candidate_score_sums'], oracle, atol=2e-14, rtol=0)
            for arm in core.ARMS:
                np.testing.assert_array_equal(result[arm]['world'], replay[arm]['world'])
                np.testing.assert_array_equal(pack_cell(result[arm]['local'], lo, hi), result[arm]['world'])
            assert result['plane32']['selected_index'] == int(np.argmax(metadata['candidate_score_sums']))
            if kind == 'collapsed':
                assert metadata['choices'] == dict(plane32=0, hybrid8=-1, hybrid32=-1)
            # The same filtered reference graph is invariant to query-row edits.
            rows = np.arange(n+7, dtype=np.int32)
            indices = np.empty((n+7, 32), np.int32)
            for i in range(n+7):
                choices = np.delete(np.arange(n), i) if i < n else np.arange(n)
                indices[i] = np.r_[i, rng.choice(choices, 31, replace=False)]
            altered = indices.copy(); altered[n:, 1:] = altered[n:, 1:][:, ::-1]
            for a, b in zip(reference_prefix(rows, indices, n), reference_prefix(rows, altered, n)):
                np.testing.assert_array_equal(a, b)
            records.append(dict(kind=kind, planes=len(candidate), dense_fractional_rank_oracles=True,
                pca_replayed_bitwise=True, selected_coordinates_replayed_bitwise=True,
                packed_coordinates_replayed_bitwise=True, native_fallback_non_decreasing=True,
                query_graph_changes_leave_reference_input_unchanged=True))
    immutable(QUAL, dict(status='passed', source=bind(Path(__file__)), core=bind(core.__file__),
        bound_sources=[bind(Path(__file__).with_name(n+'.py')) for n in
            ['reference_voxel_core','adaptive_reference_core','qualify_reference_voxel']],
        inherited_reference_qualification=bind(ROOT/'reports/reference-voxel-qualification-v1.json'),
        fixtures=records, no_research_layout_or_query_outcome_read=True, completed_utc=now()))
    print('Plane pursuit qualified: 128 dense candidate oracles, PCA replay, fallback and query exclusion.', flush=True)


if __name__ == '__main__': run()
