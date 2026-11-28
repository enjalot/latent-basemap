"""Subset identity, remapping and independent geometric fixtures before admission."""
from pathlib import Path
import numpy as np
from common import H, read, write, sha, now
from depth_retained_math import Inputs, identity, retained, restrict_window, columns, bytes_guard, BUDGETS
from depth_wide_math import routed_scores, scalar_geometry
from depth_context_math import view_scores, scalar_view


def run():
    out = H/'depth-retained-qualification-v1.json'; assert not out.exists()
    release = Path(__file__).parent; intent = read(H/'depth-retained-intent-v1.json')
    assert intent['contrasts'] == columns() and len(columns()) == 32
    a = Inputs(); refs, truth = identity(a)
    for dimension in [2, 3]: retained(a, dimension)
    rng = np.random.default_rng(202610197001); mappings = []; score_checks = []
    for dimension in [2, 3]:
        common = rng.permutation(53)[:43]; inverse = np.full(53, -1, np.int32); inverse[common] = np.arange(43)
        secondary = (np.arange(53) % 4).astype(np.int16); secondary[::7] = -1
        for window in range(4):
            positions = rng.permutation(53)[:45].astype(np.int32)
            coordinates = rng.normal(size=(len(positions), dimension)).astype(np.float32)
            mapped, selected = restrict_window(positions, coordinates, secondary, inverse, window)
            expected_ids, expected_points = [], []
            for idx, point in zip(positions, coordinates):
                match = [j for j, original in enumerate(common) if original == idx]
                if match and secondary[idx] == window:
                    expected_ids.append(match[0]); expected_points.append(point)
            np.testing.assert_array_equal(mapped, expected_ids)
            np.testing.assert_array_equal(selected, np.asarray(expected_points, np.float32).reshape(-1, dimension))
            empty_ids, empty_points = restrict_window(np.empty(0, np.int32), np.empty((0, dimension), np.float32), secondary, inverse, window)
            assert empty_ids.size == empty_points.size == 0
            try: restrict_window(np.r_[positions, positions[0]], np.r_[coordinates, coordinates[:1]], secondary, inverse, window)
            except AssertionError: duplicate_rejected = True
            else: raise AssertionError('Duplicate original reference escaped remapping checks')
            mappings.append(dict(dimension=dimension, window=window, retained_rows=len(mapped), duplicate_rejected=duplicate_rejected))
        nref, nq = 43, 7
        smalltruth = (np.arange(0, 30*(nq+1), 30, dtype=np.int64), np.tile(np.arange(30, dtype=np.int32), nq), np.full(30*nq, .5))
        route = np.r_[np.arange(nref) % 4, [0, 1, 2, 3, 4, 0, 1]].astype(np.uint8)
        for tied in [False, True]:
            points = rng.normal(size=(nref+nq, dimension)).astype(np.float32)
            if tied: points[:] = 0
            values, coverage, _ = routed_scores(points, route, smalltruth, nref=nref, budgets=BUDGETS)
            geometric = scalar_geometry(points, route, smalltruth, values, nref=nref, budgets=BUDGETS, count=nq)
            bad = values.copy(); bad[0, 0] += .1
            try: scalar_geometry(points, route, smalltruth, bad, nref=nref, budgets=BUDGETS, count=nq)
            except AssertionError: corrupt_rejected = True
            else: raise AssertionError('Corrupt geometric score escaped scalar audit')
            original, _, _, _ = view_scores(np.arange(20), points[:20], 20, np.arange(nq), points[nref:], smalltruth, nref=nref)
            total, old, cov, _ = view_scores(np.arange(nref), points[:nref], 20, np.arange(nq), points[nref:], smalltruth, nref=nref)
            overlap = scalar_view(np.arange(nref), points[:nref], 20, np.arange(nq), points[nref:], smalltruth, total, old)
            assert np.all(old <= original+1e-13)
            np.testing.assert_allclose((old-original)+(total-old), total-original, rtol=0, atol=1e-15)
            score_checks.append(dict(dimension=dimension, tied=tied, geometry=geometric, overlap=overlap, corrupt_score_rejected=corrupt_rejected))
    inherited = {}
    for filename in ['depth_wide_math.py', 'depth_context_math.py', 'score_math.py', 'followup_stats.py', 'inference.py']:
        assert sha(release/filename) == sha(H/'code-v131'/filename)
        inherited[str(H/'code-v131'/filename)] = sha(release/filename)
    write(out, dict(status='passed', utc=now(), intent_sha256=sha(H/'depth-retained-intent-v1.json'),
                    release_manifest_sha256=sha(release/'manifest.json'), identity_bindings=a.bindings,
                    common_references=len(refs), queries=len(truth[0])-1, retained_coordinate_shapes_verified=True,
                    remapping_fixtures=mappings, geometric_fixtures=score_checks,
                    independent_scalar_cells=sum(c['geometry']['score_cells']+c['overlap']['scalar_cells'] for c in score_checks),
                    unchanged_kernel_bindings=inherited, space_admission=bytes_guard(admission=True),
                    main_depth_quality_already_read=True, retained_depth_quality_read=False,
                    new_fits=0, new_placements=0, new_source_searches=0,
                    scope='Reference identity preflight plus remapping, ties, empty views, capped budgets, additive competition accounting and corruption rejection. Frozen science intent predates main-depth quality read; implementation does not alter its candidates or inference.'))
    out.chmod(0o444); print(dict(status='passed', path=str(out), sha256=sha(out)), flush=True)


if __name__ == '__main__': run()
