"""Independent membership, packing and original-optimizer replays for R21."""
from .common import *
from . import leaf_refinement_core as core
from . import adaptive_reference_core as adaptive
from experiments.openalex_windows_20261024 import joint_bh_core as original
import numpy as np


QUAL = ROOT/'reports/leaf-refinement-qualification-v1.json'


def run():
    assert core.layout is original.layout and core.initial_coordinates is original.initial_coordinates
    assert core.pack_cell is adaptive.pack_cell and core.restrict_prefix is adaptive.restrict_prefix
    rng = np.random.default_rng(20261025)
    records = []
    for n in [64, 96, 128]:
        source = rng.normal(size=(n, 12)); source[1] = source[0]
        distance = np.square(source[:, None]-source).sum(-1)
        np.fill_diagonal(distance, np.inf)
        near = np.column_stack([np.arange(n), np.argsort(distance, axis=1, kind='stable')[:, :n-1]])
        labels = np.arange(n) % 2
        world = rng.normal(size=(n, 2))*3 + [4, -7]
        transform = dict(world_center=[1, -2], scale=.25)
        for leaf in [0, 1]:
            take, neighbors, targets = core.leaf_inputs(near, labels, leaf)
            scalar = []
            for row in take:
                kept = [j for j in near[row] if labels[j] == leaf][:16]
                scalar.append([int(np.flatnonzero(take == j)[0]) for j in kept])
            np.testing.assert_array_equal(neighbors, scalar)
            expected = np.full_like(targets, -1)
            lookup = {int(row): j for j, row in enumerate(take)}
            for i, row in enumerate(take):
                expected[i] = [lookup.get(int(j), -1) for j in near[row, 1:16]]
            np.testing.assert_array_equal(targets, expected)
            lo, hi = np.array([float(leaf), -2]), np.array([float(leaf)+.8, 1])
            before = core.refine(world[take], neighbors, transform, n, lo, hi, 42+leaf, 0)
            np.testing.assert_array_equal(before, adaptive.pack_cell(world[take], lo, hi))
            for updates in [100, 250]:
                initial, factor = original.initial_coordinates(world[take], transform, n, 'density')
                np.testing.assert_allclose(factor, np.sqrt(len(take)/n), rtol=0, atol=0)
                expected_world = adaptive.pack_cell(original.layout(initial, neighbors, 42+leaf, updates=updates), lo, hi)
                actual = core.refine(world[take], neighbors, transform, n, lo, hi, 42+leaf, updates)
                np.testing.assert_array_equal(actual, expected_world)
                assert np.isfinite(actual).all() and np.all((actual >= lo) & (actual < hi))
                records.append(dict(parent_rows=n, leaf=leaf, updates=updates, original_optimizer_replayed_bitwise=True))
            # Proxy always uses root positives and their original denominator.
            proxy = adaptive.recall(before, targets)
            assert len(proxy) == len(take) and np.all((proxy >= 0) & (proxy <= (targets >= 0).mean(axis=1)+1e-12))
        insufficient = np.r_[np.zeros(8, int), np.ones(n-8, int)]
        try:
            core.leaf_inputs(near, insufficient, 0)
        except AssertionError:
            pass
        else:
            raise AssertionError('Insufficient child prefix accepted')
    bindings = [bind(m.__file__) for m in [core, adaptive, original]]
    import openTSNE
    immutable(QUAL, dict(status='passed', source=bind(Path(__file__)), core=bind(core.__file__),
        numerical_sources=bindings, fixtures=records, scalar_child_filter_and_target_mapping=True,
        duplicate_source_vectors_and_stable_ties=True, insufficient_neighbors_rejected=True,
        zero_update_exact_original_packing=True, all_exports_within_half_open_leaf_bounds=True,
        root_source15_denominator_preserved=True, no_queries_in_any_optimization_fixture=True,
        optimizer='Unchanged joint_bh_core.layout, ordinary heavy-tail Barnes-Hut updates; independent 100/250 runs from one initial layout.',
        openTSNE_version=openTSNE.__version__, completed_utc=now()))
    print(json.dumps(dict(qualified=True, optimizer_replays=len(records))))


if __name__ == '__main__':
    run()
