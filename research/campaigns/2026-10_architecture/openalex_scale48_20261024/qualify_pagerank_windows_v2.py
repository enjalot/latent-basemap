"""Independent dense PageRank, sweep-cut and unbalanced-component witnesses."""
from .common import *
from .pagerank_windows_core import pagerank, sweep, choose_split, graph_seeds
from scipy.sparse import csr_matrix
import numpy as np


def run():
    rng = np.random.default_rng(20261024)
    records = []
    for n in [17, 41, 64]:
        a = rng.integers(0, 4, size=(n, n)).astype(np.float64)
        a = np.triu(a, 1); a += a.T
        degree = a.sum(axis=1)
        seeds = [0, n//2, n-1]
        for alpha in [.03, .15, 1.]:
            value, receipt = pagerank(csr_matrix(a), seeds, alpha)
            start = np.eye(n)[:, seeds]
            walk = .5*(np.eye(n)+a/degree[:, None])
            expected = np.linalg.solve(np.eye(n)-(1-alpha)*walk.T, alpha*start)
            error = np.abs(expected-value).sum(axis=0)
            assert np.max(error) <= 1e-7
            assert np.all(error <= np.asarray(receipt['l1_error_upper_bound'])+2e-14)
            for j in range(len(seeds)):
                actual = sweep(csr_matrix(a), value[:, j])
                for i in range(1, n):
                    inside = np.zeros(n, bool); inside[actual['order'][:i]] = True
                    cut = a[np.ix_(inside, ~inside)].sum()
                    volume = min(degree[inside].sum(), degree[~inside].sum())
                    np.testing.assert_allclose(actual['cut'][i-1], cut, rtol=0, atol=1e-12)
                    np.testing.assert_allclose(actual['conductance'][i-1], cut/volume, rtol=0, atol=1e-12)
            records.append(dict(n=n, alpha=alpha, maximum_l1_dense_error=float(error.max()),
                                all_prefix_cuts_match_dense=True, solver=receipt))
    # Different-sized disconnected communities force a valid unbalanced cut.
    sizes = [24, 32, 72]; n = sum(sizes); neighbors = []
    offset = 0
    for size in sizes:
        members = np.arange(offset, offset+size)
        for i in members:
            # Rotated within-community order avoids privileging one source ID.
            own = np.roll(members, -(i-offset))
            outside = np.setdiff1d(np.arange(n), members)
            neighbors.append(np.r_[own, outside])
        offset += size
    neighbors = np.asarray(neighbors, np.int32)
    rule = dict(minimum=16, retention=.9, tail=.5, pagerank_seeds=4,
                pagerank_alphas=[.15, .03], prefixes_per_sweep=16)
    labels, receipt = choose_split(neighbors, rule)
    assert labels is not None and receipt['selected']['cut'] == 0
    assert np.min(np.bincount(labels)) < np.max(np.bincount(labels))
    assert all(r['mean'] == r['bottom_decile_mean'] == 1. for r in receipt['selected']['coverage'])
    replay, repeated = choose_split(neighbors, rule)
    np.testing.assert_array_equal(replay, labels); assert receipt == repeated
    # Equal p/d has a fully specified, stable input-row order.
    a = np.ones((17, 17))-np.eye(17)
    ordered = sweep(csr_matrix(a), np.ones(17)/17)['order']
    np.testing.assert_array_equal(ordered, np.arange(17))
    write(ROOT/'reports/pagerank-window-qualification-v2.json', dict(status='passed',
        core=bind(Path(__file__).with_name('pagerank_windows_core.py')), source=bind(Path(__file__)),
        coverage_core=bind(REPO/'experiments/openalex_windows_20261024/joint_adaptive_core.py'),
        dense_fixtures=records, unequal_components_zero_cut=True, coverage_gate_replayed=True,
        deterministic_split_replay=True, degree_normalized_ties_stable=True,
        unbalanced_component_split_population=np.bincount(labels).tolist(),
        earlier_fixture_note='v1hadunequalcommunities24/40/64butthechosenunionwasbalanced64/64;v2uses24/32/72andassertsunequalchildpopulations.', admitted_to_scientific_round=False, completed_utc=now()))
    print('PAGERANK WINDOW CORE QUALIFIED', np.bincount(labels).tolist(), flush=True)


if __name__ == '__main__':
    run()
