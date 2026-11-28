"""Dense cutoff-tie recall and exact coarse/fine tree pruning witnesses."""
from .common import *
from .slot_swap import topology
from .adaptive_defect_core import point_scores, prune_tree
import numpy as np


def run():
    rng = np.random.default_rng(38024)
    errors = []
    for duplicate in (False, True):
        x = rng.normal(size=(64, 2))
        if duplicate:
            x[:32] = 0
        source = np.stack([rng.choice(np.delete(np.arange(64), row), 15, replace=False) for row in range(64)]).astype(np.int32)
        source[::3, :4] = -1
        bp, bi, bw, *_ = topology(x, source)
        value = point_scores(source, bp, bi, bw)
        expected = np.zeros(64)
        for row in range(64):
            distance = np.sum((x-x[row])**2, axis=1)
            distance[row] = np.inf
            cut = np.partition(distance, 14)[14]
            strict, ties = np.sum(distance < cut), np.sum(distance == cut)
            positive = source[row][source[row] >= 0]
            expected[row] = (np.sum(distance[positive] < cut)+np.sum(distance[positive] == cut)*(15-strict)/ties)/15
        error = float(np.max(abs(value-expected)))
        assert error < 1e-14
        errors.append(error)
    coarse = [dict(leaf_owner=None, children=[1, 2], axis=0, threshold=1., lo=[0, 0], hi=[2, 1], parent=-1, depth=0),
        dict(leaf_owner=0, lo=[0, 0], hi=[1, 1], parent=0, depth=1),
        dict(leaf_owner=1, lo=[1, 0], hi=[2, 1], parent=0, depth=1)]
    import copy
    fine = copy.deepcopy(coarse)
    fine[1].update(leaf_owner=None, children=[3, 4], axis=1, threshold=.5)
    fine[2]['leaf_owner'] = 2
    fine += [dict(leaf_owner=0, lo=[0, 0], hi=[1, .5], parent=1, depth=2),
             dict(leaf_owner=1, lo=[0, .5], hi=[1, 1], parent=1, depth=2)]
    ancestor = np.array([0, 0, 1])
    mapping, lo, hi, anc, nodes = prune_tree(coarse, fine, ancestor, np.array([False, False]))
    np.testing.assert_array_equal(mapping, [0, 0, 1])
    np.testing.assert_array_equal(lo, [[0, 0], [1, 0]])
    np.testing.assert_array_equal(hi, [[1, 1], [2, 1]])
    assert len(nodes) == 3
    mapping, lo, hi, anc, nodes = prune_tree(coarse, fine, ancestor, np.array([True, False]))
    np.testing.assert_array_equal(mapping, [0, 1, 2])
    np.testing.assert_array_equal(anc, ancestor)
    assert len(nodes) == 5 and abs(np.prod(hi-lo, axis=1).sum()-2.) < 1e-14
    write(ROOT/'reports/round38-defect-qualification-v1.json', dict(status='passed',
        dense_fractional_cutoff_recall_max_error=max(errors), duplicate_and_outside_source_positives=True,
        all_coarse_and_mixed_tree_fixtures=True, ancestry_and_leaf_area_replayed=True,
        core=bind(Path(__file__).with_name('adaptive_defect_core.py')),
        topology_core=bind(Path(__file__).with_name('slot_swap.py')), source=bind(Path(__file__)),
        registration=bind(ROOT/'registrations/round38-v1.json'), completed_utc=now()))
    print('ADAPTIVE DEFECT QUALIFIED', flush=True)


if __name__ == '__main__':
    run()
