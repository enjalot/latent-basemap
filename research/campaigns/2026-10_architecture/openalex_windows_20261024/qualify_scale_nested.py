"""Independent witnesses for ancestor-constrained child voting."""
from .common import *
from .scale_nested import constrained_vote
import numpy as np


def run():
    rng = np.random.default_rng(15)
    owner = np.repeat(np.arange(12), 30)
    ancestor = np.repeat(np.arange(4), 3)
    anchors = rng.integers(0, len(owner), (71, 15))
    parent = np.arange(71) % 4
    anchors[:, 0] = 90*parent
    # The forbidden parent has the largest unconstrained vote.
    anchors[0] = [0, 30, 31, 300, 301, 302, 303, 304, 305, 306, 307, 308, 309, 310, 311]
    # A tied child vote resolves to the closest eligible source anchor.
    anchors[1] = [120, 91, 121, 92, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190]
    result = constrained_vote(anchors, owner, ancestor, parent)
    expected = []
    for row in range(len(anchors)):
        candidates = [int(owner[i]) for i in anchors[row] if ancestor[owner[i]] == parent[row]]
        counts = {label: candidates.count(label) for label in candidates}
        maximum = max(counts.values())
        expected.append(next(label for label in candidates if counts[label] == maximum))
    np.testing.assert_array_equal(result, expected)
    assert result[0] == 1 and result[1] == 4
    np.testing.assert_array_equal(ancestor[result], parent)
    np.testing.assert_array_equal(constrained_vote(anchors[::-1], owner, ancestor, parent[::-1]), result[::-1])
    for row in range(len(anchors)):
        np.testing.assert_array_equal(constrained_vote(anchors[row:row+1], owner, ancestor, parent[row:row+1]), result[row:row+1])
    write(ROOT/'reports/round22-scale-nested-qualification-v1.json', dict(status='passed',
        scalar_majority_and_closest_retained_ties=True, forbidden_parent_majority_rejected=True,
        original_parent_preserved=True, single_and_permuted_votes_bitwise=True,
        inherited_partition_qualification=bind(ROOT/'reports/round14-nested-qualification-v1.json'),
        core=bind(Path(__file__).with_name('scale_nested.py')), source=bind(Path(__file__)),
        registration=bind(ROOT/'registrations/round22-v1.json'), completed_utc=now()))
    print('SCALE NESTED ROUTING QUALIFIED', flush=True)


if __name__ == '__main__':
    run()
