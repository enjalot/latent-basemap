"""Independent random-walk vote and ancestor-preserving request checks."""
from .common import *
from .diffusion_router_core import histogram, choose
from .scale_nested import constrained_vote
import numpy as np


def run():
    rng = np.random.default_rng(34024)
    n, leaves = 512, 16
    owner = np.repeat(np.arange(leaves), n//leaves).astype(np.int32)
    ancestor = np.repeat(np.arange(4), 4).astype(np.int32)
    neighbors = np.stack([rng.choice(np.delete(np.arange(n), i), 15, replace=False) for i in range(n)])
    hist = histogram(neighbors, owner, leaves)
    expected_hist = np.array([[sum(owner[j] == label for j in neighbors[i]) for label in range(leaves)] for i in range(n)], np.uint8)
    np.testing.assert_array_equal(hist, expected_hist)
    anchors = np.stack([rng.choice(n, 15, replace=False) for _ in range(101)])
    coarse = ancestor[owner[anchors[:, 0]]]
    zero = choose(anchors, owner, ancestor, coarse, hist, 0)
    np.testing.assert_array_equal(zero, constrained_vote(anchors, owner, ancestor, coarse))
    changes = []
    for strength in (1, 4):
        actual = choose(anchors, owner, ancestor, coarse, hist, strength)
        expected = []
        for i, a in enumerate(anchors):
            labels = [int(owner[j]) for j in a]
            scores = []
            for label in labels:
                if ancestor[label] != coarse[i]:
                    scores.append(-1)
                else:
                    direct = sum(x == label for x in labels)
                    walk = sum(owner[j] == label for start in a for j in neighbors[start])
                    scores.append(15*direct+strength*walk)
            expected.append(labels[int(np.argmax(scores))])
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(choose(anchors[::-1], owner, ancestor, coarse[::-1], hist, strength), actual[::-1])
        for i in (0, 50, 100):
            np.testing.assert_array_equal(choose(anchors[i:i+1], owner, ancestor, coarse[i:i+1], hist, strength)[0], actual[i])
        changes.append(int((actual != zero).sum()))
    assert max(changes) > 0
    write(ROOT/'reports/round34-router-qualification-v1.json', dict(status='passed',
        histogram_scalar_replay=True, full225_walk_vote_scalar_replay=True,
        zero_diffusion_matches_existing_constrained_vote=True, fixed_coarse_owners=True,
        single_and_permuted_queries_bitwise=True, nonidentity_changes=changes,
        core=bind(Path(__file__).with_name('diffusion_router_core.py')), source=bind(Path(__file__)),
        registration=bind(ROOT/'registrations/round34-v1.json'), completed_utc=now()))
    print('DIFFUSION ROUTER QUALIFIED', flush=True)


if __name__ == '__main__':
    run()
