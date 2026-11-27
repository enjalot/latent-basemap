"""One-step source-graph label diffusion, constrained to a fixed coarse tile."""
import numpy as np


def histogram(neighbors, owner, leaves):
    neighbors = np.asarray(neighbors)
    result = np.zeros((len(neighbors), leaves), np.uint8)
    np.add.at(result, (np.repeat(np.arange(len(neighbors)), neighbors.shape[1]), owner[neighbors].ravel()), 1)
    np.testing.assert_array_equal(result.sum(axis=1), neighbors.shape[1])
    return result


def choose(anchors, owner, ancestor, coarse_owner, hist, strength):
    assert strength in (0, 1, 4)
    labels = owner[anchors]
    direct = (labels[:, :, None] == labels[:, None, :]).sum(axis=2, dtype=np.int64)
    propagated = hist[anchors[:, :, None], labels[:, None, :]].sum(axis=1, dtype=np.int64)
    score = 15*direct+strength*propagated
    eligible = ancestor[labels] == coarse_owner[:, None]
    assert eligible.any(axis=1).all()
    selected = labels[np.arange(len(anchors)), np.argmax(np.where(eligible, score, -1), axis=1)]
    assert np.all(ancestor[selected] == coarse_owner)
    return selected.astype(np.int32)
