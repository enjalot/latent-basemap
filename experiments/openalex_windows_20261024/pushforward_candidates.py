"""Mass-conserving candidate fields for both-sided masked anchor placement."""
import numpy as np


def candidates(world, owner, positive, centers):
    from scipy.spatial import cKDTree
    n = len(owner)
    assert np.all(owner[centers] == owner)
    mass = np.bincount(centers, minlength=n).astype(np.int32)
    assert mass.sum() == n
    indices = np.empty((n, 80), np.int32)
    weights = np.empty((n, 80), np.int32)
    labels = np.empty((n, 80), np.uint8)
    valid = np.empty((n, 80), bool)
    for cell in np.unique(owner):
        rows = np.flatnonzero(owner == cell)
        occupied = rows[mass[rows] > 0]
        k = min(64, len(occupied))
        tree = cKDTree(world[occupied])
        _, local = tree.query(world[occupied], k=k, workers=4)
        if k == 1:
            local = local[:, None]
        near = occupied[local]
        lookup = np.full(n, -1, np.int32)
        lookup[occupied] = np.arange(len(occupied))
        for first in range(0, len(rows), 8192):
            chosen = rows[first:first+8192]
            center = centers[chosen]
            qnear = near[lookup[center]]
            targets = centers[positive[chosen]]
            inside = owner[positive[chosen]] == cell
            pool = np.c_[targets, center]
            allowed = np.c_[inside, np.ones(len(chosen), bool)]
            present = (pool[:, :, None] == qnear[:, None, :]).any(axis=2)
            prior = ((pool[:, :, None] == pool[:, None, :]) & np.tril(np.ones((16, 16), bool), -1)[None]).any(axis=2)
            append = allowed & ~present & ~prior
            ci = np.repeat(center[:, None], 80, axis=1)
            cv = np.zeros_like(ci, bool)
            ci[:, :k] = qnear
            cv[:, :k] = True
            ci[:, 64:] = np.where(append, pool, center[:, None])
            cv[:, 64:] = append
            cw = np.where(cv, mass[ci]-(ci == center[:, None]), 0)
            cy = (((ci[:, :, None] == targets[:, None, :]) & inside[:, None, :]).sum(axis=2)*cv).astype(np.uint8)
            assert np.all(cw >= cy)
            assert np.all(cw >= 0) and np.all(cw.sum(axis=1) <= len(rows)-1)
            np.testing.assert_array_equal(cy.sum(axis=1), inside.sum(axis=1))
            assert np.all(owner[ci] == cell)
            indices[chosen], valid[chosen], weights[chosen], labels[chosen] = ci, cv, cw, cy
    return indices, valid, weights, labels, mass
