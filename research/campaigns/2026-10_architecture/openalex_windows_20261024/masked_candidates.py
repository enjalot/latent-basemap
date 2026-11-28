"""Fixed-owner query fields whose centers can be nearest nonself source anchors."""
import numpy as np


def centers_for(owner, positive):
    mask=owner[positive]==owner[:,None]
    center=positive[np.arange(len(owner)),mask.argmax(axis=1)].copy()
    center[~mask.any(axis=1)]=np.flatnonzero(~mask.any(axis=1))
    assert np.all(owner[center]==owner)
    return center.astype(np.int32),mask.any(axis=1)


def masked_candidates(world, owner, positive, centers):
    from scipy.spatial import cKDTree
    n = len(owner)
    near = np.empty((n, 64), np.int32)
    radius = np.empty(n, np.float64)
    for cell in np.unique(owner):
        rows = np.flatnonzero(owner == cell)
        assert len(rows) > 96
        tree = cKDTree(world[rows])
        for first in range(0, len(rows), 4096):
            selected = rows[first:first+4096]
            distance, local = tree.query(world[centers[selected]], k=66, workers=4)
            indices = rows[local]
            allowed = indices != selected[:, None]
            pick = np.argsort(~allowed, axis=1, kind='stable')[:, :64]
            near[selected] = np.take_along_axis(indices, pick, axis=1)
            radius[selected] = np.take_along_axis(distance, pick, axis=1)[:, 14]
    inside = owner[positive] == owner[:, None]
    append = inside & ~(positive[:, :, None] == near[:, None, :]).any(axis=2)
    indices = np.c_[near, np.where(append, positive, np.arange(n)[:, None])]
    valid = np.c_[np.ones_like(near, bool), append]
    label = np.c_[(near[:, :, None] == positive[:, None, :]).any(axis=2), append]
    assert not np.any((indices == np.arange(n)[:, None]) & valid)
    assert np.all(owner[indices] == owner[:, None])
    assert np.all(label.sum(axis=1) == inside.sum(axis=1))
    return indices, valid, label, radius

