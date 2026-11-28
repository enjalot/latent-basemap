"""A fixed candidate envelope for every top-k query in a bounded trust ball.

Let D be the kth-neighbor radius at center c. For |q-c|<=r, those k
references remain within D+r of q. Any reference farther than D+2r from c
cannot enter q's top k. Preserve the whole boundary (including duplicates),
and add positive reference IDs explicitly for the unchanged line-search core.
This certifies top-k membership, not all positive ranks outside the top k.
"""
import numpy as np


def envelope(points, tree, center, radius, positive_ids, k=15):
    points=np.asarray(points);center=np.asarray(center,np.float64)
    ids=np.asarray(positive_ids,np.int64)
    assert points.ndim==2 and points.shape[1]==2 and len(points)>=k
    assert center.shape==(2,) and np.isfinite(center).all()
    assert np.isfinite(radius) and radius>=0
    assert ids.ndim==1 and len(ids)==k and ((ids>=0)&(ids<len(points))).all()
    distance,nearest=tree.query(center,k=k,workers=1)
    d=float(distance[-1]);assert np.isfinite(d)
    # A conservative FP64 allowance covers subtraction/norm/tree boundary
    # roundoff; production coordinates have an independently checked extent.
    magnitude=max(1.,float(np.max(np.abs(center))),float(np.max(np.abs(points[nearest]))),d,radius)
    margin=128*np.finfo(np.float64).eps*magnitude
    cutoff=np.nextafter(d+2*radius+margin,np.inf)
    candidates=np.asarray(tree.query_ball_point(center,cutoff,eps=0.,return_sorted=True),np.int64)
    candidates=np.union1d(candidates,ids)
    assert len(candidates)>=k and np.isin(nearest,candidates).all() and np.isin(ids,candidates).all()
    return candidates,dict(center_k_radius=d,trust_radius=float(radius),candidate_radius=float(cutoff),
                           floating_margin=float(margin),candidate_count=len(candidates))
