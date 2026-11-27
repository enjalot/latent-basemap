"""Exact within/between-owner decomposition of an observed correlation."""
import numpy as np
from scipy.stats import rankdata


def correlation_parts(left, right, owners):
    x,y=np.asarray(left,np.float64),np.asarray(right,np.float64)
    owners=np.asarray(owners)
    assert x.ndim==1 and y.shape==owners.shape==x.shape and len(x)>=3
    assert np.isfinite(x).all() and np.isfinite(y).all()
    labels,groups,counts=np.unique(owners,return_inverse=True,return_counts=True)
    xg=np.bincount(groups,weights=x)/counts;yg=np.bincount(groups,weights=y)/counts
    xw=x-xg[groups];yw=y-yg[groups]
    xb=xg[groups]-x.mean();yb=yg[groups]-y.mean()
    xc=x-x.mean();yc=y-y.mean()
    xss=float(xc@xc);yss=float(yc@yc);norm=np.sqrt(xss*yss)
    within=float(xw@yw);between=float(xb@yb);total=float(xc@yc)
    xws=float(xw@xw);yws=float(yw@yw);xbs=float(xb@xb);ybs=float(yb@yb)
    np.testing.assert_allclose(within+between,total,rtol=1e-12,atol=1e-12*max(norm,1.))
    np.testing.assert_allclose([xws+xbs,yws+ybs],[xss,yss],rtol=1e-12,atol=1e-12*max(xss,yss,1.))
    def corr(cross,a,b):return float(cross/np.sqrt(a*b)) if a>0 and b>0 else None
    defined=bool(norm>0)
    return dict(status='defined' if defined else 'undefined',anchors=len(x),observed_owners=len(labels),
        owner_anchor_counts=dict(min=int(counts.min()),median=float(np.median(counts)),max=int(counts.max()),
            owners_with_one=int((counts==1).sum()),owners_below_8=int((counts<8).sum()),owners_below_16=int((counts<16).sum())),
        correlation=float(total/norm) if defined else None,
        within_component=float(within/norm) if defined else None,
        between_component=float(between/norm) if defined else None,
        within_centered_correlation=corr(within,xws,yws),
        between_mean_correlation=corr(between,xbs,ybs),
        source_within_variance_fraction=xws/xss if xss>0 else None,
        map_within_variance_fraction=yws/yss if yss>0 else None,
        sum_of_components_replays_total=True)


def compute(source_radii, map_radii, owners):
    h,l=np.asarray(source_radii,np.float64),np.asarray(map_radii,np.float64)
    assert (h>0).all() and (l>=0).all() and h.shape==l.shape
    assert np.isfinite(h).all() and np.isfinite(l).all()
    result=dict(rank=correlation_parts(rankdata(h),rankdata(l),owners),
        map_zero_radius_count=int((l==0).sum()))
    if (l>0).all():result['log_radius']=correlation_parts(np.log(h),np.log(l),owners)
    else:result['log_radius']=dict(status='undefined',reason='At least one map radius is zero; no anchor is dropped or epsilon added.')
    return result
