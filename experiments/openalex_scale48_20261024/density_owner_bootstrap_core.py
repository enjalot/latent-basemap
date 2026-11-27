"""Exact frequency-weighted Spearman for whole-owner resampling."""
import numpy as np


class RankIndex:
    def __init__(self,values):
        values=np.asarray(values,np.float64)
        assert values.ndim==1 and len(values)>0 and np.isfinite(values).all()
        unique,self.groups=np.unique(values,return_inverse=True)
        self.size=len(values);self.groups_count=len(unique)

    def centered(self,weights):
        weights=np.asarray(weights)
        assert weights.shape==(self.size,) and np.issubdtype(weights.dtype,np.integer)
        assert (weights>=0).all() and int(weights.sum())<2**52
        mass=np.bincount(self.groups,weights=weights,minlength=self.groups_count)
        before=np.cumsum(mass)-mass
        ranks=before+(mass+1.)/2.
        return ranks[self.groups]-(int(weights.sum())+1.)/2.


def correlations(source,maps,weights):
    weights=np.asarray(weights);h=source.centered(weights)
    if int(weights.sum())<3:return np.full(len(maps),np.nan)
    hss=float(np.sum(weights*h*h));out=[]
    for index in maps:
        l=index.centered(weights);lss=float(np.sum(weights*l*l))
        value=float(np.sum(weights*h*l)/np.sqrt(hss*lss)) if hss>0 and lss>0 else np.nan
        out.append(float(np.clip(value,-1.,1.)))
    return np.asarray(out,np.float64)


def compute(source_radii,map_radii,owners,repetitions,seed):
    source=RankIndex(source_radii);maps=[RankIndex(v) for v in map_radii]
    owners=np.asarray(owners);assert owners.shape==(source.size,)
    labels,groups,counts=np.unique(owners,return_inverse=True,return_counts=True)
    assert len(labels)>=2 and repetitions>=1
    baseline=correlations(source,maps,np.ones(source.size,np.int64))
    rng=np.random.default_rng(seed);draws=np.empty((repetitions,len(maps)));totals=np.empty(repetitions,np.int64)
    for row in range(repetitions):
        selection=rng.integers(len(labels),size=len(labels));multiplicity=np.bincount(selection,minlength=len(labels))
        weights=multiplicity[groups];totals[row]=weights.sum();draws[row]=correlations(source,maps,weights)
    jackknife=np.empty((len(labels),len(maps)))
    for row in range(len(labels)):jackknife[row]=correlations(source,maps,(groups!=row).astype(np.int64))
    return dict(estimates=baseline,bootstrap_correlations=draws,bootstrap_anchor_counts=totals,
        jackknife_correlations=jackknife,owner_labels=labels,owner_anchor_counts=counts)


def describe(estimates,draws,jackknife):
    estimates=np.asarray(estimates);draws=np.asarray(draws);jackknife=np.asarray(jackknife)
    assert estimates.ndim==1 and draws.shape[1:]==jackknife.shape[1:]==estimates.shape
    records=[]
    for index,value in enumerate(estimates):
        b=draws[:,index];j=jackknife[:,index]
        finite=np.isfinite(b);jfinite=np.isfinite(j)
        records.append(dict(estimate=float(value) if np.isfinite(value) else None,
            defined_bootstrap_draws=int(finite.sum()),total_bootstrap_draws=len(b),
            interval95=np.quantile(b,[.025,.975]).tolist() if finite.all() else None,
            defined_leave_owner_out_draws=int(jfinite.sum()),total_leave_owner_out_draws=len(j),
            leave_owner_out_range=[float(j.min()),float(j.max())] if jfinite.all() else None,
            maximum_absolute_leave_owner_out_shift=float(np.max(np.abs(j-value))) if jfinite.all() and np.isfinite(value) else None))
    return records
