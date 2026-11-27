"""Bounded execution repairs; atlas mathematics and scientific gates unchanged."""
from .common import *
from . import hierarchy_atlas as atlas,hierarchy_math as mathcore
import numpy as np
import sys

REG=ROOT/'registrations/hierarchy-atlas-execution-v2.json'


def setup():
    r=read(REG)
    for b in r['sources']:
        checked(b)
    original=mathcore.nearest
    def contiguous(q,r,qi,ri,k=15):
        return original(np.ascontiguousarray(q),r,np.ascontiguousarray(qi),ri,k=k)
    mathcore.nearest=contiguous
    old_write=atlas.immutable
    def attributed(path,value):
        old_write(path,dict(value,execution_registration=bind(REG)))
    atlas.immutable=attributed


def qualify_score():
    from . import hierarchy_evaluate as e
    from experiments.benchmark_20261019 import metrics,truth
    r=read(REG)
    for b in r['sources']:checked(b)
    rng=np.random.default_rng(291031)
    x=rng.normal(size=(512,23)).astype(np.float32);x/=np.linalg.norm(x,axis=1,keepdims=True)
    ids=np.arange(512,dtype=np.int64)*13+1;qi=ids[:16]
    tr=truth.build_truth(x[:16],x,qi,ids,'cosine')
    rm=rng.normal(size=(512,2));qm=rm[:16].copy();rm[:4]=0;qm[:4]=0
    ro=np.arange(512)%16;qo=ro[:16];kw=e.eligible(qo,ro,ids)
    a=e.measured_score(qm,rm,qi,ids,tr,qo,ro,True)
    b=metrics.score_exact(qm,rm,qi,ids,tr,scaled_fractions=(.0001,.001,.01),**kw)
    for k in ['recall','coverage','rank_strictly_closer','rank_tie_count']:
        assert np.array_equal(a[k],b[k]),k
    oracle=np.empty((16,15),np.int64);distance=np.empty((16,15),np.float64)
    for j in range(16):
        allowed=np.flatnonzero((ro==qo[j])&(ids!=qi[j]))
        ds=metrics._map_distance(qm[j],rm[allowed])
        take=np.lexsort((ids[allowed],ds))[:15]
        oracle[j],distance[j]=allowed[take],ds[take]
    assert np.array_equal(a['map_top15_reference_positions'],oracle)
    assert np.array_equal(a['map_top15_distance_squared'],distance)
    nonzero=a['coverage']>0
    assert np.array_equal(a['map_top15_reference_positions'][nonzero],b['map_top15_reference_positions'][nonzero])
    missing=np.flatnonzero((b['map_top15_reference_positions']<0).all(1))
    assert np.array_equal(missing,np.flatnonzero(~nonzero))
    ix=np.array([3,1,7]);st=e.subtruth(tr,ix,qi[ix])
    v=e.measured_score(qm[ix],rm,qi[ix],ids,st,qo[ix],ro,True)
    assert np.array_equal(v['recall'],a['recall'][ix])
    assert np.allclose(a['excluded_mass'][:,None]+a['eligible_but_missed']+a['recall'],1,atol=1e-12,rtol=0)
    immutable(ROOT/'reports/hierarchy-atlas-score-qualification-v1.json',dict(status='complete',
        registration=bind(atlas.REG),execution_registration=bind(REG),completed_utc=now(),
        recall_coverage_and_rank_oracle_exact=True,independent_eligible_top15_oracle_exact=True,
        zero_coverage_top15_verified=True,truth_subset_reorder_exact=True,full_mass_loss_decomposition=True,
        legacy_dense_diagnostic_empty_rows=missing.tolist(),
        diagnosis='Legacy dense score_exact exits early when no source truth neighbor is eligible, leaving its diagnostic map top15 empty. Tree scoring correctly populates those diagnostics. The repaired qualification verifies every tree top15 against an independent exact stable-ID sort; no production score, tolerance or gate changes.'))


if __name__=='__main__':
    if sys.argv[1]=='qualify_score':qualify_score()
    else:
        setup();getattr(atlas,sys.argv[1])(*sys.argv[2:])
