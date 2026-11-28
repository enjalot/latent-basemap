"""Freeze descriptive 15-start forecasts before any R49 source pilot outcomes."""
from .common import *
from . import query_racing as parent
from .global_structure_core import family_summary
import numpy as np

INTENT=ROOT/'registrations/round49-query-diversity-intent-v1.json'
OUT=ROOT/'registrations/round49-query-start-count-forecast-v1.json'


def weights(kind):
    x=np.array([4.,6.,8.]);target=15.
    transform={'inverse':lambda v:1/v,'log':np.log}[kind]
    design=np.c_[np.ones(3),transform(x)]
    w=np.array([1.,transform(target)])@np.linalg.pinv(design)
    np.testing.assert_allclose(w.sum(),1.,rtol=0,atol=2e-14)
    np.testing.assert_allclose(w@transform(x),transform(target),rtol=0,atol=2e-14)
    return w


def run():
    intent=read(INTENT);assert intent['forecast']['training_start_counts']==[4,6,8]
    assert not (ROOT/'reports/query-diversity/pilot.json').exists()
    gp=ROOT/'registrations/public-dev-metadata-v1.json';g=read(gp)['datasets']['openalex-denseon']['groups']
    assert bind(g['path'])==g;groups=np.load(g['path']);records=[];inputs=[bind(gp),g]
    for support,n in parent.CASES:
        c=parent.case(support,n);values=[];source=[];prior=None
        for method in [parent.BASELINE,parent.METHODS['uniform6'],parent.METHODS['uniform8']]:
            p=parent.inherited.score_path(c,method);r=read(p);assert r['status']=='complete'
            a=r['arrays'];identity={k:a[k] for k in ['budget_labels','truth_ids','truth_offsets','truth_weights']}
            if prior is not None:
                for k in identity:np.testing.assert_array_equal(np.load(identity[k]['path']),np.load(prior[k]['path']))
            prior=identity
            for b in [a['recall'],*identity.values()]:assert bind(b['path'])==b
            v=np.load(a['recall']['path']);assert v.shape==(4096,6) and np.isfinite(v).all()
            values.append(v);source.append(bind(p));inputs.append(bind(p))
        cube=np.asarray(values)
        for kind in ['inverse','log']:
            w=weights(kind);prediction=np.einsum('i,iqb->qb',w,cube)
            summary=family_summary(prediction,groups,seed=49026,draws=2000)
            direct=np.array([1.,1/15 if kind=='inverse' else np.log(15.)])@np.linalg.lstsq(
                np.c_[np.ones(3),1/np.array([4.,6.,8.]) if kind=='inverse' else np.log([4.,6.,8.])],cube.mean(1),rcond=None)[0]
            np.testing.assert_allclose(summary['mean'],direct,rtol=0,atol=2e-14)
            records.append(dict(case=c['key'],model=kind,weights=w.tolist(),observed_means=cube.mean(1).tolist(),
                prediction=summary,input_scores=source))
    immutable(OUT,dict(status='frozen_before_source_pilot',intent=bind(INTENT),source=bind(__file__),inputs=inputs,
        records=records,start_counts=[4,6,8],prediction_start_count=15,
        interpretation='Exploratory three-point descriptive extrapolations. Family bootstrap describes sampling variability of the linear estimator, not model uncertainty or a validated scaling law. No clipped forecasts, model selection, or new 15-start outcomes used. Uniform15 is observed only if the source screen admits independent-query scoring.',
        frozen_utc=now()))
    print('Frozen eight six-budget forecasts for uniform15 before source outcomes.',flush=True)


if __name__=='__main__':run()
