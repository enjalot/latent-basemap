"""Follow identical source-only anchors through the nested reference ladder."""
from .common import *
from .public_source import Source,ReferenceView
from .reference_scaling import ARMS
from experiments.metrics.density_v3 import high_d_radii,low_d_radii,spearman,DensityV3Error
import numpy as np
import sys
import time

COUNTS=[1000000,2000000,4000000,8000000]
REG=ROOT/'registrations/nested-density-matched-anchors-v1.json'
WORK=ROOT/'data/density-matched-scaling'


def paired_correlations(hd,ld,epsilon,*,draws=2000,seed=20261024):
    """A source-only common mask; each bootstrap draw follows identical anchors."""
    hd=np.asarray(hd,np.float64);ld=np.asarray(ld,np.float64)
    assert hd.ndim==2 and ld.ndim==3 and ld.shape[1:]==hd.shape
    mask=(hd>epsilon).all(axis=0)
    if mask.sum()<3:return dict(status='undefined',reason='Fewer than three common source-eligible anchors',eligible=int(mask.sum()))
    source=hd[:,mask];maps=ld[:,:,mask];n=source.shape[1]
    def evaluate(take):
        result=np.full(maps.shape[:2],np.nan)
        for arm in range(len(maps)):
            for scale in range(len(source)):
                try:result[arm,scale]=spearman(source[scale,take],maps[arm,scale,take])
                except DensityV3Error:pass
        return result
    values=evaluate(np.arange(n));rng=np.random.default_rng(seed)
    samples=np.stack([evaluate(rng.integers(0,n,size=n)) for _ in range(draws)])
    def intervals(sample):
        answer=[]
        for arm in sample.transpose(1,2,0):
            row=[]
            for column in arm:
                finite=column[np.isfinite(column)]
                row.append(dict(finite_draws=len(finite),interval95=np.quantile(finite,[.025,.975]).tolist() if len(finite) else None))
            answer.append(row)
        return answer
    def nullable(value):
        return [[float(x) if np.isfinite(x) else None for x in row] for row in value]
    return dict(status='complete',epsilon=epsilon,eligible=n,excluded=int((~mask).sum()),
        spearman=nullable(values),pointwise_anchor_bootstrap=intervals(samples),
        adjacent_scale_change=nullable(np.diff(values,axis=1)),
        adjacent_scale_bootstrap=intervals(np.diff(samples,axis=2)),
        occupancy_minus_cold=nullable(values[1:]-values[:1]),
        occupancy_minus_cold_bootstrap=intervals(samples[:,1:]-samples[:,:1]),
        bootstrap_draws=draws,seed=seed,
        uncertainty='Conditional IID-anchor resampling of the same1024points from thefirst1Mprefix. This is a sensitivity interval,not a source-family,optimizer-seed orwhole8Mpopulation confidence interval.')


def qualify():
    rng=np.random.default_rng(41)
    x=rng.normal(size=(128,12)).astype(np.float32);x/=np.linalg.norm(x,axis=1,keepdims=True)
    anchors=np.array([0,7,15,21,31])
    radii=np.stack([high_d_radii(x[:n],anchors,corpus_chunk=29,anchor_tile=3,threads=1) for n in [32,64,128]])
    assert (np.diff(radii,axis=0)<=2e-7).all()
    dense=[]
    for n in [32,64,128]:
        rr=[]
        for row in anchors:
            d=np.einsum('ij,ij->i',x[:n]-x[row],x[:n]-x[row]);d[row]=np.inf
            rr.append(np.sqrt(np.sort(d)[:15].astype(np.float64)).mean())
        dense.append(rr)
    np.testing.assert_allclose(radii,dense,rtol=0,atol=2e-7)
    h=np.array([[0,1,2,3,4,5],[0,.8,1.8,2.8,3.8,4.8],[0,.5,1.5,2.5,3.5,4.5]])
    l=np.stack([h**2,np.sqrt(h)])
    r=paired_correlations(h,l,.001,draws=64)
    assert r['eligible']==5
    np.testing.assert_allclose(r['spearman'],1.,rtol=0,atol=1e-15)
    np.testing.assert_array_equal(r['occupancy_minus_cold'],[[0.,0.,0.]])
    collapsed=paired_correlations(h,np.ones_like(l),.001,draws=16)
    assert all(v is None for row in collapsed['spearman'] for v in row)
    write(ROOT/'reports/nested-density-matched-qualification-v1.json',dict(status='passed',
        exact_self_excluded_nested_source_oracle=True,monotone_source_radius_with_growth=True,
        common_source_mask_and_paired_bootstrap_fixture=True,collapsed_map_is_undefined=True,
        core=bind(Path(__file__)),metric_core=bind(REPO/'experiments/metrics/density_v3.py'),
        component_audit_core=bind(Path(__file__).with_name('density_source_audit.py')),completed_utc=now()))


def source_radii(count):
    started=time.monotonic();n=int(count);r=read(REG);assert n in r['reference_counts']
    qp=Path(r['qualification']);q=read(qp)
    assert q['status']=='passed' and q['core']==bind(Path(__file__))
    assert q['metric_core']==bind(REPO/'experiments/metrics/density_v3.py')
    assert q['component_audit_core']==bind(Path(__file__).with_name('density_source_audit.py'))
    anchors=np.load(r['anchor_rows']['path']);assert bind(r['anchor_rows']['path'])==r['anchor_rows']
    source=Source('openalex-denseon');view=ReferenceView(source,'proj_8m',n)
    stable=source.arrays('proj_8m')[1][anchors]
    np.testing.assert_array_equal(stable,np.load(r['anchor_ids']['path']))
    hd=high_d_radii(view,anchors,k=15,corpus_chunk=100000,anchor_tile=256,threads=8)
    # Three full component-distance checks supplement the shared metric qualification.
    from .density_source_audit import component_radii
    take=np.array([0,len(anchors)//2,len(anchors)-1]);direct=component_radii(view,anchors[take],threads=4)
    error=abs(hd[take]-direct);assert error.max()<=2e-6
    source.close();folder=WORK/str(n);folder.mkdir(parents=True,exist_ok=True)
    np.save(folder/'source-radii.npy',hd)
    write(folder/'source.json',dict(status='complete',reference_count=n,anchor_rows=r['anchor_rows'],anchor_ids=r['anchor_ids'],
        radii=bind(folder/'source-radii.npy'),registration=bind(REG),qualification=bind(qp),
        role_manifest=source.record['role_manifest'],full_component_witness_positions=take.tolist(),
        full_component_witness_errors=error.tolist(),source=bind(Path(__file__)),elapsed_seconds=time.monotonic()-started,completed_utc=now()))


def map_radii(count,arm):
    start=time.monotonic();n=int(count);r=read(REG);assert arm in ARMS
    fp=Path(r['fits'][str(n)][arm]);fit=read(fp)
    assert fit['fitted_rows']==fit['reference_count']==n and fit['reference_role']=='proj_8m'
    assert not fit['query_interactions'] and fit['dimension']==2
    assert bind(fit['coordinates']['path'])==fit['coordinates']
    p=read(fit['partition']['path']);assert bind(fit['partition']['path'])==fit['partition']
    anchors=np.load(r['anchor_rows']['path']);ids=np.load(p['ids']['path'],mmap_mode='r')
    np.testing.assert_array_equal(ids[anchors],np.load(r['anchor_ids']['path']))
    xy=np.load(fit['coordinates']['path'],mmap_mode='r');assert len(xy)==n
    ld=low_d_radii(xy,anchors,k=15,threads=4)
    folder=WORK/str(n);folder.mkdir(parents=True,exist_ok=True);path=folder/(arm+'.npy');np.save(path,ld)
    write(folder/(arm+'.json'),dict(status='complete',reference_count=n,arm=arm,
        fit=bind(fp),coordinates=fit['coordinates'],anchor_rows=r['anchor_rows'],anchor_ids=r['anchor_ids'],radii=bind(path),
        lower=p['lower'],upper=p['upper'],registration=bind(REG),source=bind(Path(__file__)),
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def readout():
    r=read(REG);hd=[];ld=[[],[]];bindings=[];common_lower=common_upper=None
    for n in COUNTS:
        source=WORK/str(n)/'source.json';s=read(source)
        for key in ['anchor_rows','anchor_ids']:assert s[key]==r[key]
        assert bind(s['radii']['path'])==s['radii'];hd.append(np.load(s['radii']['path']));bindings.append(bind(source))
        for i,arm in enumerate(ARMS):
            path=WORK/str(n)/(arm+'.json');m=read(path)
            assert m['anchor_rows']==r['anchor_rows'] and m['anchor_ids']==r['anchor_ids']
            assert bind(m['radii']['path'])==m['radii'];ld[i].append(np.load(m['radii']['path']));bindings.append(bind(path))
            lower=np.load(m['lower']['path']);upper=np.load(m['upper']['path'])
            if common_lower is None:common_lower,common_upper=lower,upper
            np.testing.assert_array_equal(lower,common_lower);np.testing.assert_array_equal(upper,common_upper)
    hd=np.stack(hd);ld=np.asarray(ld);assert np.max(np.diff(hd,axis=0))<=2e-6
    results=[paired_correlations(hd,ld,eps,draws=r['bootstrap_draws'],seed=r['seed']) for eps in r['epsilons']]
    def slopes(values):
        good=(values>0).all(axis=0);x=np.log(np.asarray(COUNTS)/COUNTS[0]);x-=x.mean()
        slope=(x[:,None]*np.log(values[:,good])).sum(axis=0)/(x@x)
        return dict(positive_at_every_scale=int(good.sum()),zero_at_any_scale=int((~good).sum()),
            quantiles=np.quantile(slope,[0,.05,.5,.95,1]).tolist() if len(slope) else None)
    write(ROOT/'reports/nested-density-matched-anchors-v1.json',dict(status='complete',registration=bind(REG),
        inputs=bindings,counts=COUNTS,arms=ARMS,results=results,
        source_radius_exponents=slopes(hd),map_radius_exponents={arm:slopes(ld[i]) for i,arm in enumerate(ARMS)},
        source_radius_quantiles=np.quantile(hd,[0,.05,.5,.95,1],axis=1).T.tolist(),
        map_radius_quantiles={arm:np.quantile(ld[i],[0,.05,.5,.95,1],axis=1).T.tolist() for i,arm in enumerate(ARMS)},
        identical_original_owner_bounds=True,
        interpretation='Diagnostic common-anchor growth curve for points already in the first1Mprefix. It complements whole-universe density-v3 pools and does not replace them. Radius exponents describe these four maps and fixed owner bounds;they are not intrinsic-dimensionality estimates or universal laws.',
        source=bind(Path(__file__)),completed_utc=now()))


if __name__=='__main__':
    {'qualify':qualify,'source':source_radii,'map':map_radii,'readout':readout}[sys.argv[1]](*sys.argv[2:])
