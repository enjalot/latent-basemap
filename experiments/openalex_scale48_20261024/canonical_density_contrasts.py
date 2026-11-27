"""Matched heldout-density changes across canonical training scales and methods."""
from .common import *
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
from experiments.metrics.density_v3 import spearman, DensityV3Error
import numpy as np
import sys
import time

REG = ROOT/'registrations/canonical-density-contrasts-v1.json'
QUAL = ROOT/'reports/canonical-density-contrasts-qualification-v1.json'
SEED = 2026102410


def rho(x,y):
    try:
        return spearman(x,y)
    except DensityV3Error:
        return np.nan


def nullable(x):
    if isinstance(x,np.ndarray):return nullable(x.tolist())
    if isinstance(x,list):return [nullable(v) for v in x]
    return float(x) if np.isfinite(x) else None


def paired(source, control, candidate, *, draws=2000):
    source,control,candidate=map(lambda x:np.asarray(x,np.float64),(source,control,candidate))
    assert source.shape==control.shape==candidate.shape and source.ndim==1 and len(source)>=3
    assert all(np.isfinite(x).all() for x in [source,control,candidate])
    means=np.array([rho(source,control),rho(source,candidate)])
    rng=np.random.default_rng(SEED);samples=np.empty((draws,3))
    for i in range(draws):
        take=rng.integers(0,len(source),len(source))
        a,b=rho(source[take],control[take]),rho(source[take],candidate[take])
        samples[i]=[a,b,b-a]
    intervals=[];finite_draws=[]
    for column in samples.T:
        valid=np.isfinite(column);finite_draws.append(int(valid.sum()))
        intervals.append(np.quantile(column,[.025,.975]).tolist() if valid.all() else None)
    return dict(labels=['control_spearman','candidate_spearman','candidate_minus_control'],
        estimates=nullable(np.r_[means,means[1]-means[0]]),interval95=intervals,
        finite_draws=finite_draws,draws=draws,seed=SEED,anchors=len(source))


def qualify():
    x=np.arange(1,65,dtype=float)
    a=paired(x,x,x*x,draws=64)
    np.testing.assert_allclose(a['estimates'],[1,1,0],atol=1e-15)
    np.testing.assert_allclose(a['interval95'],[[1,1],[1,1],[0,0]],atol=1e-15)
    b=paired(x,x,-x,draws=64)
    np.testing.assert_allclose(b['estimates'],[1,-1,-2],atol=1e-15)
    np.testing.assert_allclose(b['interval95'],[[1,1],[-1,-1],[-2,-2]],atol=1e-15)
    c=paired(x,x,np.ones_like(x),draws=16)
    assert c['estimates'][1:] == [None,None] and c['finite_draws']==[16,0,0]
    assert c['interval95'][1:] == [None,None]
    # Tied ranks are reranked independently for each bootstrap sample.
    tied=np.floor(x/4)
    d=paired(x,tied,tied,draws=64)
    assert d['estimates'][2]==0 and d['interval95'][2]==[0,0]
    immutable(QUAL,dict(status='passed',monotone_and_inverse_analytic_oracles=True,
        collapsed_maps_undefined=True,identical_tied_maps_exact_zero=True,
        metric_core=bind(REPO/'experiments/metrics/density_v3.py'),source=bind(Path(__file__)),completed_utc=now()))


def stage():
    qualify()
    cp=ROOT/'registrations/benchmark-density-catalog-v1.json';catalog=read(cp)
    conditions={(c['dataset'],c['method'],c['training_rows']):c for c in catalog['conditions']}
    extension=ROOT/'registrations/openalex4m-U3-d-matrix-extension-v1.json'
    assert read(extension)['status']=='registered'
    conditions['openalex-denseon','U3-d',4000000]=dict(key='openalex-denseon-4000000-U3-d',dataset='openalex-denseon',method='U3-d',training_rows=4000000)
    comparisons=[]
    def add(kind,label,control,candidate):
        a,b=conditions[control],conditions[candidate]
        assert a['dataset']==b['dataset']
        index=len(comparisons);identifier=f'canonical-density-contrast-{index:03d}-v1'
        path=lambda c:ROOT/'reports/benchmark-density'/c['key']/'ref_heldout.json'
        out=ROOT/'reports/canonical-density-contrasts'/(f'{index:03d}.json')
        comparisons.append(dict(index=index,kind=kind,label=label,dataset=a['dataset'],
            control_key=a['key'],candidate_key=b['key'],control_report=str(path(a)),candidate_report=str(path(b)),output=str(out)))
        job(identifier,[PYTHON,'-m',MODULE+'.canonical_density_contrasts','run',index],seconds=600,
            threads=1,memory=3,disk=.005,outputs=[out],dependencies=[REG,QUAL,path(a),path(b)],priority=95)
        validate(read(ROOT/'specs'/(identifier+'.job.json')),read(ROOT/'campaign.json'))
    for ds in sorted({key[0] for key in conditions}):
        for method in ['N2','U2-d','U2-n60']:
            for old,new in [(524288,2000000),(2000000,4000000)]:
                add('canonical_training_size',f'{method} {new} minus {old}',(ds,method,old),(ds,method,new))
        for n in [524288,2000000,4000000]:
            for method in ['U2-d','U2-n60']:
                add('canonical_method',f'{method} minus N2 at{n}',(ds,'N2',n),(ds,method,n))
    for method,base in [('N3','N2'),('U3-d','U2-d')]:
        add('canonical_training_size',f'{method} 4000000 minus 2000000',('openalex-denseon',method,2000000),('openalex-denseon',method,4000000))
        for n in [2000000,4000000]:
            add('canonical_dimension',f'{method} minus {base} at{n}',('openalex-denseon',base,n),('openalex-denseon',method,n))
    immutable(REG,dict(status='registered',comparisons=comparisons,catalog=bind(cp),matrix_extension=bind(extension),
        reference_role='ref_heldout',reference_count=1000000,primary_epsilon=.001,primary_anchor_limit=8000,
        primary_anchor_policy='The exact inherited sorted-pool first8000 source-eligible anchors; source-only mask shared within each pair.',
        sensitivity='Report original epsilon sensitivity andthe same-pool random-draw-order first8000 andall-eligible anchors;no retuning.',
        uncertainty='Paired2000 IID-anchor bootstrap,reranking each resample;conditional sensitivity intervals for the fixed source pool andmaps. These are not source-family,optimizer-seed,codebook oradaptive-selection confidence intervals. Only the public heldout role is used.',
        purpose='Describe density ordering alongside the fixed-heldout retrieval andFFR scaling curves. No new density advancement gate orcomposite.',
        qualification=bind(QUAL),source=bind(Path(__file__)),registered_utc=now()))
    print('Canonical heldout-density contrasts staged',len(comparisons),flush=True)


def run(index):
    start=time.monotonic();reg=read(REG);qual=read(QUAL)
    assert reg['source']==qual['source']==bind(Path(__file__))
    assert qual['metric_core']==bind(REPO/'experiments/metrics/density_v3.py')
    c=next(c for c in reg['comparisons'] if c['index']==int(index))
    a,b=read(c['control_report']),read(c['candidate_report'])
    assert a['status']==b['status']=='complete' and a['source_radii']==b['source_radii']
    assert a['reference_count']==b['reference_count']==1000000
    assert bind(a['source_radii']['path'])==a['source_radii'];source=read(a['source_radii']['path'])
    assert source['dataset']==c['dataset'] and source['role']=='ref_heldout'
    for report in [a,b]:
        assert bind(report['registration']['path'])==report['registration']
        admitted=read(report['registration']['path'])
        assert admitted['coordinates']==report['coordinates']
        assert bind(report['coordinates']['path'])==report['coordinates']
    bindings=[source['ids'],source['radii'],a['map_radii'],b['map_radii']]
    for binding in bindings:assert bind(binding['path'])==binding
    positions,hd,x,y=[np.load(v['path']) for v in bindings]
    assert hd.shape==x.shape==y.shape==positions.shape and np.all(np.diff(positions)>0)
    selection=np.flatnonzero(hd>reg['primary_epsilon'])[:reg['primary_anchor_limit']]
    result=paired(hd[selection],x[selection],y[selection])
    for report,mean in zip([a,b],result['estimates']):
        primary=report['density'][str(reg['primary_epsilon'])]
        if mean is None:assert primary.get('status')=='undefined'
        else:
            assert primary['n_anchors']==len(selection)
            np.testing.assert_allclose(mean,primary['spearman'],atol=1e-14,rtol=0)
    order=np.random.default_rng(42).choice(1000000,len(positions),replace=False)
    np.testing.assert_array_equal(np.sort(order),positions)
    random_positions=np.searchsorted(positions,order);sensitivity=[]
    for epsilon in [0.,.0001,.001,.01]:
        eligible=hd>epsilon
        for policy,take in [('legacy_sorted_first8000',np.flatnonzero(eligible)[:8000]),
                           ('random_draw_order_first8000',random_positions[eligible[random_positions]][:8000]),
                           ('all_eligible_pool',np.flatnonzero(eligible))]:
            first,second=rho(hd[take],x[take]),rho(hd[take],y[take])
            sensitivity.append(dict(epsilon=epsilon,policy=policy,anchors=len(take),
                control=nullable(first),candidate=nullable(second),difference=nullable(second-first)))
    immutable(c['output'],dict(status='complete',registration=bind(REG),comparison=c,
        control=bind(c['control_report']),candidate=bind(c['candidate_report']),shared_source=a['source_radii'],
        primary=result,sensitivity=sensitivity,primary_anchor_position_sha256=hashlib.sha256(positions[selection].tobytes()).hexdigest(),
        zero_map_radii=dict(control=int((x[selection]==0).sum()),candidate=int((y[selection]==0).sum())),
        uncertainty=reg['uncertainty'],source=bind(Path(__file__)),elapsed_seconds=time.monotonic()-start,completed_utc=now()))


if __name__=='__main__':
    {'stage':stage,'run':run}[sys.argv[1]](*sys.argv[2:])
