"""Secondary whole-tile resampling sensitivity for the matched density maps."""
from .common import *
from . import density_owner_bootstrap_core as core
from . import density_owner as inherited
from .stage_benchmarks import job
import numpy as np
import sys
import time

INTENT=ROOT/'registrations/density-owner-bootstrap-intent-v1.json'
REG=ROOT/'registrations/density-owner-bootstrap-v1.json'
QUAL=ROOT/'reports/density-owner-bootstrap-qualification-v1.json'
BASE=ROOT/'reports/density-owner-bootstrap'


def context(c):
    inherited.validate();names=list(c['models']);radii=[];decompositions=[];bindings=[]
    owners=None;source=None;selection=None;reference=None
    lookup={}
    for p in inherited.BASE.glob('*/summary.json'):
        r=read(p);lookup[(r['density']['path'],r['density']['sha256'])]=(p,r)
    for name in names:
        m=c['models'][name]
        for b in m['fit'],m['density']:assert bind(b['path'])==b;bindings.append(b)
        d,f=read(m['density']['path']),read(m['fit']['path'])
        assert d['coordinates']==f['coordinates'] and d['reference_count']==f['reference_count']==c['reference_rows']
        assert f['query_rows_in_affinities']==f['query_rows_in_repulsion']==0 and not f['query_interactions']
        op,owner_audit=lookup[(m['density']['path'],m['density']['sha256'])]
        assert owner_audit['fit']==m['fit'] and owner_audit['labels']['support_rows']==c['support_rows']
        assert owner_audit['ordered_reference_ids_and_anchor_routes_replayed'] and owner_audit['original_density_spearman_replayed']
        decompositions.append(bind(op));p=read(f['partition']['path']);s=read(d['source_radii']['path'])
        for b in [f['partition'],d['source_radii'],s['radii'],s['ids'],d['map_radii'],p['owner']]:
            assert bind(b['path'])==b;bindings.append(b)
        h=np.load(s['radii']['path']);positions=np.load(s['ids']['path']);l=np.load(d['map_radii']['path'])
        assert h.shape==l.shape==positions.shape and positions.ndim==1
        assert (np.diff(positions)>0).all() and (positions>=0).all() and (positions<c['reference_rows']).all()
        chosen=np.flatnonzero(h>.001)[:8000];assert len(chosen)==owner_audit['anchors']>=3
        assert hashlib.sha256(positions[chosen].tobytes()).hexdigest()==owner_audit['eligible_position_sha256']
        o=np.asarray(np.load(p['owner']['path'],mmap_mode='r')[positions[chosen]],np.int64)
        if reference is None:
            reference=dict(source=d['source_radii'],partition=f['partition']);source=h[chosen];selection=positions[chosen];owners=o
        else:
            assert reference==dict(source=d['source_radii'],partition=f['partition'])
            np.testing.assert_array_equal(source,h[chosen]);np.testing.assert_array_equal(selection,positions[chosen]);np.testing.assert_array_equal(owners,o)
        radii.append(l[chosen]);assert np.isfinite(l[chosen]).all() and (l[chosen]>=0).all()
    return dict(names=names,source=source,map_radii=radii,owners=owners,positions=selection,
        inherited_decompositions=decompositions,bindings=bindings)


def validate():
    q=read(QUAL);assert q['status']=='passed' and q['core']==bind(core.__file__) and q['producer']==bind(Path(__file__))
    assert q['intent']==bind(INTENT)
    for b in q['bound_sources']:assert bind(b['path'])==b
    r=read(REG);assert r['source']==bind(Path(__file__)) and r['qualification']==bind(QUAL) and r['intent']==bind(INTENT)


def run(index):
    from threadpoolctl import threadpool_limits
    validate();start=time.monotonic();cpu=time.process_time();r=read(REG);intent=read(INTENT)
    c=intent['cases'][int(index)];x=context(c);b=intent['bootstrap']
    with threadpool_limits(1):
        result=core.compute(x['source'],x['map_radii'],x['owners'],b['repetitions'],b['seed'])
    for i,name in enumerate(x['names']):
        observed=read(c['models'][name]['density']['path'])['density']['0.001']['spearman']
        np.testing.assert_allclose(result['estimates'][i],observed,rtol=0,atol=2e-14)
    absolute=core.describe(result['estimates'],result['bootstrap_correlations'],result['jackknife_correlations'])
    comparisons=[]
    for control,candidate in c['comparisons']:
        a=x['names'].index(control);z=x['names'].index(candidate)
        described=core.describe(result['estimates'][[z]]-result['estimates'][[a]],
            result['bootstrap_correlations'][:,[z]]-result['bootstrap_correlations'][:,[a]],
            result['jackknife_correlations'][:,[z]]-result['jackknife_correlations'][:,[a]])[0]
        comparisons.append(dict(control=control,candidate=candidate,**described))
    folder=BASE/c['key'];folder.mkdir(parents=True);arrays=folder/'resampling.npz';assert not arrays.exists()
    np.savez(arrays,**result)
    immutable(folder/'summary.json',dict(status='complete',registration=bind(REG),intent=bind(INTENT),
        key=c['key'],source_support_rows=c['support_rows'],reference_count=c['reference_rows'],
        models=c['models'],model_order=x['names'],absolute=dict(zip(x['names'],absolute)),comparisons=comparisons,
        arrays=bind(arrays),anchors=len(x['source']),observed_owners=len(result['owner_labels']),
        owner_anchor_count_quantiles=np.quantile(result['owner_anchor_counts'],[0,.5,.95,1]).tolist(),
        resampled_anchor_count_quantiles=np.quantile(result['bootstrap_anchor_counts'],[0,.5,.95,1]).tolist(),
        inherited_decompositions=x['inherited_decompositions'],bindings=x['bindings'],
        original_point_estimates_replayed=True,no_primary_gate_changes=True,
        interpretation=intent['uncertainty'],source=bind(Path(__file__)),core=bind(core.__file__),
        elapsed_seconds=time.monotonic()-start,cpu_seconds=time.process_time()-cpu,completed_utc=now()))
    print('Density owner-bootstrap sensitivity complete:',c['key'],len(comparisons),'paired comparisons.',flush=True)


def stage():
    q=read(QUAL);assert q['status']=='passed' and q['core']==bind(core.__file__) and q['producer']==bind(Path(__file__))
    immutable(REG,dict(status='registered',source=bind(Path(__file__)),core=bind(core.__file__),
        qualification=bind(QUAL),intent=bind(INTENT),new_scores_gates_or_selection=False,registered_utc=now()))
    validate();intent=read(INTENT)
    for index,c in enumerate(intent['cases']):
        job('density-owner-bootstrap-'+c['key'],[PYTHON,'-m',MODULE+'.density_owner_bootstrap','run',index],
            seconds=600,threads=1,memory=3,disk=.01,outputs=[BASE/c['key']/'summary.json'],
            dependencies=[REG,QUAL,INTENT,*[m['density']['path'] for m in c['models'].values()]],priority=94)
    print('Four bounded density owner-bootstrap audits queued; no fit or primary gate changed.',flush=True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
