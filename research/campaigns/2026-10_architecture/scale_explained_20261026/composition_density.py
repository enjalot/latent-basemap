"""Coordinate-bound density evidence and fixed depth-four region sensitivity."""
from .common import *
from .jobs import enqueue,spec
from experiments.openalex_scale48_20261024 import density_owner_bootstrap_core as core
import sys
import time
import numpy as np

REG=ROOT/'registrations/composition-density-regions-v1.json'
REPORT=ROOT/'reports/composition-density-regions-v1.json'
BASE=ROOT/'scores/composition-density-regions-v1'


def register():
    qualification=PRIOR/'reports/density-owner-bootstrap-qualification-v1.json'
    assert read(qualification)['status']=='passed' and read(qualification)['core']==bind(core.__file__)
    cases=[]
    for c in read(ROOT/'registrations/density-halving-composition-v1.json')['cases']:
        maps={}
        for name,b in [('native',c['native_fit']),('linear_radius',c['fit'])]:
            f=read(checked(b));d=PRIOR/'reports/density'/(Path(b['path']).parent.name+'.json')
            density=read(d);assert density['status']=='complete' and density['coordinates']==f['coordinates']
            maps[name]=dict(fit=b,density=bind(d))
        prefix='density-owner-bootstrap' if c['key']=='support2m-ref1m' else 'linear-flow-density-owner-bootstrap'
        owner=PRIOR/'reports'/prefix/c['key']/'summary.json';o=read(owner)
        assert o['status']=='complete' and o['original_point_estimates_replayed']
        cases.append(dict(key=c['key'],support=c['support_rows'],references=c['references'],maps=maps,
            owner_report=bind(owner),placement=str(ROOT/'placements/density-halving'/c['key']/'receipt.json')))
    immutable(REG,dict(status='registered',source=bind(__file__),core=bind(core.__file__),
        inherited_core_qualification=bind(qualification),cases=cases,depth=4,repetitions=10000,seed=20261026,
        question='Does linear-radius density gain remain positive when neighboring owners move together in larger inherited regions?',
        sampling_unit='Ancestor at depth4 in the original frozen binary rectangle hierarchy:16 regions. Source-only eligible anchors from that ancestor travel together, and tied ranks are recomputed with integer multiplicities.',
        scope='Secondary sensitivity after the density gains were already known. Reuse the original512-owner results without changing their sampling unit or primary gate. A wider-region interval is not an independent replication or calibrated probability of generalization.',
        selection='All four already registered support/reference cells, same source radii,8000-anchor mask, both maps and fixed hierarchy depth; no outcome-based region choice.',
        composition_gate='Mean Spearman gain>=0.005; report inherited owner interval and new region interval separately. Zero reference ownership/boundary violations required. Retrieval and routing guards are separate.',registered_utc=now()))
    for c in cases:
        enqueue(spec('composition-density-regions-'+c['key']+'-v1',MODULE+'.composition_density',['run',c['key']],
            threads=1,memory=3,seconds=600,disk=.01,outputs=[BASE/c['key']/'summary.json']),
            dependencies=[{**bind(REG),'status':'registered'},dict(path=c['placement'],status='complete')])
    enqueue(spec('composition-density-regions-report-v1',MODULE+'.composition_density',['report'],
        threads=1,memory=2,seconds=180,disk=.01,outputs=[REPORT]),
        dependencies=[dict(path=str(BASE/c['key']/'summary.json'),status='complete') for c in cases])
    print('Registered four fixed-region density sensitivity checks',flush=True)


def run(key):
    from threadpoolctl import threadpool_limits
    start=time.monotonic();r=read(REG)
    assert r['source']==bind(__file__) and r['core']==bind(core.__file__)
    c=next(v for v in r['cases'] if v['key']==key);names=['native','linear_radius'];radii=[];geometry={};reference=None
    for name in names:
        f=read(checked(c['maps'][name]['fit']));d=read(checked(c['maps'][name]['density']))
        assert f['coordinates']==d['coordinates'] and f['reference_count']==d['reference_count']==c['references']
        partition=checked(f['partition']);p=read(partition);s=read(checked(d['source_radii']))
        h=np.load(checked(s['radii']));positions=np.load(checked(s['ids']));l=np.load(checked(d['map_radii']))
        chosen=np.flatnonzero(h>.001)[:8000];assert len(chosen)==8000 and h.shape==l.shape==positions.shape
        owners=np.load(checked(p['owner']),mmap_mode='r');lo=np.load(checked(p['lower']));hi=np.load(checked(p['upper']))
        if reference is None:
            reference=dict(source=d['source_radii'],partition=f['partition']);source=h[chosen];anchor_positions=positions[chosen]
            owner_labels=np.asarray(owners[anchor_positions],np.int64);nodes=p['geometry']['nodes'];mapping=np.full(512,-1,np.int64)
            for node_id,node in enumerate(nodes):
                if node['leaf_owner'] is None:continue
                ancestor=node_id
                while nodes[ancestor]['depth']>r['depth']:ancestor=nodes[ancestor]['parent']
                assert nodes[ancestor]['depth']==r['depth'];mapping[node['leaf_owner']]=ancestor
            assert (mapping>=0).all() and len(np.unique(mapping))==16
            region_labels=mapping[owner_labels];assert len(np.unique(region_labels))==16
        else:
            assert reference==dict(source=d['source_radii'],partition=f['partition'])
            np.testing.assert_array_equal(source,h[chosen]);np.testing.assert_array_equal(anchor_positions,positions[chosen])
            np.testing.assert_array_equal(owner_labels,owners[anchor_positions])
        radii.append(l[chosen]);xy=np.load(checked(f['coordinates']),mmap_mode='r');violations=0
        for first in range(0,len(xy),262144):
            z=xy[first:first+262144];o=owners[first:first+len(z)]
            assert np.isfinite(z).all();violations+=int(np.any((z<lo[o])|(z>=hi[o]),axis=1).sum())
        assert len(xy)==c['references'] and violations==0
        geometry[name]=dict(reference_rows=len(xy),outside_frozen_half_open_owner_bounds=violations,coordinates=f['coordinates'])
    with threadpool_limits(1):result=core.compute(source,radii,region_labels,r['repetitions'],r['seed'])
    old=read(checked(c['owner_report']));owner=next(v for v in old['comparisons'] if v['control']=='native' and v['candidate']=='linear_radius')
    for i,name in enumerate(names):
        observed=read(c['maps'][name]['density']['path'])['density']['0.001']['spearman']
        np.testing.assert_allclose(result['estimates'][i],observed,atol=2e-14,rtol=0)
    delta=core.describe(np.diff(result['estimates']),np.diff(result['bootstrap_correlations'],axis=1),
        np.diff(result['jackknife_correlations'],axis=1))[0]
    np.testing.assert_allclose(delta['estimate'],owner['estimate'],atol=2e-14,rtol=0)
    folder=BASE/key;folder.mkdir(parents=True,exist_ok=False);path=folder/'resampling.npz'
    np.savez(path,**result,anchor_positions=anchor_positions,owner_labels=owner_labels,region_labels=region_labels,owner_to_region=mapping)
    immutable(folder/'summary.json',dict(status='complete',registration=bind(REG),case=c,
        map_order=names,density_estimates=result['estimates'].tolist(),gain=delta['estimate'],mean_gain_gate=delta['estimate']>=.005,
        inherited_512_owner=owner,region16_sensitivity=delta,geometry=geometry,arrays=bind(path),
        region_anchor_counts=result['owner_anchor_counts'].tolist(),point_estimates_replayed=True,
        interpretation=r['scope'],elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print(key,'density gain',delta['estimate'],'16-region interval',delta['interval95'],flush=True)


def report():
    r=read(REG);records=[]
    for c in r['cases']:
        p=BASE/c['key']/'summary.json';d=read(p);assert d['status']=='complete' and d['registration']==bind(REG)
        records.append(dict(case=c['key'],report=bind(p),gain=d['gain'],mean_gain_gate=d['mean_gain_gate'],
            owner_interval=d['inherited_512_owner']['interval95'],region16_interval=d['region16_sensitivity']['interval95'],
            reference_ownership_violations=sum(v['outside_frozen_half_open_owner_bounds'] for v in d['geometry'].values())))
    immutable(REPORT,dict(status='complete',registration=bind(REG),cases=records,interpretation=r['scope'],completed_utc=now()))
    print('Density composition uncertainty complete',flush=True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
