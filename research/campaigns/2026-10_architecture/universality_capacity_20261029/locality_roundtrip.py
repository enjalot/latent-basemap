"""H35: fitted versus inserted coordinates on the two completed H33 charts."""
from .common import *
from . import locality_target as targets, fitted_roundtrip_execution_v2 as baseline
from experiments.benchmark_20261019 import truth
import numpy as np
import sys
import time

REG=ROOT/'registrations/hierarchy-locality-roundtrip-v1.json'
QUAL=ROOT/'reports/hierarchy-locality-roundtrip-qualification-v1.json'
ENROLLED=ROOT/'audits/hierarchy-locality-roundtrip-enrollment-v1.json'
EXPERIMENT='UC-B2-H35-locality-roundtrip-v1'
MODELS=('fixed64','radius64')
METHODS=('fitted','attraction')
teacher=targets.teacher


def directory(ds):
    return ROOT/'hierarchy'/ds/'locality-roundtrip-v1'


def registry():
    r=read(REG)
    for b in r['sources']:
        checked(b)
    return r


def unresolved(out,name,reason):
    out.mkdir(parents=True,exist_ok=True)
    immutable(out/name,dict(status='complete',scientific_status='unresolved',registration=bind(REG),reason=reason,completed_utc=now()))


def load(ds):
    r=registry();inp=r['inputs'][ds]
    role=dict(np.load(checked(inp['roster'])))
    old=dict(np.load(checked(inp['old_query_arrays'])))
    state=dict(np.load(checked(inp['state'])))
    layouts=dict(np.load(checked(inp['native_arrays'])))
    return r,inp,role,old,state,layouts


def qualify():
    start=time.monotonic();r=registry();checks=[]
    for b in r['inherited_qualifications']:
        assert read(checked(b))['status']=='passed'
    for ds in r['inputs']:
        _,inp,role,old,state,layouts=load(ds)
        ids=np.asarray(state['training_ids'],np.int64);pos=role['positions'];qi=np.asarray(role['query_ids'],np.int64)
        assert np.array_equal(ids[pos],qi) and np.array_equal(role['owners'],state['training_owner'][pos])
        assert np.array_equal(qi,old['query_ids']) and np.array_equal(pos,old['positions'])
        assert len(np.unique(role['families']))==544
        assert np.array_equal(role['development'],np.arange(512)) and np.array_equal(role['calibration'],np.arange(512,544))
        t=read(checked(inp['truth_manifest']))
        assert t['query_ids_sha256']==truth.array_sha256(qi) and t['reference_ids_sha256']==truth.array_sha256(ids)
        graph=np.load(checked(inp['graph_arrays']))
        assert np.array_equal(old['anchor_indices'],graph['indices'][pos])
        assert np.array_equal(old['anchor_distances'],graph['distances'][pos])
        assert not np.any(ids[old['anchor_indices']]==qi[:,None])
        for model in MODELS:
            assert layouts[model+'_coordinates'].shape==(262144,3)
        for b in inp['baseline_profiles'].values():
            v=dict(np.load(checked(read(checked(b))['per_query'])))
            assert np.array_equal(v['query_ids'],qi[:512]) and np.array_equal(v['query_families'],role['families'][:512])
        checks.append(dict(dataset=ds,exact_roster_and_family_pairing=True,canonical_target_ids_exact=True,
            source_anchors_replay_original_self_excluded_graph=True,new_native_chart_shape=[262144,3],
            inherited_512_training_and32_cost_only_roles=True))
    immutable(QUAL,dict(status='passed',registration=bind(REG),checks=checks,
        scope='Inherited graph/kernel/score qualifications plus actual input metadata; no new source search, targets or fits.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def project(ds):
    from basemap.run_controller import require_active_lease
    require_active_lease();start=time.monotonic();out=directory(ds);out.mkdir(parents=True,exist_ok=True)
    if not QUAL.exists() or read(QUAL)['status']!='passed':
        unresolved(out,'projection-attempt.json','Input qualification did not pass');return
    r,inp,role,old,state,layouts=load(ds)
    nn,dd,qo=old['anchor_indices'],old['anchor_distances'],role['owners']
    native=np.load(checked(inp['old_coordinates']))
    k=r['kernel']
    def place(z,ix):
        return teacher.kernel.place(z,nn[ix],dd[ix],qo[ix],state['negative_candidates'],k['a'],k['b'],0.)[0]
    old_placed=place(native,np.arange(544))
    assert np.array_equal(old_placed,old['d3_attraction'])
    assert np.array_equal(native[role['positions']],old['d3_fitted'])
    cal=role['calibration'];times=[]
    for repeat in range(2):
        tick=time.monotonic();values={m:place(layouts[m+'_coordinates'],cal) for m in MODELS};times.append(time.monotonic()-tick)
        if repeat:
            assert all(np.array_equal(values[m],previous[m]) for m in MODELS)
        previous=values
    forecast=4*times[-1]*544/len(cal)+30;remaining=180-(time.monotonic()-start)
    immutable(out/'projection-cost.json',dict(status='admitted' if forecast<remaining else 'resource_limited',registration=bind(REG),
        cold_seconds=times[0],warm_seconds=times[1],forecast_remaining_seconds=forecast,available_seconds=remaining,
        formula='4*warm32cost-only placements forbothnewmaps*544/32+30; whole180sbound',created_utc=now()))
    if forecast>=remaining:
        unresolved(out,'projection-attempt.json','Registered placement cost gate');return
    arrays=dict(query_ids=role['query_ids'],families=role['families'],positions=role['positions'],owners=qo)
    for model in MODELS:
        z=layouts[model+'_coordinates'];value=place(z,np.arange(544))
        for ix in (np.arange(31,-1,-1),np.array([0]),np.r_[32:64,0:32,0]):
            assert np.array_equal(value[ix],place(z,ix))
        arrays[model+'_fitted']=z[role['positions']]
        arrays[model+'_attraction']=value
    path=out/'query-placements.npz';np.savez_compressed(path,**arrays)
    with np.load(path) as a:
        assert all(np.array_equal(a[key],value) for key,value in arrays.items())
    immutable(out/'projection.json',dict(status='complete',registration=bind(REG),dataset=ds,arrays=bind(path),
        roster=inp['roster'],truth_manifest=inp['truth_manifest'],native_arrays=inp['native_arrays'],
        exact_old_fitted_and_attraction_replay=True,singleton_reverse_duplicate_reload_exact=True,
        scope='Only544existing trainingprobe placements; source-neighbor indices/distances andglobal source targets reused exactly. New reference geometry is the retainedH33fit, not refitted.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    immutable(out/'projection-attempt.json',dict(status='complete',scientific_status='complete',registration=bind(REG),
        projection=bind(out/'projection.json'),completed_utc=now()))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
