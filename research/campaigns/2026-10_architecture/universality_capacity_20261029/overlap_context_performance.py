"""Full all-context insertion cost for persistent overlapping charts."""
import time
ENTRY_TIME=time.monotonic()
from .common import *
from . import overlap_context as study,overlap_context_kernel as kernel
from experiments.universality_capacity_20261028 import sources
import numpy as np
import resource,sys


def run(ds):
    from basemap.run_controller import require_active_lease
    require_active_lease();r=study.registry();out=study.directory(ds);pre=read(out/'prepare.json');roles=np.load(checked(pre['roles']))
    q,pos,_=study.atlas.query_pack(ds,study.atlas.registry());pos=pos[4096:];assert len(pos)==1024;ids,rows=q['ids'][pos],q['source_rows'][pos]
    source,support,x=study.atlas.support(ds);root,local=study.layouts(ds,'local' if (out/'local-projection.json').exists() else 'controls')
    contexts=roles['contexts'];tree=dict(np.load(checked(read(checked(r['inputs'][ds]['overview_prepare']))['router'])));context_rows={c:kernel.member_rows(contexts,roles['training_owner'],c) for c in range(16)}
    canonical={};models=['root']
    if (out/'controls-projection.json').exists():canonical['root_anchor']=np.load(checked(read(out/'controls-projection.json')['arrays']));models.append('root_anchor')
    if local is not None:
        arr=np.load(checked(read(out/'local-projection.json')['arrays']));canonical.update(bary=arr,attraction=arr);models+=['bary','attraction']
    old_hash=dict(root=study.atlas.sha_bytes(root),support=study.atlas.sha_bytes(x),local={c:study.atlas.sha_bytes(z) for c,z in (local or {}).items()})
    host=Path('/proc/loadavg').read_text().strip()
    def request(model,which):
        which=np.asarray(which,np.int64);tick=time.monotonic();v=sources.Role(source,'H16_calibration_arrivals',rows[which],ids[which]).materialize();fetch=time.monotonic()
        assert np.array_equal(v,q['vectors'][pos[which]])
        nn,dd=study.fast.nearest(v,x,ids[which],support.ids);rz=study.geometry.interpolation(root,nn,dd);root_done=time.monotonic()
        owners=study.spatial.route(rz,tree,4)-16;membership=contexts[:,owners];route_done=time.monotonic()
        assert np.array_equal(rz,roles['queries_global'][4096+which]) and np.array_equal(owners,roles['query_owner'][4096+which])
        payload={'root':rz,'owner':owners,'membership':membership};lookup=placement=0.;emitted=0
        for c in range(16):
            ix=np.flatnonzero(membership[c]);emitted+=len(ix)
            if model=='root' or not len(ix):continue
            cr=context_rows[c];t=time.monotonic();nn,dd=study.fast.nearest(np.ascontiguousarray(v[ix]),x[cr],np.ascontiguousarray(ids[which[ix]]),support.ids[cr]);lookup+=time.monotonic()-t;t=time.monotonic()
            if model=='root_anchor':z=study.geometry.interpolation(root[cr],nn,dd)
            elif model=='bary':z=study.geometry.interpolation(local[c],nn,dd)
            else:z,_=study.kernel.arrival.place(local[c],nn,dd,np.zeros(len(ix),np.uint8),kernel.candidates(support.ids[cr],c),r['kernel']['a'],r['kernel']['b'],0.)
            placement+=time.monotonic()-t;payload['positions_'+str(c)]=ix;payload['chart_'+str(c)]=z
            stored=canonical[model];qp=stored[f'qpos_{c}'];selected=np.searchsorted(qp,4096+which[ix]);assert np.array_equal(qp[selected],4096+which[ix])
            assert np.array_equal(z,stored[f'queries_{model}_{c}'][selected])
        end=time.monotonic();return payload,dict(rows=len(which),emitted_context_memberships=emitted,complete_payload_array_bytes=sum(a.nbytes for a in payload.values()),coordinate_payload_bytes=sum(a.nbytes for key,a in payload.items() if key=='root' or key.startswith('chart_')),
            source_fetch_pca_normalization_seconds=fetch-tick,root_lookup_placement_seconds=root_done-fetch,routing_membership_seconds=route_done-root_done,
            all_context_lookups_seconds=lookup,all_context_placements_seconds=placement,complete_request_seconds=end-tick)
    cold_model=models[-1];_,cold=request(cold_model,[0]);cold_ready=time.monotonic()-ENTRY_TIME;warm=[]
    for model in models:
        for count in (1,32,256,1024):
            observations=[]
            for repeat in range(3):
                value,timing=request(model,np.arange(count));observations.append(timing)
                if repeat:
                    for key in value:assert np.array_equal(value[key],previous[key]),key
                previous=value
            keys=[k for k in observations[0] if k.endswith('_seconds')]
            warm.append(dict(model=model,rows=count,raw=observations,summary={k:dict(median=float(np.median([v[k] for v in observations])),minimum=min(v[k] for v in observations),maximum=max(v[k] for v in observations)) for k in keys}))
        # Canonical per-chart position lookup also checks reversed, singleton,
        # mixed and duplicate arrivals without comparing differently ordered CSR.
        for which in (np.arange(31,-1,-1),np.array([0]),np.r_[32:64,0:32,0]):request(model,which)
    root,local=study.layouts(ds,'local' if local is not None else 'controls');tree=dict(np.load(checked(read(checked(r['inputs'][ds]['overview_prepare']))['router'])))
    for model in models:request(model,np.arange(32))
    assert old_hash==dict(root=study.atlas.sha_bytes(root),support=study.atlas.sha_bytes(x),local={c:study.atlas.sha_bytes(z) for c,z in (local or {}).items()})
    immutable(out/'performance.json',dict(status='complete',registration=bind(study.REG),dataset=ds,models=models,cold=dict(model=cold_model,module_entry_to_ready_first_point_seconds=cold_ready,request=cold),warm=warm,
        all_required_contexts_emitted=True,canonical_outputs_reverse_singleton_mixed_duplicate_reload_exact=True,old_training_coordinates_unchanged=True,
        resident_unique_support_bytes=x.nbytes,root_coordinate_bytes=root.nbytes,local_coordinate_bytes=sum(z.nbytes for z in (local or {}).values()),
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,host_before=host,host_after=Path('/proc/loadavg').read_text().strip(),affinity=sorted(os.sched_getaffinity(0)),source_pca_verified_rows=source.verified_rows,
        scope='Complete source/PCA,overview/routing and every required chart lookup/placement. Root coordinates shared across contexts; local outputs duplicated by fixed chart identity. Ordered shared-host observations with uncontrolled OS cache, not latency-tail or causal speedup estimates. Encoder,map-neighbor index/network/rendering excluded. Peak RSS is process cumulative.',elapsed_seconds=time.monotonic()-ENTRY_TIME,completed_utc=now()));source.close()


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
