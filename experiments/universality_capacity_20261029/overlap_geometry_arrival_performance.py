"""Complete independent arrival into every fixed root-geometry context."""
import time
ENTRY_TIME=time.monotonic()
from .common import *
from . import overlap_geometry_arrival as study
from experiments.universality_capacity_20261028 import sources
import numpy as np
import resource,sys


def run(ds):
    from basemap.run_controller import require_active_lease
    require_active_lease();r=study.registry();out=study.directory(ds)
    if not (out/'projection-verified.json').exists():
        immutable(out/'performance.json',dict(status='complete',scientific_status='unresolved',registration=bind(study.REG),reason='No verified root-attraction projection.',completed_utc=now()));return
    pre=read(out/'prepare.json');roles=np.load(checked(pre['roles']));source,support,x=study.parent.atlas.support(ds);root,local=study.root_layouts(ds,'local')
    q,pos,_=study.parent.atlas.query_pack(ds,study.parent.atlas.registry());pos=pos[4096:];ids,rows=q['ids'][pos],q['source_rows'][pos]
    contexts=roles['contexts'];tree=dict(np.load(checked(read(checked(r['inputs'][ds]['overview_prepare']))['router'])));context_rows={c:study.parent.kernel.member_rows(contexts,roles['training_owner'],c) for c in range(16)}
    canonical=np.load(checked(read(out/'local-projection.json')['arrays']));initial_hash=[study.parent.atlas.sha_bytes(z) for z in (root,x)];host=Path('/proc/loadavg').read_text().strip()
    def request(which):
        which=np.asarray(which,np.int64);tick=time.monotonic();v=sources.Role(source,'H17_calibration_arrivals',rows[which],ids[which]).materialize();fetch=time.monotonic();assert np.array_equal(v,q['vectors'][pos[which]])
        nn,dd=study.parent.fast.nearest(v,x,ids[which],support.ids);rz=study.parent.geometry.interpolation(root,nn,dd);root_done=time.monotonic();owner=study.parent.spatial.route(rz,tree,4)-16;membership=contexts[:,owner];route_done=time.monotonic()
        assert np.array_equal(rz,roles['queries_global'][4096+which]) and np.array_equal(owner,roles['query_owner'][4096+which])
        payload=dict(root=rz,owner=owner,membership=membership);lookup=placement=0.;emitted=0
        for c in range(16):
            ix=np.flatnonzero(membership[c]);emitted+=len(ix)
            if not len(ix):continue
            cr=context_rows[c];t=time.monotonic();nn,dd=study.parent.fast.nearest(np.ascontiguousarray(v[ix]),x[cr],np.ascontiguousarray(ids[which[ix]]),support.ids[cr]);lookup+=time.monotonic()-t;t=time.monotonic()
            z,_=study.parent.kernel.arrival.place(local[c],nn,dd,np.zeros(len(ix),np.uint8),study.parent.kernel.candidates(support.ids[cr],c),r['kernel']['a'],r['kernel']['b'],0.);placement+=time.monotonic()-t
            qp=canonical[f'qpos_{c}'];selected=np.searchsorted(qp,4096+which[ix]);assert np.array_equal(qp[selected],4096+which[ix]);assert np.array_equal(z,canonical[f'queries_attraction_{c}'][selected])
            payload['positions_'+str(c)]=ix;payload['chart_'+str(c)]=z
        end=time.monotonic();return payload,dict(rows=len(which),emitted_context_memberships=emitted,complete_payload_array_bytes=sum(a.nbytes for a in payload.values()),coordinate_payload_bytes=sum(a.nbytes for key,a in payload.items() if key=='root' or key.startswith('chart_')),
            source_fetch_pca_normalization_seconds=fetch-tick,root_lookup_placement_seconds=root_done-fetch,routing_membership_seconds=route_done-root_done,all_context_lookups_seconds=lookup,all_context_placements_seconds=placement,complete_request_seconds=end-tick)
    _,cold=request([0]);cold_ready=time.monotonic()-ENTRY_TIME;warm=[]
    for count in (1,32,256,1024):
        observations=[]
        for repeat in range(3):
            value,timing=request(np.arange(count));observations.append(timing)
            if repeat:
                for key in value:assert np.array_equal(value[key],previous[key]),key
            previous=value
        keys=[k for k in observations[0] if k.endswith('_seconds')]
        warm.append(dict(rows=count,raw=observations,summary={k:dict(median=float(np.median([v[k] for v in observations])),minimum=min(v[k] for v in observations),maximum=max(v[k] for v in observations)) for k in keys}))
    for ix in (np.arange(31,-1,-1),np.array([0]),np.r_[32:64,0:32,0]):request(ix)
    root,local=study.root_layouts(ds,'local');tree=dict(np.load(checked(read(checked(r['inputs'][ds]['overview_prepare']))['router'])));request(np.arange(32))
    assert initial_hash==[study.parent.atlas.sha_bytes(z) for z in (root,x)]
    immutable(out/'performance.json',dict(status='complete',scientific_status='complete',registration=bind(study.REG),dataset=ds,model='overview_context_attraction',cold=dict(module_entry_to_ready_first_point_seconds=cold_ready,request=cold),warm=warm,
        all_contexts_emitted_and_canonical_outputs_exact=True,reverse_singleton_mixed_duplicate_reload_exact=True,frozen_root_and_support=True,resident_unique_support_bytes=x.nbytes,root_coordinate_bytes=root.nbytes,
        prototype_duplicated_context_root_coordinate_bytes=sum(z.nbytes for z in local.values()),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,host_before=host,host_after=Path('/proc/loadavg').read_text().strip(),affinity=sorted(os.sched_getaffinity(0)),source_pca_verified_rows=source.verified_rows,
        scope='Complete source/PCA,root,routing and all required context lookups/attraction outputs. Root geometry can theoretically be shared; this prototype materializes per-context root arrays and discloses their bytes. Three ordered warm observations on a shared host, not latency-tail uncertainty or causal speedups. Encoder,indexlookup,render/network excluded.',elapsed_seconds=time.monotonic()-ENTRY_TIME,completed_utc=now()));source.close()


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
