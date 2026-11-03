"""Complete calibration arrival costs for each fixed-chart placement rule."""
import time
ENTRY_TIME=time.monotonic()
from .common import *
from . import anchor_dimension as study, hierarchy_math as geometry, hierarchy_windows_v2 as spatial
from experiments.universality_capacity_20261028 import sources
import numpy as np
import resource,sys


def run(ds,partition):
    from basemap.run_controller import require_active_lease
    require_active_lease();r=study.registry();out=study.directory(ds,partition);pre=read(out/'prepare.json');inp=pre['inherited']
    q,pos,ev=study.atlas.query_pack(ds,study.atlas.registry());pos=pos[4096:];assert len(pos)==1024
    ids,rows=q['ids'][pos],q['source_rows'][pos]
    source,role,support=study.atlas.support(ds)
    router=dict(np.load(checked(read(checked(inp['prepare']))['router'])))
    layouts={key:np.load(checked(read(checked(inp[key+'_fit']))['coordinates'])) for key in ('global','local')}
    state=np.load(checked(pre['serving_state']));candidates=state['negative_candidates'];a,b=r['kernel']['a'],r['kernel']['b']
    original={key:study.atlas.sha_bytes(v) for key,v in layouts.items()};support_sha=study.atlas.sha_bytes(support)
    canonical=np.load(checked(read(out/'projection.json')['arrays']));old=np.load(checked(read(checked(inp['projection']))['arrays']));overview=np.load(checked(read(checked(inp['overview_projection']))['arrays']))
    before=dict(loadavg=Path('/proc/loadavg').read_text().strip(),affinity=sorted(os.sched_getaffinity(0)))
    def request(model,which):
        which=np.asarray(which,np.int64);tick=time.monotonic()
        x=sources.Role(source,'H9_calibration_arrivals',rows[which],ids[which]).materialize();prepared=time.monotonic()
        assert np.array_equal(x,q['vectors'][pos[which]])
        nn,dd=geometry.nearest(np.ascontiguousarray(x),support,np.ascontiguousarray(ids[which]),role.ids)
        root=geometry.interpolation(layouts['global'],nn,dd);root_done=time.monotonic()
        owner=geometry.route(x,router) if partition=='source' else spatial.route(root,router,4)-16
        nn,dd=study.atlas.local_search(support,x,role.ids,ids[which],router['training_owner'],owner);lookup_done=time.monotonic()
        if model=='barycenter':local=geometry.interpolation(layouts['local'],nn,dd)
        else:local,_=study.kernel.place(layouts['local'],nn,dd,owner,candidates,a,b,0. if model=='attraction' else 5.)
        end=time.monotonic()
        expected=old['queries_local'][4096+which] if model=='barycenter' else canonical['queries_'+model][4096+which]
        assert np.array_equal(local,expected) and np.array_equal(root,overview['queries_global'][4096+which])
        assert np.array_equal(owner,old['query_owner'][4096+which])
        return local,dict(rows=len(which),source_fetch_pca_normalization_seconds=prepared-tick,
            root_lookup_and_coordinate_seconds=root_done-prepared,route_and_local_lookup_seconds=lookup_done-root_done,
            local_placement_seconds=end-lookup_done,complete_request_seconds=end-tick)
    cold,cold_timing=request('attraction',[0]);cold_ready=time.monotonic()-ENTRY_TIME;warm=[]
    for model in ('barycenter',*study.MODELS):
        for count in (1,32,256,1024):
            observations=[]
            for repeat in range(3):
                z,timing=request(model,np.arange(count));observations.append(timing)
                if repeat:assert np.array_equal(z,previous)
                previous=z
            keys=[k for k in observations[0] if k.endswith('_seconds')]
            summary={k:dict(median=float(np.median([v[k] for v in observations])),minimum=min(v[k] for v in observations),maximum=max(v[k] for v in observations)) for k in keys}
            warm.append(dict(model=model,rows=count,raw=observations,summary=summary))
        full=z
        reverse,_=request(model,np.arange(31,-1,-1));assert np.array_equal(reverse[::-1],full[:32])
        mixed,_=request(model,np.r_[32:64,0:32]);assert np.array_equal(mixed[32:],full[:32])
        one,_=request(model,[0]);assert np.array_equal(one,full[:1])
        # Reload geometry, routing and negative roster; repeat identical arrivals.
        layouts={key:np.load(checked(read(checked(inp[key+'_fit']))['coordinates'])) for key in ('global','local')}
        router=dict(np.load(checked(read(checked(inp['prepare']))['router'])));candidates=np.load(checked(pre['serving_state']))['negative_candidates']
        reload,_=request(model,np.arange(32));assert np.array_equal(reload,full[:32])
    assert original=={key:study.atlas.sha_bytes(v) for key,v in layouts.items()} and support_sha==study.atlas.sha_bytes(support)
    immutable(out/'performance.json',dict(status='complete',registration=bind(study.REG),dataset=ds,partition=partition,dimensions=3,overview_dimensions=2,
        cold=dict(model='attraction',module_entry_to_ready_first_point_seconds=cold_ready,request=cold_timing),warm=warm,
        old_coordinates_and_support_unchanged=True,canonical_projection_exact=True,reverse_singleton_mixed_reload_exact=True,
        source_role=bind(source.role_path),calibration_ids_sha256=study.atlas.sha_bytes(ids),calibration_rows_sha256=study.atlas.sha_bytes(rows),
        resident_support_bytes=support.nbytes,coordinate_bytes=sum(v.nbytes for v in layouts.values()),negative_roster_bytes=candidates.nbytes,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,host_before=before,host_after=Path('/proc/loadavg').read_text().strip(),
        scope='Fresh-worker startup includes support/source/cache/CUDA initialization. Each warm request includes source/PCA, exact source lookup, overview/window routing and one placement rule. OS cache uncontrolled. Three observations are not latency-tail uncertainty. Encoder, map-neighbor ranking, network and rendering excluded.',
        elapsed_seconds=time.monotonic()-ENTRY_TIME,completed_utc=now()))
    source.close()


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
