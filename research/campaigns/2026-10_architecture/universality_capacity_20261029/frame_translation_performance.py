"""Complete existing-embedding arrival timing for unchanged charts plus offsets."""
import time
ENTRY_TIME=time.monotonic()
from .common import *
from . import frame_translation as study
from experiments.universality_capacity_20261028 import sources
import numpy as np
import resource,sys


def run(ds):
    from basemap.run_controller import require_active_lease
    require_active_lease();r=study.registry();out=study.directory(ds);pre=read(out/'prepare.json');fit=read(out/'fit.json');inp=pre['inherited']
    q,pos,ev=study.parent.atlas.query_pack(ds,study.parent.PARENT_REGISTRY());pos=pos[4096:];assert len(pos)==1024
    ids,rows=q['ids'][pos],q['source_rows'][pos];source,role,support=study.parent.atlas.support(ds)
    tree=dict(np.load(checked(read(checked(inp['preparation']))['router'])))
    root=np.load(checked(read(checked(inp['global_fit']))['coordinates']));aligned=np.load(checked(pre['aligned_training']));offsets=dict(np.load(checked(fit['offsets'])))
    original=[study.parent.atlas.sha_bytes(v) for v in (root,aligned,support)]
    old=np.load(checked(read(checked(inp['projection']))['arrays']));canonical=np.load(checked(read(out/'projection.json')['arrays']))
    before=dict(loadavg=Path('/proc/loadavg').read_text().strip(),affinity=sorted(os.sched_getaffinity(0)))
    def request(model,which):
        which=np.asarray(which,np.int64);tick=time.monotonic()
        x=sources.Role(source,'H10_calibration_arrivals',rows[which],ids[which]).materialize();prepared=time.monotonic()
        assert np.array_equal(x,q['vectors'][pos[which]])
        nn,dd=study.geometry.nearest(np.ascontiguousarray(x),support,np.ascontiguousarray(ids[which]),role.ids)
        global_z=study.geometry.interpolation(root,nn,dd);root_done=time.monotonic()
        owner=study.spatial.route(global_z,tree,4)-16
        nn,dd=study.parent.atlas.local_search(support,x,role.ids,ids[which],tree['training_owner'],owner);lookup_done=time.monotonic()
        local=study.geometry.interpolation(aligned,nn,dd);local_done=time.monotonic()
        if model!='aligned':local=study.math.translate(local,owner,offsets[model])
        end=time.monotonic();expected=old['queries_local_aligned'][4096+which] if model=='aligned' else canonical['queries_'+model][4096+which]
        assert np.array_equal(local,expected) and np.array_equal(global_z,old['queries_global'][4096+which]) and np.array_equal(owner,old['query_owner'][4096+which])
        return local,dict(rows=len(which),source_fetch_pca_normalization_seconds=prepared-tick,root_lookup_and_coordinate_seconds=root_done-prepared,
            route_and_local_lookup_seconds=lookup_done-root_done,local_interpolation_seconds=local_done-lookup_done,
            fixed_offset_seconds=end-local_done,complete_request_seconds=end-tick)
    cold,cold_timing=request('guarded',[0]);cold_ready=time.monotonic()-ENTRY_TIME;warm=[]
    for model in ('aligned',*study.ARMS):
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
        for ix in (np.arange(31,-1,-1),np.r_[32:64,0:32,0],np.array([0])):
            value,_=request(model,ix);assert np.array_equal(value,full[ix])
        root=np.load(checked(read(checked(inp['global_fit']))['coordinates']));aligned=np.load(checked(pre['aligned_training']))
        tree=dict(np.load(checked(read(checked(inp['preparation']))['router'])));offsets=dict(np.load(checked(fit['offsets'])))
        value,_=request(model,np.arange(32));assert np.array_equal(value,full[:32])
    assert original==[study.parent.atlas.sha_bytes(v) for v in (root,aligned,support)]
    immutable(out/'performance.json',dict(status='complete',registration=bind(study.REG),dataset=ds,
        cold=dict(model='guarded',module_entry_to_ready_first_point_seconds=cold_ready,request=cold_timing),warm=warm,
        old_coordinates_and_support_unchanged=True,canonical_projection_exact=True,reverse_singleton_mixed_duplicate_reload_exact=True,
        source_role=bind(source.role_path),calibration_ids_sha256=study.parent.atlas.sha_bytes(ids),calibration_rows_sha256=study.parent.atlas.sha_bytes(rows),
        resident_support_bytes=support.nbytes,coordinate_bytes=root.nbytes+aligned.nbytes,offset_bytes=sum(v.nbytes for v in offsets.values()),
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,host_before=before,host_after=Path('/proc/loadavg').read_text().strip(),
        scope='Fresh-worker startup includes source/support/cache/CUDA initialization. Warm pipeline includes existing embedding/PCA, exact support lookup, retained overview, routing, local interpolation and optional fixed offset. Both offset arms are loaded. OS cache/order/shared host uncontrolled; three observations do not estimate latency tails. Encoder, map-neighbor ranking, network/render excluded.',
        elapsed_seconds=time.monotonic()-ENTRY_TIME,completed_utc=now()))
    source.close()


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
