"""Source-to-coordinate costs for sparse/dense anchors in the enlarged atlas."""
import time
ENTRY_TIME=time.monotonic()
from .common import *
from . import local_support as study
from experiments.universality_capacity_20261028 import sources
import numpy as np
import resource,sys


def run(ds):
    from basemap.run_controller import require_active_lease
    require_active_lease();r,out,pre,state,source,support,x=study.source_state(ds);q,pos,_=study.atlas.query_pack(ds,study.atlas.registry());pos=pos[4096:];ids,rows=q['ids'][pos],q['source_rows'][pos]
    root=state['root_training'][:study.SMALL];rp=np.load(checked(read(checked(r['inputs'][ds]['root_projection']))['arrays']));layouts={};projections={};models=[]
    for dim in (2,3):
        if (out/f'projection-d{dim}.json').exists():layouts[dim]=np.load(checked(read(out/f'fit-d{dim}.json')['coordinates']));projections[dim]=np.load(checked(read(out/f'projection-d{dim}.json')['arrays']));models += [f'd{dim}_{v}' for v in study.VARIANTS]
    if not models:immutable(out/'performance.json',dict(status='complete',scientific_status='unresolved',registration=bind(study.REG),reason='No valid dimension projection',completed_utc=now()));source.close();return
    hashes={k:study.atlas.sha_bytes(v) for k,v in layouts.items()};support_sha=study.atlas.sha_bytes(x);root_sha=study.atlas.sha_bytes(root);host=dict(loadavg=Path('/proc/loadavg').read_text().strip(),affinity=sorted(os.sched_getaffinity(0)))
    def request(model,which):
        which=np.asarray(which,np.int64);dim=int(model[1]);variant=model[3:];count=study.SMALL if variant=='fixed' else study.LARGE;tick=time.monotonic();v=sources.Role(source,'H20_calibration_arrivals',rows[which],ids[which]).materialize();loaded=time.monotonic();assert np.array_equal(v,q['vectors'][pos[which]])
        nn,dd=study.fast.nearest(v,x[:study.SMALL],ids[which],support.ids[:study.SMALL]);rz=study.geometry.interpolation(root,nn,dd);root_done=time.monotonic();owner=study.spatial.route(rz,state,4)-16
        nn,dd=study.base.local_search(x[:count],v,support.ids[:count],ids[which],state['training_owner'][:count],owner);lookup_done=time.monotonic();z,_=study.kernel.place(layouts[dim][:count],nn,dd,owner,state['negative_candidates'],r['kernel']['a'],r['kernel']['b'],0.);end=time.monotonic()
        assert np.array_equal(rz,rp['queries_global'][4096+which]) and np.array_equal(owner,rp['query_owner'][4096+which]);assert np.array_equal(z,projections[dim]['queries_'+variant][4096+which])
        return z,dict(rows=len(which),source_fetch_pca_normalization_seconds=loaded-tick,root_lookup_and_coordinate_seconds=root_done-loaded,route_local_lookup_seconds=lookup_done-root_done,local_placement_seconds=end-lookup_done,complete_request_seconds=end-tick,coordinate_payload_bytes=z.nbytes+rz.nbytes)
    cold_model=models[-1];z,cold=request(cold_model,[0]);ready=time.monotonic()-ENTRY_TIME;warm=[]
    for model in models:
        for count in (1,32,256,1024):
            obs=[]
            for repeat in range(3):
                z,t=request(model,np.arange(count));obs.append(t)
                if repeat:assert np.array_equal(z,previous)
                previous=z
            warm.append(dict(model=model,rows=count,raw=obs,summary={k:dict(median=float(np.median([v[k] for v in obs])),minimum=min(v[k] for v in obs),maximum=max(v[k] for v in obs)) for k in obs[0] if k.endswith('_seconds')}))
        full=z
        for ix in (np.arange(31,-1,-1),np.array([0]),np.r_[32:64,0:32,0]):z,t=request(model,ix);assert np.array_equal(z,full[ix])
        state=np.load(checked(pre['state']));root=state['root_training'][:study.SMALL]
        for dim in layouts:layouts[dim]=np.load(checked(read(out/f'fit-d{dim}.json')['coordinates']))
        z,t=request(model,np.arange(32));assert np.array_equal(z,full[:32])
    assert support_sha==study.atlas.sha_bytes(x) and root_sha==study.atlas.sha_bytes(root) and hashes=={k:study.atlas.sha_bytes(v) for k,v in layouts.items()}
    immutable(out/'performance.json',dict(status='complete',scientific_status='complete' if len(models)==4 else 'partial',registration=bind(study.REG),dataset=ds,cold=dict(model=cold_model,module_entry_to_ready_first_point_seconds=ready,request=cold),warm=warm,available_models=models,
        prototype_resident_support_bytes=x.nbytes,minimal_source_support_bytes=dict(fixed=x[:study.SMALL].nbytes,dense=x.nbytes),root_coordinate_bytes=root.nbytes,minimal_local_coordinate_bytes={f'd{d}_{v}':layouts[d][:study.SMALL if v=='fixed' else study.LARGE].nbytes for d in layouts for v in study.VARIANTS},negative_roster_bytes=state['negative_candidates'].nbytes,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,host_before=host,host_after=Path('/proc/loadavg').read_text().strip(),source_pca_verified_rows=source.verified_rows,exact_root_routing_local_coordinates=True,reverse_singleton_mixed_duplicate_reload_exact=True,
        scope='Source/PCA, root65k lookup, fixed16routing, sparse/dense local lookup and32step attraction included. Prototype loads262k and bothdimensions; minimal per-cell bundle bytes separate. Threeordered host observations notlatencytails or causal speedup. Encoder/static-coordinateindex/render/network excluded; old16index times not assumed invariant under changed local geometry.',elapsed_seconds=time.monotonic()-ENTRY_TIME,completed_utc=now()));source.close()

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
