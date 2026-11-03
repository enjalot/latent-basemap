"""H24 draft: complete frozen64-chart insertion cost at both support levels."""
import time
ENTRY_TIME=time.monotonic()
from .common import *
from . import finer_support as study
from experiments.universality_capacity_20261028 import sources
import numpy as np
import resource,sys


def run(ds):
    from basemap.run_controller import require_active_lease
    require_active_lease();r=study.registry();out=study.directory(ds)
    if not (out/'projection.json').exists():
        immutable(out/'performance.json',dict(status='complete',scientific_status='unresolved',registration=bind(study.REG),reason='No valid new projection',completed_utc=now()));return
    r,out,pre,state,source,support,x,root=study.source_state(ds);inp=r['inputs'][ds]
    oldlayout=np.load(checked(read(checked(inp['small64_fit']))['coordinates']));layout=np.load(checked(read(out/'fit-d3.json')['coordinates']))
    old=np.load(checked(inp['small64_retained_arrays']));new=np.load(checked(read(out/'projection.json')['arrays']));rp=np.load(checked(read(checked(inp['root_projection']))['arrays']))
    models=dict(small64=(study.SMALL,oldlayout,old['queries_attraction']),large64_fixed=(study.SMALL,layout[:study.SMALL],new['queries_fixed']),large64_dense=(study.LARGE,layout,new['queries_dense']))
    q,pos,_=study.atlas.query_pack(ds,study.atlas.registry());pos=pos[4096:];ids,rows=q['ids'][pos],q['source_rows'][pos];before=dict(source=study.atlas.sha_bytes(x),root=study.atlas.sha_bytes(root),old=study.atlas.sha_bytes(oldlayout),new=study.atlas.sha_bytes(layout));host=dict(loadavg=Path('/proc/loadavg').read_text().strip(),affinity=sorted(os.sched_getaffinity(0)))
    def request(model,which):
        which=np.asarray(which,np.int64);count,coords,expected=models[model];tick=time.monotonic();v=sources.Role(source,'H24_calibration_arrivals',rows[which],ids[which]).materialize();loaded=time.monotonic();assert np.array_equal(v,q['vectors'][pos[which]])
        nn,dd=study.fast.nearest(v,x[:study.SMALL],ids[which],support.ids[:study.SMALL]);rz=study.geometry.interpolation(root,nn,dd);rootdone=time.monotonic();owner=study.spatial.route(rz,state,6)-64
        nn,dd=study.fine.local_search(x[:count],v,support.ids[:count],ids[which],state['training_owner'][:count],owner);lookup=time.monotonic();z,_=study.kernel.place(coords,nn,dd,owner,state['negative_candidates'],r['kernel']['a'],r['kernel']['b'],0.);end=time.monotonic()
        assert np.array_equal(rz,rp['queries_global'][4096+which]) and np.array_equal(owner,state['query_owner'][4096+which]) and np.array_equal(z,expected[4096+which])
        return z,dict(rows=len(which),source_fetch_pca_normalization_seconds=loaded-tick,root_lookup_and_coordinate_seconds=rootdone-loaded,route_local_lookup_seconds=lookup-rootdone,local_placement_seconds=end-lookup,complete_request_seconds=end-tick,coordinate_payload_bytes=z.nbytes+rz.nbytes)
    z,cold=request('large64_dense',[0]);ready=time.monotonic()-ENTRY_TIME;warm=[];roster=list(models)
    for count in (1,32,256,1024):
        observations={c:[] for c in roster};saved={}
        for repeat in range(3):
            for model in (roster if repeat%2==0 else roster[::-1]):
                z,t=request(model,np.arange(count));observations[model].append(t)
                if repeat:assert np.array_equal(z,saved[model])
                saved[model]=z
        for model,obs in observations.items():warm.append(dict(model=model,rows=count,raw=obs,summary={k:dict(median=float(np.median([v[k] for v in obs])),minimum=min(v[k] for v in obs),maximum=max(v[k] for v in obs)) for k in obs[0] if k.endswith('_seconds')}))
    for model in roster:
        full,_=request(model,np.arange(1024))
        for ix in (np.arange(31,-1,-1),np.array([0]),np.r_[32:64,0:32,0]):z,t=request(model,ix);assert np.array_equal(z,full[ix])
    state=np.load(checked(pre['state']));root=state['root_training'][:study.SMALL];layout2=np.load(checked(read(out/'fit-d3.json')['coordinates']));models['large64_fixed']=(study.SMALL,layout2[:study.SMALL],new['queries_fixed']);models['large64_dense']=(study.LARGE,layout2,new['queries_dense'])
    for model in ('large64_fixed','large64_dense'):z,t=request(model,np.arange(32));assert np.array_equal(z,models[model][2][4096:4128])
    assert before==dict(source=study.atlas.sha_bytes(x),root=study.atlas.sha_bytes(root),old=study.atlas.sha_bytes(oldlayout),new=study.atlas.sha_bytes(layout2))
    immutable(out/'performance.json',dict(status='complete',scientific_status='complete',registration=bind(study.REG),dataset=ds,cold=dict(model='large64_dense',module_entry_to_ready_first_point_seconds=ready,request=cold),warm=warm,prototype_source_bytes=x.nbytes,minimal_source_bytes={k:x[:v[0]].nbytes for k,v in models.items()},minimal_local_coordinate_bytes={k:v[1].nbytes for k,v in models.items()},root_coordinate_bytes=root.nbytes,negative_roster_bytes=state['negative_candidates'].nbytes,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,host_before=host,host_after=Path('/proc/loadavg').read_text().strip(),source_pca_verified_rows=source.verified_rows,source_root_fine_owner_local_coordinate_parity=True,reverse_singleton_duplicate_reload_exact=True,
        scope='Source/PCA, unchanged65koverview lookup, fixed64routing, local source search and32-step attraction included. Fresh-worker dense first; prototype holds262ksupport and old/new layouts. Three alternating warm observations per batch are descriptive, not latency tails or causal speedups. Minimal serving bytes separate from prototype; encoder/static coordinate index/render/network excluded.',elapsed_seconds=time.monotonic()-ENTRY_TIME,completed_utc=now()));source.close()


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
