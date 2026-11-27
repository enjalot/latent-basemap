"""Complete fixed64-chart calibration arrivals, including inherited overview work."""
import time
ENTRY_TIME=time.monotonic()
from .common import *
from . import finer_atlas as study
from experiments.universality_capacity_20261028 import sources
import numpy as np
import resource,sys


def run(ds):
    from basemap.run_controller import require_active_lease
    require_active_lease();r,out,pre,state,source,support,x,root=study.source_state(ds)
    q,pos,ev=study.atlas.query_pack(ds,study.atlas.registry());pos=pos[4096:];ids,rows=q['ids'][pos],q['source_rows'][pos]
    rp=np.load(checked(read(checked(r['inputs'][ds]['root_projection']))['arrays']));layouts={};projections={};models=['overview_window']
    if (out/'projection-controls.json').exists():layouts['controls']=root;projections['controls']=np.load(checked(read(out/'projection-controls.json')['arrays']));models.append('local_anchor_overview')
    for dim in (2,3):
        kind=f'd{dim}'
        if (out/f'projection-{kind}.json').exists():
            layouts[kind]=np.load(checked(read(out/f'fit-{kind}.json')['coordinates']));projections[kind]=np.load(checked(read(out/f'projection-{kind}.json')['arrays']));models += ['local_bary','local_attraction'] if dim==2 else ['d3_barycenter','d3_attraction']
    hashes={k:study.atlas.sha_bytes(v) for k,v in layouts.items()};rootsha=study.atlas.sha_bytes(root);xsha=study.atlas.sha_bytes(x);a,b=r['kernel']['a'],r['kernel']['b'];before=dict(loadavg=Path('/proc/loadavg').read_text().strip(),affinity=sorted(os.sched_getaffinity(0)))
    def request(model,which):
        which=np.asarray(which,np.int64);tick=time.monotonic();v=sources.Role(source,'H18_calibration_arrivals',rows[which],ids[which]).materialize();loaded=time.monotonic();assert np.array_equal(v,q['vectors'][pos[which]])
        nn,dd=study.fast.nearest(v,x,ids[which],support.ids);rz=study.geometry.interpolation(root,nn,dd);root_done=time.monotonic();labels=study.spatial.route(rz,state,6)-64;kind=study.branch(model)
        if kind=='root':result=rz;lookup_done=time.monotonic();expected=rp['queries_global'][4096+which]
        else:
            nn,dd=study.local_search(x,v,support.ids,ids[which],state['training_owner'],labels);lookup_done=time.monotonic()
            if model in ('local_anchor_overview','local_bary','d3_barycenter'):result=study.geometry.interpolation(layouts[kind],nn,dd);key='bary'
            else:result,_=study.kernel.place(layouts[kind],nn,dd,labels,state['negative_candidates'],a,b,0.);key='attraction'
            expected=projections[kind]['queries_'+key][4096+which]
        end=time.monotonic();assert np.array_equal(result,expected) and np.array_equal(rz,rp['queries_global'][4096+which]);assert np.array_equal(labels,state['query_owner'][4096+which])
        return result,dict(rows=len(which),source_fetch_pca_normalization_seconds=loaded-tick,root_lookup_and_coordinate_seconds=root_done-loaded,route_and_local_lookup_seconds=lookup_done-root_done,local_placement_seconds=end-lookup_done,complete_request_seconds=end-tick,coordinate_payload_bytes=result.nbytes+rz.nbytes if kind!='root' else rz.nbytes)
    cold_model=models[-1];z,timing=request(cold_model,[0]);cold_ready=time.monotonic()-ENTRY_TIME;warm=[]
    for model in models:
        for count in (1,32,256,1024):
            obs=[]
            for repeat in range(3):
                z,t=request(model,np.arange(count));obs.append(t)
                if repeat:assert np.array_equal(z,prev)
                prev=z
            summary={k:dict(median=float(np.median([v[k] for v in obs])),minimum=min(v[k] for v in obs),maximum=max(v[k] for v in obs)) for k in obs[0] if k.endswith('_seconds')};warm.append(dict(model=model,rows=count,raw=obs,summary=summary))
        full=z
        for ix in (np.arange(31,-1,-1),np.array([0]),np.r_[32:64,0:32,0]):
            z,t=request(model,ix);assert np.array_equal(z,full[ix])
        # Re-open all serving arrays before another request; no refitting.
        state=np.load(checked(pre['state']));root=np.load(checked(read(checked(r['inputs'][ds]['global_fit']))['coordinates']))
        for kind in layouts:layouts[kind]=root if kind=='controls' else np.load(checked(read(out/f'fit-{kind}.json')['coordinates']))
        z,t=request(model,np.arange(32));assert np.array_equal(z,full[:32])
    assert rootsha==study.atlas.sha_bytes(root) and xsha==study.atlas.sha_bytes(x);assert hashes=={k:study.atlas.sha_bytes(v) for k,v in layouts.items()}
    immutable(out/'performance.json',dict(status='complete',scientific_status='complete' if len(models)==6 else 'partial',registration=bind(study.REG),dataset=ds,cold=dict(model=cold_model,module_entry_to_ready_first_point_seconds=cold_ready,request=timing),warm=warm,available_models=models,
        resident_support_bytes=x.nbytes,root_coordinate_bytes=root.nbytes,local_coordinate_bytes={k:v.nbytes for k,v in layouts.items() if k!='controls'},negative_roster_bytes=state['negative_candidates'].nbytes,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,host_before=before,host_after=Path('/proc/loadavg').read_text().strip(),source_pca_verified_rows=source.verified_rows,canonical_root_and_local_projection_exact=True,reverse_singleton_mixed_duplicate_reload_exact=True,
        scope='Fullsource/PCA,rootlookup,depth6routing,localanchorsearch andchosenplacement counted. Allsixprototype models resident for thismeasurement; minimalpermodelbundle bytes disclosed. Threeorderedwarmobservations notlatencytails/causalspeedup; coldonefirstmodel only. Encoder,staticmapneighborindex,render/networkexcluded. 16windowindexmeasurementsdo nottransfer to64.',elapsed_seconds=time.monotonic()-ENTRY_TIME,completed_utc=now()));source.close()

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
