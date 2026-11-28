"""Whole source-to-coordinate cost for the three fixed insertion functions."""
import time
ENTRY_TIME=time.monotonic()
from .common import *
from . import local_affine_v2 as study
from experiments.universality_capacity_20261028 import sources
import numpy as np
import resource,sys


def run(ds):
    r=study.registry();out=study.directory(ds)
    if not (out/'small-projection.json').exists():study.unresolved(out,'performance.json','No valid1Mmapping after bounded qualification');return
    r,inp,out,pre,state,role,rp,cohort,q,pos,source,support,x,layout=study.context(ds,True)
    fn=study.LocalAffineMap(x,layout);local=study.teacher;pos=pos[4096:];ids,rows=q['ids'][pos],q['source_rows'][pos]
    a=np.load(checked(read(out/'small-projection.json')['arrays']));old=np.load(checked(inp['teacher_arrays']))
    root=state['root_training'][:65536];host=Path('/proc/loadavg').read_text().strip()
    def request(model,which):
        ix=np.asarray(which,np.int64);start=time.monotonic()
        v=sources.Role(source,'H31_calibration_arrivals',rows[ix],ids[ix]).materialize();loaded=time.monotonic()
        assert np.array_equal(v,q['vectors'][pos[ix]])
        nn,dd=local.fast.nearest(v,x[:65536],ids[ix],support.ids[:65536]);rz=local.geometry.interpolation(root,nn,dd)
        rooted=time.monotonic();owner=local.spatial.route(rz,state,4)-16
        nn,dd=local.base.local_search(x,v,support.ids,ids[ix],state['training_owner'],owner);looked=time.monotonic()
        if model=='teacher':z=local.kernel.place(layout,nn,dd,owner,state['negative_candidates'],r['kernel']['a'],r['kernel']['b'],0.)[0]
        elif model=='bary':z=local.geometry.interpolation(layout,nn,dd)
        else:z=fn(v,nn,dd)[0]['affine']
        end=time.monotonic();expected=old['queries_dense'][4096+ix] if model=='teacher' else a['queries_'+model][4096+ix]
        assert np.array_equal(z,expected) and np.array_equal(rz,rp['queries_global'][4096+ix]) and np.array_equal(owner,rp['query_owner'][4096+ix])
        return z,dict(source_fetch_pca_seconds=loaded-start,root_lookup_seconds=rooted-loaded,route_local_lookup_seconds=looked-rooted,
            local_operation_seconds=end-looked,complete_request_seconds=end-start)
    z,cold=request('affine',[0]);ready=time.monotonic()-ENTRY_TIME;warm=[]
    for count in (1,32,256,1024):
        observations={k:[] for k in ('teacher','bary','affine')}
        for repeat in range(3):
            for model in ('teacher','bary','affine'):
                _,v=request(model,np.arange(count));observations[model].append(v)
        for model,obs in observations.items():
            warm.append(dict(model=model,rows=count,raw=obs,
                summary={k:dict(median=float(np.median([v[k] for v in obs])),minimum=min(v[k] for v in obs),maximum=max(v[k] for v in obs)) for k in obs[0]}))
    for model in ('teacher','bary','affine'):
        for ix in (np.arange(31,-1,-1),np.array([0]),np.r_[32:64,0:32,0]):request(model,ix)
    checked(inp['coordinates']);checked(pre['state'])
    immutable(out/'performance.json',dict(status='complete',scientific_status='complete',registration=bind(study.REG),dataset=ds,
        cold=dict(model='affine',module_entry_to_ready_first_point_seconds=ready,request=cold),warm=warm,
        source_support_cpu_bytes=x.nbytes,affine_resident_gpu_source_bytes=fn.x.numel()*fn.x.element_size(),
        native_chart_bytes=layout.nbytes,overview_bytes=root.nbytes,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        host_before=host,host_after=Path('/proc/loadavg').read_text().strip(),source_pca_verified_rows=source.verified_rows,
        scope='Source/PCA, old65koverview lookup, routing,15anchor search and local operation included; affine diagnostic implementation also computes bary control and solver diagnostics, so its timing is an unoptimized upper-bound implementation cost. Three ordered alternating observations, not latency tails or causal speedups. Encoder/staticcoordinate index/render/network excluded.',
        elapsed_seconds=time.monotonic()-ENTRY_TIME,completed_utc=now()));source.close()


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
