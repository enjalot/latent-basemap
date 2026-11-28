"""H47 per-view source-to-coordinate request measurements."""
import time
ENTRY_TIME=time.monotonic()
from .common import *
from . import tapered_root_pipeline as study
from experiments.universality_capacity_20261028 import sources
import numpy as np
import resource
import sys


def run(ds):
    out=study.directory(ds)
    if not (out/'projection.json').exists():
        immutable(out/'performance.json',dict(status='complete',scientific_status='unresolved',registration=bind(study.REG),reason='No valid bounded projection',completed_utc=now()));return
    r,inp,pre,states,role,source,support,x,layouts,old,oldroot=study.load(ds)
    new=np.load(checked(read(out/'projection.json')['arrays']));q,pos,_=study.PARENT.atlas.query_pack(ds,study.PARENT.atlas.registry());pos=pos[4096:]
    ids,rows=q['ids'][pos],q['source_rows'][pos]
    requests={n:study.make_request(r,states,support,x,layouts,(n,)) for n in study.WINDOWS}
    def request(n,taper,which):
        which=np.asarray(which,np.int64);tick=time.monotonic()
        v=sources.Role(source,'H47_calibration_arrivals',rows[which],ids[which]).materialize();loaded=time.monotonic();assert np.array_equal(v,q['vectors'][pos[which]])
        z,t=requests[n](v,ids[which],taper);end=time.monotonic()
        expected_root=new['queries_root'][4096+which] if taper else oldroot['queries_global'][4096+which]
        expected_local=new[f'queries_local_{n}'][4096+which] if taper else old[n]['queries_dense'][4096+which]
        assert np.array_equal(z['root'],expected_root) and np.array_equal(z[f'local_{n}'],expected_local)
        return z,dict(t,rows=len(which),source_fetch_pca_normalization_seconds=loaded-tick,complete_request_seconds=end-tick)
    _,cold=request(16,True,[0]);ready=time.monotonic()-ENTRY_TIME;records=[]
    for n in study.WINDOWS:
        for count in (1,32,256,1024):
            obs={False:[],True:[]}
            for repeat in range(3):
                for taper in ((False,True) if repeat%2==0 else (True,False)):
                    z,t=request(n,taper,np.arange(count));obs[taper].append(t)
            for taper,values in obs.items():
                records.append(dict(windows=n,taper=taper,rows=count,raw=values,summary={k:dict(median=float(np.median([v[k] for v in values])),minimum=min(v[k] for v in values),maximum=max(v[k] for v in values)) for k in values[0] if k.endswith('_seconds')}))
        for taper in (False,True):
            full,_=request(n,taper,np.arange(64))
            for ix in (np.arange(63,-1,-1),np.array([0]),np.r_[32:64,0:32,0]):
                value,_=request(n,taper,ix)
                for k in value:assert np.array_equal(value[k],full[k][ix]),k
    immutable(out/'performance.json',dict(status='complete',scientific_status='complete',registration=bind(study.REG),dataset=ds,
        cold=dict(windows=16,taper=True,module_entry_to_first_point_seconds=ready,request=cold,prototype='Both teacher layouts and routers resident during setup'),warm=records,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,source_support_bytes=x.nbytes,
        coordinate_bytes_per_view={str(n):layouts[n].nbytes for n in study.WINDOWS},source_pca_verified_rows=source.verified_rows,
        scope='Per-view whole source/PCA, fixed65k root lookup/interpolation, routing and one native3D insertion. Three alternating observations on a shared host, not production latency tails or a causal speed ratio. Encoder/index/render/network excluded.',
        all_original_and_new_coordinate_identities_exact=True,singleton_reverse_duplicate_exact=True,elapsed_seconds=time.monotonic()-ENTRY_TIME,completed_utc=now()));source.close()


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
