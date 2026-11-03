"""Matched teacher/student requests with source, overview and route included."""
import time
ENTRY_TIME=time.monotonic()
from .common import *
from . import chart_projector as study
from experiments.universality_capacity_20261028 import sources
import numpy as np
import resource,sys


def run(ds):
    r=study.registry();out=study.directory(ds);inp=r['inputs'][ds];pre=read(checked(inp['support_prepare']));state=np.load(checked(pre['state']));source=sources.Source(ds);assert source.source_bindings==pre['source_bindings'] and bind(source.role_path)==r['source_roles'][ds];support=source.role('train_A_1000000',study.ROOT_SUPPORT);x=support.materialize();root_before=study.atlas.sha_bytes(x);models=study.load_models(ds);p=out/'projection.json'
    if not models or not p.exists():immutable(out/'performance.json',dict(status='complete',scientific_status='unresolved',registration=bind(study.REG),reason='No valid learned projection',completed_utc=now()));source.close();return
    student=np.load(checked(read(p)['arrays']));teacher={d:np.load(checked(read(checked(inp[f'teacher_projection_d{d}']))['arrays'])) for d in models};layouts={d:np.load(checked(read(checked(inp[f'teacher_fit_d{d}']))['coordinates'])) for d in models};root=state['root_training'][:study.ROOT_SUPPORT];rp=np.load(checked(read(checked(inp['root_projection']))['arrays']));q,pos,_=study.atlas.query_pack(ds,study.atlas.registry());pos=pos[4096:];ids,rows=q['ids'][pos],q['source_rows'][pos];host=dict(loadavg=Path('/proc/loadavg').read_text().strip(),affinity=sorted(os.sched_getaffinity(0)))
    def request(d,kind,which):
        which=np.asarray(which,np.int64);tick=time.monotonic();v=sources.Role(source,'H21_calibration_arrivals',rows[which],ids[which]).materialize();loaded=time.monotonic();assert np.array_equal(v,q['vectors'][pos[which]]);nn,dd=study.fast.nearest(v,x[:study.ROOT_SUPPORT],ids[which],support.ids[:study.ROOT_SUPPORT]);rz=study.geometry.interpolation(root,nn,dd);rootdone=time.monotonic();owner=study.spatial.route(rz,state,4)-16;route=time.monotonic()
        if kind=='student':m,mean,scale=models[d];z=study.predict(m,v,owner,mean,scale);expected=student[f'queries_d{d}'][4096+which]
        else:
            nn,dd=study.base.local_search(x[:study.SMALL],v,support.ids[:study.SMALL],ids[which],state['training_owner'][:study.SMALL],owner);z,_=study.kernel.place(layouts[d],nn,dd,owner,state['negative_candidates'],r['kernel']['a'],r['kernel']['b'],0.);expected=teacher[d]['queries_dense'][4096+which]
        end=time.monotonic();assert np.array_equal(z,expected) and np.array_equal(rz,rp['queries_global'][4096+which]) and np.array_equal(owner,rp['query_owner'][4096+which])
        return z,dict(rows=len(which),source_fetch_pca_normalization_seconds=loaded-tick,root_lookup_and_coordinate_seconds=rootdone-loaded,routing_seconds=route-rootdone,local_prediction_or_insertion_seconds=end-route,complete_request_seconds=end-tick,coordinate_payload_bytes=z.nbytes+rz.nbytes)
    dim=max(models);z,cold=request(dim,'student',[0]);ready=time.monotonic()-ENTRY_TIME
    # The learned serving path needs only the original65k root support. Load
    # the dense teacher support after the cold student request for matched costs.
    support=source.role('train_A_1000000',study.SMALL);x=support.materialize();assert study.atlas.sha_bytes(x)==pre['support_sha256'] and study.atlas.sha_bytes(x[:study.ROOT_SUPPORT])==root_before;warm=[]
    for d in models:
        for count in (1,32,256,1024):
            observations={'teacher':[],'student':[]};saved={}
            for repeat in range(3):
                for kind in (('teacher','student') if repeat%2==0 else ('student','teacher')):
                    z,t=request(d,kind,np.arange(count));observations[kind].append(t)
                    if repeat:assert np.array_equal(z,saved[kind])
                    saved[kind]=z
            for kind,obs in observations.items():warm.append(dict(dimension=d,model=kind,rows=count,raw=obs,summary={k:dict(median=float(np.median([v[k] for v in obs])),minimum=min(v[k] for v in obs),maximum=max(v[k] for v in obs)) for k in obs[0] if k.endswith('_seconds')}))
        for kind in ('teacher','student'):
            full,_=request(d,kind,np.arange(1024))
            for ix in (np.arange(31,-1,-1),np.array([0]),np.r_[32:64,0:32,0]):z,t=request(d,kind,ix);assert np.array_equal(z,full[ix])
        models=study.load_models(ds);z,t=request(d,'student',np.arange(32));assert np.array_equal(z,student[f'queries_d{d}'][4096:4128])
    immutable(out/'performance.json',dict(status='complete',scientific_status='complete' if len(models)==2 else 'partial',registration=bind(study.REG),dataset=ds,cold=dict(model=f'student_d{dim}',module_entry_to_ready_first_point_seconds=ready,request=cold),warm=warm,
        minimal_common_root_source_bytes=x[:study.ROOT_SUPPORT].nbytes,teacher_additional_source_support_bytes=x[study.ROOT_SUPPORT:].nbytes,minimal_root_coordinate_bytes=root.nbytes,teacher_local_coordinate_bytes={f'd{d}':z.nbytes for d,z in layouts.items()},student_parameter_bytes={f'd{d}':sum(p.numel()*p.element_size() for p in v[0].parameters()) for d,v in models.items()},student_extra_training_source_rows_resident=0,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,host_before=host,host_after=Path('/proc/loadavg').read_text().strip(),exact_old_teacher_and_new_student_coordinates=True,reverse_singleton_mixed_duplicate_student_reload_exact=True,source_pca_verified_rows=source.verified_rows,
        scope='Complete source/PCA, frozen65koverview lookup, routing and local teacher/student operation counted. Originalsource index stillneededforroot. Coldstudent loads only65kroot source support;262kteachersource support loadedafterfirststudent. Warmprototypeholds bothteacher/studentbundles; minimalrequiredbytes separate. Threealternatingordered observations are descriptive, notcontrolledlatencytails; coldone firststudent only. Encoder/staticcoordinateindex/render/networkexcluded.',elapsed_seconds=time.monotonic()-ENTRY_TIME,completed_utc=now()));source.close()

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
