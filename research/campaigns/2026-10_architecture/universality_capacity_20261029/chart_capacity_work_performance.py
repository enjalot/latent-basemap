"""Complete native3D request costs for capacity/work cells and fixed controls."""
import time
ENTRY_TIME=time.monotonic()
from .common import *
from . import chart_capacity_work as study
from experiments.universality_capacity_20261028 import sources
import numpy as np
import resource,sys


def run(ds):
    r=study.registry();out=study.directory(ds);parent=study.parent;inp=r['inputs'][ds];valid=[c for c in study.CELLS if (study.cell_dir(ds,c)/'projection.json').exists()]
    if not valid:immutable(out/'performance.json',dict(status='complete',scientific_status='unresolved',registration=bind(study.REG),reason='No valid newcellprojection',completed_utc=now()));return
    models={'small_short':study.load_model(checked(r['baseline_fits'][ds]))};models.update({c:study.load_model(study.cell_dir(ds,c)/'fit-d3.json') for c in valid});pre=read(checked(inp['support_prepare']));state=np.load(checked(pre['state']));source=sources.Source(ds);assert source.source_bindings==pre['source_bindings'] and bind(source.role_path)==r['source_roles'][ds];support=source.role('train_A_1000000',parent.ROOT_SUPPORT);x=support.materialize();before=parent.atlas.sha_bytes(x);root=state['root_training'][:parent.ROOT_SUPPORT];rp=np.load(checked(read(checked(inp['root_projection']))['arrays']));teacher=np.load(checked(read(checked(inp['teacher_projection_d3']))['arrays']));layout=np.load(checked(read(checked(inp['teacher_fit_d3']))['coordinates']));baseline=np.load(checked(read(checked(r['baseline_projections'][ds]))['arrays']));expected={'teacher':teacher['queries_dense'],'small_short':baseline['queries_d3']};expected.update({c:np.load(checked(read(study.cell_dir(ds,c)/'projection.json')['arrays']))['queries_d3'] for c in valid});q,pos,_=parent.atlas.query_pack(ds,parent.atlas.registry());pos=pos[4096:];ids,rows=q['ids'][pos],q['source_rows'][pos];host=dict(loadavg=Path('/proc/loadavg').read_text().strip(),affinity=sorted(os.sched_getaffinity(0)))
    def request(kind,which):
        which=np.asarray(which,np.int64);tick=time.monotonic();v=sources.Role(source,'H23_calibration_arrivals',rows[which],ids[which]).materialize();loaded=time.monotonic();assert np.array_equal(v,q['vectors'][pos[which]]);nn,dd=parent.fast.nearest(v,x[:parent.ROOT_SUPPORT],ids[which],support.ids[:parent.ROOT_SUPPORT]);rz=parent.geometry.interpolation(root,nn,dd);rootdone=time.monotonic();owner=parent.spatial.route(rz,state,4)-16;route=time.monotonic()
        if kind=='teacher':nn,dd=parent.base.local_search(x,v,support.ids,ids[which],state['training_owner'],owner);z,_=parent.kernel.place(layout,nn,dd,owner,state['negative_candidates'],r['kernel']['a'],r['kernel']['b'],0.)
        else:m,mean,scale=models[kind];z=parent.predict(m,v,owner,mean,scale)
        end=time.monotonic();assert np.array_equal(z,expected[kind][4096+which]) and np.array_equal(rz,rp['queries_global'][4096+which]) and np.array_equal(owner,rp['query_owner'][4096+which])
        return z,dict(rows=len(which),source_fetch_pca_normalization_seconds=loaded-tick,root_lookup_and_coordinate_seconds=rootdone-loaded,routing_seconds=route-rootdone,local_prediction_or_insertion_seconds=end-route,complete_request_seconds=end-tick,coordinate_payload_bytes=z.nbytes+rz.nbytes)
    cold_cell='wide_short' if 'wide_short' in valid else 'small_long';z,cold=request(cold_cell,[0]);ready=time.monotonic()-ENTRY_TIME;support=source.role('train_A_1000000',parent.SMALL);x=support.materialize();assert parent.atlas.sha_bytes(x)==pre['support_sha256'] and parent.atlas.sha_bytes(x[:parent.ROOT_SUPPORT])==before;roster=['teacher','small_short',*valid];warm=[]
    for count in (1,32,256,1024):
        observations={c:[] for c in roster};saved={}
        for repeat in range(3):
            for cell in (roster if repeat%2==0 else roster[::-1]):
                z,t=request(cell,np.arange(count));observations[cell].append(t)
                if repeat:assert np.array_equal(z,saved[cell])
                saved[cell]=z
        for cell,obs in observations.items():warm.append(dict(cell=cell,rows=count,raw=obs,summary={k:dict(median=float(np.median([v[k] for v in obs])),minimum=min(v[k] for v in obs),maximum=max(v[k] for v in obs)) for k in obs[0] if k.endswith('_seconds')}))
    for cell in roster:
        full,_=request(cell,np.arange(1024))
        for ix in (np.arange(31,-1,-1),np.array([0]),np.r_[32:64,0:32,0]):z,t=request(cell,ix);assert np.array_equal(z,full[ix])
        if cell in valid:models[cell]=study.load_model(study.cell_dir(ds,cell)/'fit-d3.json');z,t=request(cell,np.arange(32));assert np.array_equal(z,expected[cell][4096:4128])
    immutable(out/'performance.json',dict(status='complete',scientific_status='complete' if len(valid)==2 else 'partial',registration=bind(study.REG),dataset=ds,cold=dict(cell=cold_cell,module_entry_to_ready_first_point_seconds=ready,request=cold),warm=warm,minimal_common_root_source_bytes=x[:parent.ROOT_SUPPORT].nbytes,teacher_additional_source_support_bytes=x[parent.ROOT_SUPPORT:].nbytes,minimal_root_coordinate_bytes=root.nbytes,teacher_local_coordinate_bytes=layout.nbytes,student_parameter_bytes={c:sum(p.numel()*p.element_size() for p in m.parameters()) for c,(m,mean,scale) in models.items()},peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,host_before=host,host_after=Path('/proc/loadavg').read_text().strip(),source_pca_verified_rows=source.verified_rows,all_production_coordinate_identities_exact=True,reverse_singleton_duplicate_reload_exact=True,
        scope='Native3D source/PCA+unchanged65krootlookup+routing+localoperation. Coldwide-shortfirst ifavailable else small-long, chosenbyvaliditynotquality; prototype holdsallmodelweights butonlyroot sourcebeforefirstrequest. Teacher262ksupport loadedaftercold. Warmroster teacher,oldsmallshort,newcells withalternatingorder,threeobservations perbatch; not latencytail/causalclaims. Minimalbytes distinctfromprototypeRAM. Encoder/staticcoordinateindex/render/networkexcluded.',elapsed_seconds=time.monotonic()-ENTRY_TIME,completed_utc=now()));source.close()


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
