"""Same frozen density roster, projected by support pair to keep CPU work moving."""
from .common import *
from .jobs import spec,enqueue
from . import sources,main_fits,density_cpu,density_truth,projections_v2,density_projections
import numpy as np
import sys,time,math

REG=ROOT/'registrations/U6-incremental-density-projection-v2.json'


def register():
    inputs=[__file__,sources.__file__,main_fits.__file__,density_cpu.__file__,density_truth.__file__,projections_v2.__file__,REPO/'basemap/pumap/parametric_umap/core.py',REPO/'basemap/pumap/parametric_umap/models/mlp.py']
    forecast={}
    for ds in ['openalex','monet']:
        full_path=ROOT/'data'/ds/'density-truth-v1/complete.json';full=read(full_path);cost_path=ROOT/'reports'/f'cpu-density-cost-{ds}-v1.json';cost=read(cost_path)
        roles=read(ROOT/'data'/ds/'roles.json');n=roles['records']['reference_serving']['rows'];cn=roles['records']['reference_clean']['rows']
        infer=n/cost['cpu_inference']['1024']['median_rows_per_second']+n/cost['cpu_inference']['2048']['median_rows_per_second']
        forecast[ds]=dict(source_scan=bind(full_path),calibration=bind(cost_path),source_read_seconds=full['source_read_seconds'],predicted_pair_inference_seconds=infer,per_pair_wall_bound_seconds=math.ceil(1.5*(full['source_read_seconds']+infer)+900),per_pair_disk_gib=2*n*2*4/GIB+.06,mapping_disk_gib=4*cn/GIB+.02)
    immutable(REG,dict(status='registered',experiment_id='UC-U6-incremental-density-projection-v2',created_utc=now(),campaign=bind(ROOT/'campaign.json'),sources=[bind(p) for p in inputs],inherited_scientific_roster=bind(density_projections.REG),forecasts=forecast,
        observation='At12.75elapsed hours both4M small/medium pairs were complete, while waiting for all1M fits kept the independent CPU density projection idle.',
        change='Project each completed support pair independently. Same four frozen models, checkpoint650874, role IDs, source bytes and CPU FP32 fixed4096 numerical path. The two passes duplicate source loading; this extra measured CPU cost is accepted to release evaluation earlier. No quality-based selection.',
        storage='Share one verified clean-to-serving mapping. Each model coordinate file has one writer. Merge immutable group receipts after both support groups complete.',
        limits='Unchanged36-hour boundary,864CPU-core hours,20GiB storage and60GiB free floors. Measured forecasts precede every job.'))
    for ds,f in forecast.items():
        j=spec('13b-density-map-'+ds,MODULE+'.density_projections_v2',['mapping',ds],threads=2,memory=4,seconds=600,disk=f['mapping_disk_gib'],outputs=[ROOT/'data'/ds/'density-mapping-v1.json'],card='U6',experiment='UC-U6-incremental-density-projection-v2',registration=REG,sources=inputs,category='preparation')
        j['disk_by_volume_gib']={'/data':j['disk_gib']};enqueue(j)
        for n in [4000000,1000000]:
            ar=ROOT/'registrations'/f'U6-projection-stage-{ds}-n{n}-v2.json';immutable(ar,dict(status='admitted_for_resource_checked_queue',created_utc=now(),parent=bind(REG),dataset=ds,training_n=n,forecast=f))
            j=spec(f'15b-density-project-{ds}-n{n}',MODULE+'.density_projections_v2',['run',ds,n],threads=8,memory=16,seconds=f['per_pair_wall_bound_seconds'],disk=f['per_pair_disk_gib'],outputs=[ROOT/'data'/ds/f'density-projections-v2-n{n}/complete.json'],card='U6',experiment='UC-U6-incremental-density-projection-v2',registration=ar,sources=inputs)
            j['disk_by_volume_gib']={'/data':j['disk_gib']}
            enqueue(j,[dict(path=str(ROOT/'data'/ds/'density-mapping-v1.json'),status='complete')]+[dict(path=str(SECONDARY/'fits'/main_fits.cell_id(ds,n,w)/'fit.json'),status='complete') for w in [1024,2048]])
        enqueue(spec('17-density-project-merge-'+ds,MODULE+'.density_projections_v2',['merge',ds],threads=1,memory=1,seconds=120,disk=.001,outputs=[ROOT/'data'/ds/'density-projections-v1/complete.json'],card='U6',experiment='UC-U6-incremental-density-projection-v2',registration=REG,sources=inputs),[dict(path=str(ROOT/'data'/ds/f'density-projections-v2-n{n}/complete.json'),status='complete') for n in [1000000,4000000]])


def mapping(ds):
    r=read(REG);source=sources.Source(ds);serving=source.role('reference_serving');clean=source.role('reference_clean');N=len(serving)
    rank=np.full(source.shape[0],np.iinfo(np.uint32).max,np.uint32);rank[serving.rows]=np.arange(N,dtype=np.uint32);positions=rank[clean.rows];assert np.all(positions<N)
    for begin in range(0,len(clean),1000000):assert np.array_equal(serving.ids[positions[begin:begin+1000000]],clean.ids[begin:begin+1000000])
    directory=SECONDARY/'density-projections'/ds;directory.mkdir(parents=True,exist_ok=True);path=directory/'clean-to-serving.u32.npy';assert not path.exists();np.save(path,positions)
    immutable(ROOT/'data'/ds/'density-mapping-v1.json',dict(status='complete',registration=bind(REG),roles=bind(source.role_path),clean_to_serving=bind(path),clean_subset_ids_verified=True,serving_rows=N,clean_rows=len(clean),completed_utc=now()))
    source.close()


def merge(ds):
    groups={};models={};inference={};load=elapsed=verified=0.
    for n in [1000000,4000000]:
        path=ROOT/'data'/ds/f'density-projections-v2-n{n}/complete.json';g=read(path);assert g['status']=='complete';groups[str(n)]=bind(path);models.update(g['models']);inference.update(g['inference_seconds']);load+=g['source_read_seconds'];elapsed+=g['elapsed_seconds'];verified+=g['source_pca_verified_rows']
    immutable(ROOT/'data'/ds/'density-projections-v1/complete.json',dict(status='complete',experiment_id='UC-U6-incremental-density-projection-v2',registration=bind(REG),groups=groups,dataset=ds,models=models,roles=g['roles'],evaluation=g['evaluation'],clean_to_serving=g['clean_to_serving'],clean_subset_ids_verified=True,serving_rows=g['serving_rows'],source_read_seconds=load,inference_seconds=inference,source_pca_verified_rows=int(verified),sum_stage_elapsed_seconds=elapsed,completed_utc=now()))


def run(ds,training_n):
    training_n=int(training_n)
    t=time.monotonic();r=read(REG)
    for b in r['sources']:checked(b)
    sys.path.insert(0,'/data/latent-basemap/parametric-umap06-site')
    import torch
    from threadpoolctl import threadpool_limits
    from basemap.pumap.parametric_umap.core import ParametricUMAP
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True)
    out=ROOT/'data'/ds/f'density-projections-v2-n{training_n}';out.mkdir(exist_ok=True)
    directory=SECONDARY/'density-projections'/ds;directory.mkdir(parents=True,exist_ok=True)
    er=read(ROOT/'data'/ds/'evaluation-v1/complete.json');q=np.load(checked(er['queries']))
    panel=read(ROOT/'data'/ds/'learning-panels-v2/complete.json');cal=np.load(checked(panel['panels']['calibration']['vectors']))
    models={};records={}
    with threadpool_limits(limits=8):
        for n in [training_n]:
            for w in [1024,2048]:
                key=f'n{n}-w{w}';fp=SECONDARY/'fits'/main_fits.cell_id(ds,n,w)/'fit.json';fit=read(fp)
                assert fit['status']=='complete' and fit['successful_updates']==650874
                b=fit['inference_models']['650874'];m=ParametricUMAP.load(str(checked(dict(path=b['path'],sha256=b['sha256']))),device='cpu');m.model.eval()
                a=projections_v2.forward(m,cal[:32]);rev=projections_v2.forward(m,cal[:32][::-1].copy())[::-1];assert np.array_equal(a,rev)
                models[key]=m;folder=directory/key;folder.mkdir(exist_ok=True);np.save(folder/'queries.npy',projections_v2.forward(m,q['vectors']))
                records[key]=dict(training_n=n,width=w,update=650874,dimension=2,model=b,fit=bind(fp),queries=bind(folder/'queries.npy'),
                    arithmetic='torch CPU FP32,4096-row fixed padded batches',calibration_reverse_parity_exact=True)
        source=sources.Source(ds);serving=source.role('reference_serving');clean=source.role('reference_clean');N=len(serving)
        mapping_report=read(ROOT/'data'/ds/'density-mapping-v1.json');mapping=checked(mapping_report['clean_to_serving'])
        assert mapping_report['clean_subset_ids_verified'] and mapping_report['serving_rows']==N
        order=np.argsort(serving.rows,kind='stable');arrays={key:np.lib.format.open_memmap(directory/key/'serving.npy',mode='w+',shape=(N,2),dtype=np.float32) for key in models}
        load_seconds=0.;inference_seconds={k:0. for k in models};digest=hashlib.sha256()
        for begin in range(0,N,20000):
            pos=order[begin:begin+20000];a=time.monotonic();x=serving[pos];load_seconds+=time.monotonic()-a
            digest.update(pos.tobytes());digest.update(x.tobytes())
            for key,m in models.items():
                a=time.monotonic();arrays[key][pos]=projections_v2.forward(m,x);inference_seconds[key]+=time.monotonic()-a
            if begin%1000000==0:write(out/'live.json',dict(status='running',source_rows_completed=begin+len(pos),total_source_rows=N,load_seconds=load_seconds,inference_seconds=inference_seconds,updated_utc=now()))
        for key,arr in arrays.items():arr.flush();records[key]['serving_coordinates']=bind(directory/key/'serving.npy')
    immutable(out/'complete.json',dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),admission=bind(ROOT/'registrations'/f'U6-projection-stage-{ds}-n{training_n}-v2.json'),dataset=ds,
        roles=bind(source.role_path),evaluation=bind(ROOT/'data'/ds/'evaluation-v1/complete.json'),models=records,clean_to_serving=bind(mapping),
        clean_subset_ids_verified=True,serving_rows=N,source_read_seconds=load_seconds,inference_seconds=inference_seconds,
        canonical_source_chunk_sha256=digest.hexdigest(),source_pca_verified_rows=source.verified_rows,elapsed_seconds=time.monotonic()-t,completed_utc=now()))
    source.close()


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
