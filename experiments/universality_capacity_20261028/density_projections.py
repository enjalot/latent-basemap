"""Outcome-independent CPU projection admission for four density corners."""
from .common import *
from .jobs import spec,enqueue
from . import sources,main_fits,density_cpu,density_truth,projections_v2
import numpy as np
import sys,time,math

REG=ROOT/'registrations/U6-four-corner-projection-v1.json'


def register():
    inputs=[__file__,sources.__file__,main_fits.__file__,density_cpu.__file__,density_truth.__file__,projections_v2.__file__,
        REPO/'basemap/pumap/parametric_umap/core.py',REPO/'basemap/pumap/parametric_umap/models/mlp.py']
    immutable(REG,dict(status='registered',experiment_id='UC-U6-four-corner-projection-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),sources=[bind(p) for p in inputs],
        model_roster=[dict(dataset=ds,training_n=n,width=w,update=650874,dimension=2,seed=42) for ds in ['openalex','monet'] for n in [1000000,4000000] for w in [1024,2048]],
        selection='Freeze the four completed-long-horizon small/medium corners in each space before any model density outcome. Width2048 prospectively replaces the unavailable4M/width4096 corner. No outcome-based model selection, no16D display or UMAP substitution.',
        arithmetic='CPU FP32 weights/input/output, fixed4096 padded inference batches, no autocast. Exact reverse-order parity on calibration32. All reference tiers use the same saved CPU coordinates. Primary GPU FP32 projections are a separate numerical contract; quantify overlap coordinate/quality differences.',
        reference_strategy='Project the largest serving population once per model; clean reference coordinates are an exactly verified indexed subset. Both reference orders and every prefix retain frozen stable IDs. No full source embedding cache.',
        forecast_rule='After the complete source-truth scan exists, set the projection wall bound to ceil(1.5 * (measured full-serving source-read seconds + 2*N/small_CPU_rows_per_second + 2*N/medium_CPU_rows_per_second) + 900). This uses calibration timings and source-scan cost only. Disk bound is4*N*2*4 +4*clean_N bytes plus0.12GiB. Scheduler must still admit this complete bound before35.5h, within CPU/disk/floor caps.',
        stopping='No smaller quality-selected roster or shortened population is silently substituted if admission fails. Preserve it as resource limited and forecast the next batch.',
        forecast_resources=dict(cpu_threads=8,host_gib=16)))
    for ds in ['openalex','monet']:
        enqueue(spec('13-density-projection-admission-'+ds,MODULE+'.density_projections',['admit',ds],threads=1,memory=1,seconds=120,disk=.001,
            outputs=[ROOT/'registrations'/f'U6-projection-admission-{ds}-v1.json'],card='U6',experiment='UC-U6-four-corner-projection-v1',registration=REG,sources=inputs,category='preparation'),
            [dict(path=str(ROOT/'data'/ds/'density-truth-v1/complete.json'),status='complete')])


def admit(ds):
    r=read(REG);full_path=ROOT/'data'/ds/'density-truth-v1/complete.json';full=read(full_path)
    cost_path=ROOT/'reports'/f'cpu-density-cost-{ds}-v1.json';cost=read(cost_path);roles=read(ROOT/'data'/ds/'roles.json')
    n=roles['records']['reference_serving']['rows'];cn=roles['records']['reference_clean']['rows']
    infer=2*n/cost['cpu_inference']['1024']['median_rows_per_second']+2*n/cost['cpu_inference']['2048']['median_rows_per_second']
    bound=math.ceil(1.5*(full['source_read_seconds']+infer)+900);disk=(4*n*2*4+4*cn)/GIB+.12
    ar=ROOT/'registrations'/f'U6-projection-admission-{ds}-v1.json'
    immutable(ar,dict(status='admitted_for_resource_checked_queue',created_utc=now(),parent=bind(REG),dataset=ds,source_scan=bind(full_path),calibration=bind(cost_path),
        measured_source_read_seconds=full['source_read_seconds'],predicted_inference_seconds=infer,wall_seconds_bound=bound,new_disk_gib_bound=disk,
        expected_information='Matched support/capacity density curves through the largest eligible clean and serving populations; fixed model roster and query identities.',
        resource_condition='Actual scheduler admission remains conditional on full bound, aggregate CPU/RAM, new storage and both free-space floors. No time extension.'))
    j=spec('15-density-project-'+ds,MODULE+'.density_projections',['run',ds],threads=8,memory=16,seconds=bound,disk=disk,
        outputs=[ROOT/'data'/ds/'density-projections-v1/complete.json'],card='U6',experiment='UC-U6-four-corner-projection-v1',registration=ar,sources=[b['path'] for b in r['sources']])
    j['disk_by_volume_gib']={'/data':disk}
    deps=[dict(path=str(SECONDARY/'fits'/main_fits.cell_id(ds,n,w)/'fit.json'),status='complete') for n in [1000000,4000000] for w in [1024,2048]]
    enqueue(j,deps)


def run(ds):
    t=time.monotonic();r=read(REG)
    for b in r['sources']:checked(b)
    sys.path.insert(0,'/data/latent-basemap/parametric-umap06-site')
    import torch
    from threadpoolctl import threadpool_limits
    from basemap.pumap.parametric_umap.core import ParametricUMAP
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True)
    out=ROOT/'data'/ds/'density-projections-v1';out.mkdir(exist_ok=True)
    directory=SECONDARY/'density-projections'/ds;directory.mkdir(parents=True,exist_ok=True)
    er=read(ROOT/'data'/ds/'evaluation-v1/complete.json');q=np.load(checked(er['queries']))
    panel=read(ROOT/'data'/ds/'learning-panels-v2/complete.json');cal=np.load(checked(panel['panels']['calibration']['vectors']))
    models={};records={}
    with threadpool_limits(limits=8):
        for n in [1000000,4000000]:
            for w in [1024,2048]:
                key=f'n{n}-w{w}';fp=SECONDARY/'fits'/main_fits.cell_id(ds,n,w)/'fit.json';fit=read(fp)
                assert fit['status']=='complete' and fit['successful_updates']==650874
                b=fit['inference_models']['650874'];m=ParametricUMAP.load(str(checked(dict(path=b['path'],sha256=b['sha256']))),device='cpu');m.model.eval()
                a=projections_v2.forward(m,cal[:32]);rev=projections_v2.forward(m,cal[:32][::-1].copy())[::-1];assert np.array_equal(a,rev)
                models[key]=m;folder=directory/key;folder.mkdir(exist_ok=True);np.save(folder/'queries.npy',projections_v2.forward(m,q['vectors']))
                records[key]=dict(training_n=n,width=w,update=650874,dimension=2,model=b,fit=bind(fp),queries=bind(folder/'queries.npy'),
                    arithmetic='torch CPU FP32,4096-row fixed padded batches',calibration_reverse_parity_exact=True)
        source=sources.Source(ds);serving=source.role('reference_serving');clean=source.role('reference_clean');N=len(serving)
        serving_rank=np.full(source.shape[0],np.iinfo(np.uint32).max,np.uint32);serving_rank[serving.rows]=np.arange(N,dtype=np.uint32)
        clean_positions=serving_rank[clean.rows];assert np.all(clean_positions<N)
        for begin in range(0,len(clean),1000000):assert np.array_equal(serving.ids[clean_positions[begin:begin+1000000]],clean.ids[begin:begin+1000000])
        mapping=directory/'clean-to-serving.u32.npy';np.save(mapping,clean_positions);del serving_rank,clean_positions
        order=np.argsort(serving.rows,kind='stable');arrays={key:np.lib.format.open_memmap(directory/key/'serving.npy',mode='w+',shape=(N,2),dtype=np.float32) for key in models}
        load_seconds=0.;inference_seconds={k:0. for k in models};digest=hashlib.sha256()
        for begin in range(0,N,20000):
            pos=order[begin:begin+20000];a=time.monotonic();x=serving[pos];load_seconds+=time.monotonic()-a
            digest.update(pos.tobytes());digest.update(x.tobytes())
            for key,m in models.items():
                a=time.monotonic();arrays[key][pos]=projections_v2.forward(m,x);inference_seconds[key]+=time.monotonic()-a
            if begin%1000000==0:write(out/'live.json',dict(status='running',source_rows_completed=begin+len(pos),total_source_rows=N,load_seconds=load_seconds,inference_seconds=inference_seconds,updated_utc=now()))
        for key,arr in arrays.items():arr.flush();records[key]['serving_coordinates']=bind(directory/key/'serving.npy')
    immutable(out/'complete.json',dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),admission=bind(ROOT/'registrations'/f'U6-projection-admission-{ds}-v1.json'),dataset=ds,
        roles=bind(source.role_path),evaluation=bind(ROOT/'data'/ds/'evaluation-v1/complete.json'),models=records,clean_to_serving=bind(mapping),
        clean_subset_ids_verified=True,serving_rows=N,source_read_seconds=load_seconds,inference_seconds=inference_seconds,
        canonical_source_chunk_sha256=digest.hexdigest(),source_pca_verified_rows=source.verified_rows,elapsed_seconds=time.monotonic()-t,completed_utc=now()))
    source.close()


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
