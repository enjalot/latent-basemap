"""Amortized source reads for the registered neural evaluation checkpoints."""
from .common import *
from .jobs import spec,enqueue
from . import sources,main_fits,evaluation_roles
import numpy as np
import sys,time

REG=ROOT/'registrations/U2-projection-v2.json'
BATCH=4096


def register():
    inputs=[__file__,sources.__file__,main_fits.__file__,evaluation_roles.__file__,
            REPO/'basemap/pumap/parametric_umap/core.py',REPO/'basemap/pumap/parametric_umap/models/mlp.py']
    immutable(REG,dict(status='registered',experiment_id='UC-U2-projection-v2',created_utc=now(),
        campaign=bind(ROOT/'campaign.json'),main_roster=bind(main_fits.REG),evaluation=bind(evaluation_roles.REG),repair='Before any projection job ran: implement the declared calibration-only parity/timing panel using its complete16384 vectors. Output filenames retain thev1 schema; scientific query/reference outputs and FP32 map arithmetic are unchanged.',
        sources=[bind(p) for p in inputs],
        selection='All Wshort, dose and Wlong inference exports from widths1024/2048 at A1M/A4M in both spaces. None is selected by quality. Conditional large-width exports require a separate cost admission.',
        arithmetic='FP32 weights/input/outputs, no autocast or TF32. Fixed 4096-row padded inference batches; padding rows discarded. First32 calibration vectors have bitwise reverse-order parity checked. Original source/PCA reader remains byte qualified.',
        roles='All registered query and alignment packs; first4M clean and serving reference rows. The1M references are exact prefixes of those same saved coordinates.',
        forecast=dict(openalex_job_gpu_stage_hours_bound=1,monet_job_gpu_stage_hours_bound=2,
            each_host_gib=16,each_new_disk_gib=.5),
        costs='Read/PCA normalization, inference and writing are timed separately. Resident weights and map-only latency/throughput exclude source embedding and retrieval/index/network/UI costs, which are not silently called zero. All time still charged to the GPU stage.'))
    for ds in ['openalex','monet']:
        for n in [1000000,4000000]:
            out=ROOT/'data'/ds/f'projections-n{n}-v1'
            j=spec(f'14b-project-{ds}-n{n}',MODULE+'.projections_v2',['run',ds,n],threads=4,memory=16,
                seconds=3600 if ds=='openalex' else 7200,gpu=True,disk=.5,outputs=[out/'complete.json'],
                card='U2',experiment='UC-U2-projection-v2',registration=REG,sources=inputs)
            j['disk_by_volume_gib']={'/data':.5}
            j['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'}
            deps=[dict(path=str(ROOT/'data'/ds/'evaluation-v1/complete.json'),status='complete')]
            deps += [dict(path=str(SECONDARY/'fits'/main_fits.cell_id(ds,n,w)/'fit.json'),status='complete') for w in [1024,2048]]
            enqueue(j,deps)


def forward(model,x):
    import torch
    out=np.empty((len(x),2),np.float32)
    with torch.inference_mode():
        padded=torch.zeros((BATCH,768),dtype=torch.float32,device=model.device)
        for begin in range(0,len(x),BATCH):
            m=min(BATCH,len(x)-begin);padded.zero_();padded[:m]=torch.as_tensor(x[begin:begin+m],device=model.device)
            out[begin:begin+m]=model.model(padded)[:m].cpu().numpy()
    assert np.isfinite(out).all()
    return out


def latency(model,x):
    import torch
    records={}
    with torch.inference_mode():
        for count in [1,256,4096]:
            a=torch.as_tensor(x[:count],device=model.device)
            for _ in range(10):model.model(a)
            torch.cuda.synchronize();times=[]
            for _ in range(50):
                t=time.perf_counter();model.model(a);torch.cuda.synchronize();times.append(time.perf_counter()-t)
            records[str(count)]=dict(batch=count,p50_seconds=float(np.quantile(times,.5)),p95_seconds=float(np.quantile(times,.95)),
                mean_rows_per_second=float(count/np.mean(times)),repetitions=50,scope='Warm FP32 model only, includes synchronization, excludes source preprocessing and transfer.')
    return records


def run(ds,n):
    from basemap.run_controller import require_active_lease
    require_active_lease();t=time.monotonic();n=int(n);r=read(REG)
    for b in r['sources']:checked(b)
    sys.path.insert(0,'/data/latent-basemap/parametric-umap06-site')
    import torch
    from basemap.pumap.parametric_umap.core import ParametricUMAP
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    out=ROOT/'data'/ds/f'projections-n{n}-v1';out.mkdir(exist_ok=True)
    coords=SECONDARY/'projections'/f'{ds}-n{n}-v1';coords.mkdir(parents=True,exist_ok=True)
    er=read(ROOT/'data'/ds/'evaluation-v1/complete.json');q=np.load(checked(er['queries']));models={};records={}
    panel=read(ROOT/'data'/ds/'learning-panels-v2/complete.json')
    cal_panel=np.load(checked(panel['panels']['calibration']['vectors']))
    for w in [1024,2048]:
        fp=SECONDARY/'fits'/main_fits.cell_id(ds,n,w)/'fit.json';fit=read(fp);assert fit['status']=='complete'
        for u,b in fit['inference_models'].items():
            key=f'w{w}-u{u}';m=ParametricUMAP.load(str(checked(dict(path=b['path'],sha256=b['sha256']))),device='cuda');m.model.eval()
            models[key]=m;folder=coords/key;folder.mkdir(exist_ok=True)
            a=forward(m,cal_panel[:32]);rev=forward(m,cal_panel[:32][::-1].copy())[::-1]
            assert np.array_equal(a,rev),'FP32 fixed-batch inference is not permutation invariant'
            np.save(folder/'queries.npy',forward(m,q['vectors']))
            records[key]=dict(width=w,update=int(u),fit=bind(fp),model=b,coordinates={'queries':bind(folder/'queries.npy')},
                inference_reverse_parity=True,inference_reverse_parity_role='calibration',latency=latency(m,cal_panel))
            for name,ab in er['alignment'].items():
                x=np.load(checked(ab))['vectors'];np.save(folder/(name+'.npy'),forward(m,x));records[key]['coordinates'][name]=bind(folder/(name+'.npy'))
    source=sources.Source(ds);timing={}
    for policy in ['clean','serving']:
        role=source.role('reference_'+policy,4000000);order=np.argsort(role.rows,kind='stable')
        arrays={key:np.lib.format.open_memmap(coords/key/f'reference-{policy}.npy',mode='w+',shape=(4000000,2),dtype=np.float32) for key in models}
        load_seconds=0.;inference_seconds={key:0. for key in models};start=time.monotonic()
        digest=hashlib.sha256()
        # Bound identities and numerical input chunks without a new embedding cache.
        for begin in range(0,len(role),20000):
            pos=order[begin:begin+20000];a=time.monotonic();x=role[pos];load_seconds+=time.monotonic()-a
            digest.update(np.asarray(pos,dtype=np.int64).tobytes());digest.update(x.tobytes())
            for key,m in models.items():
                a=time.monotonic();arrays[key][pos]=forward(m,x);inference_seconds[key]+=time.monotonic()-a
        for key,arr in arrays.items():
            arr.flush();records[key]['coordinates']['reference_'+policy]=bind(coords/key/f'reference-{policy}.npy')
        timing[policy]=dict(source_loading_seconds=load_seconds,model_inference_and_scatter_seconds=inference_seconds,
            elapsed_seconds=time.monotonic()-start,ordered_source_chunk_sha256=digest.hexdigest(),reference_rows=4000000)
        del arrays
    immutable(out/'complete.json',dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),dataset=ds,training_n=n,
        evaluation=bind(ROOT/'data'/ds/'evaluation-v1/complete.json'),models=records,reference_timing=timing,
        source_pca_verified_rows=source.verified_rows,elapsed_seconds=time.monotonic()-t,completed_utc=now()))
    source.close()


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
