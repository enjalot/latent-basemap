"""Native16D projection on the same primary one-million reference panel."""
from .common import *
from .jobs import spec,enqueue
from . import sources,dimension_fits,evaluation_roles
import numpy as np
import sys,time

REG=ROOT/'registrations/U4-projection-v2.json'
BATCH=4096


def register():
    inputs=[__file__,sources.__file__,dimension_fits.__file__,evaluation_roles.__file__,REPO/'basemap/pumap/parametric_umap/core.py',REPO/'basemap/pumap/parametric_umap/models/mlp.py']
    immutable(REG,dict(status='registered',experiment_id='UC-U4-projection-v2',created_utc=now(),campaign=bind(ROOT/'campaign.json'),main_roster=bind(dimension_fits.REG),evaluation=bind(evaluation_roles.REG),repair='Before any projection job ran: implement the declared calibration-only parity/timing panel using its complete16384 vectors. Output filenames retain thev1 schema; scientific query/reference outputs and FP32 map arithmetic are unchanged.',sources=[bind(p) for p in inputs],
        selection='Both preregistered A4M/width1024/native16D fits, Wshort/dose/Wlong checkpoints, all frozen queries/alignment records and the exact clean1M reference prefix. No quality-based selection.',
        arithmetic='FP32 native16D coordinates, no display projection. Fixed4096 padded batch and strict reverse-order parity, as the2D projection contract.',
        forecast=dict(each_gpu_stage_hours_bound=1,each_host_gib=16,each_disk_gib=.3),
        scope='Native16D retrieval and model-only warm latency; no2D usability or full-corpus16D capacity claim.'))
    for ds in ['openalex','monet']:
        name=f'{ds}-A4000000-w1024-d16-s42'
        j=spec('14b-d16-project-'+ds,MODULE+'.dimension_projections_v2',['run',ds,4000000],threads=4,memory=16,seconds=3600,gpu=True,disk=.3,
            outputs=[ROOT/'data'/ds/'dimension-projections-v1/complete.json'],card='U4',experiment='UC-U4-projection-v2',registration=REG,sources=inputs)
        j['disk_by_volume_gib']={'/data':.3};j['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'}
        enqueue(j,[dict(path=str(SECONDARY/'fits'/name/'fit.json'),status='complete'),dict(path=str(ROOT/'data'/ds/'evaluation-v1/complete.json'),status='complete')])


def forward(model,x):
    import torch
    out=np.empty((len(x),int(model.n_components)),np.float32)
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
    out=ROOT/'data'/ds/'dimension-projections-v1';out.mkdir(exist_ok=True)
    coords=SECONDARY/'projections'/f'{ds}-d16-v1';coords.mkdir(parents=True,exist_ok=True)
    er=read(ROOT/'data'/ds/'evaluation-v1/complete.json');q=np.load(checked(er['queries']));models={};records={}
    panel=read(ROOT/'data'/ds/'learning-panels-v2/complete.json')
    cal_panel=np.load(checked(panel['panels']['calibration']['vectors']))
    for w in [1024]:
        fp=SECONDARY/'fits'/f'{ds}-A4000000-w1024-d16-s42'/'fit.json';fit=read(fp);assert fit['status']=='complete'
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
    for policy in ['clean']:
        role=source.role('reference_'+policy,1000000);order=np.argsort(role.rows,kind='stable')
        arrays={key:np.lib.format.open_memmap(coords/key/f'reference-{policy}.npy',mode='w+',shape=(1000000,16),dtype=np.float32) for key in models}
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
            elapsed_seconds=time.monotonic()-start,ordered_source_chunk_sha256=digest.hexdigest(),reference_rows=1000000)
        del arrays
    immutable(out/'complete.json',dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),dataset=ds,training_n=n,
        evaluation=bind(ROOT/'data'/ds/'evaluation-v1/complete.json'),models=records,reference_timing=timing,
        source_pca_verified_rows=source.verified_rows,elapsed_seconds=time.monotonic()-t,completed_utc=now()))
    source.close()


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
