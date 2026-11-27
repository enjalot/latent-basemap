"""U0 cost-only full-batch calibration on already exposed training supports."""
from .common import *
from .jobs import spec,enqueue
import sys,time,gc
import numpy as np

REG=ROOT/'registrations/U0-width-cost-v1.json'
WIDTHS={1024:3545346,2048:12595714,4096:47211522}


def register():
    matrix=read(SCALE48/'reports/benchmark-matrix-initial-v1.json')['conditions'];records={}
    for ds in ['openalex-denseon','monet-dino-pca768']:
        row=next(v for v in matrix if v['dataset']==ds)
        path=RANK/'specs/oa-2000000-N2-common-v3.json' if ds=='openalex-denseon' else Path(row['baseline2m_spec']['path'])
        s=read(path);records[ds]=dict(spec=bind(path),manifest=bind(s['role_manifest_path']),edges_receipt=bind(s['edges_receipt_path']))
    from experiments.scale_explained_20261026 import dose_fit,rank_sampling_core
    from experiments.openalex_scale48_20261024 import public_source
    sources=[__file__,dose_fit.__file__,rank_sampling_core.__file__,public_source.__file__,REPO/'basemap/pumap/parametric_umap/core.py',REPO/'basemap/pumap/parametric_umap/models/mlp.py']
    immutable(REG,dict(status='registered',experiment_id='UC-U0-width-cost-v1',campaign=bind(ROOT/'campaign.json'),source=bind(__file__),created_utc=now(),
        question='What memory, effective batch behavior and wall cost do the three plan widths require on actual2M supports in each core space?',
        inputs=records,width_expected_parameters={str(k):v for k,v in WIDTHS.items()},successful_updates=2048,
        construction='Use inherited public2Mtraining roles and graphs, unchanged champion full batch16384/1638positives, AMP path, cosine2048 for timing only. Fixed widths, no quality outcomes, no tuning. These cost probes are not scientific main fits or convergence evidence.',
        forecast='Six serialGPUstages, <=1800seconds each,3GPUh worst case,16GiBhost and3GiBscratch each. Delete only each own calibration checkpoint after SHA/size retained; it has no scientific endpoint role.',
        extrapolation='Forecast650874updates from warm fit throughput plus separately measured full-support refresh/projection/setup costs, with safety factor and uncertainty. Calibration will not replace learning curves.',
        stopping='Parameter/batch/pipeline mismatch, nonfinite weights or memory failure stops that width admission; retain failure cost. Do not silently shrink the batch.'))
    for ds in records:
        for width in WIDTHS:
            out=ROOT/'reports'/f'cost-{ds}-w{width}-v1.json'
            j=spec(f'01-cost-{ds}-w{width}-v1',MODULE+'.calibration',['run',ds,width],threads=4,memory=20,seconds=1800,gpu=True,disk=3,
                outputs=[out],card='U0',experiment='UC-U0-width-cost-v1',registration=REG,sources=sources,category='preparation')
            j['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'}
            enqueue(j)


def run(ds,width):
    width=int(width);started=time.monotonic();r=read(REG);checked(r['source']);s=read(checked(r['inputs'][ds]['spec']))
    from basemap.run_controller import require_active_lease
    require_active_lease();sys.path.insert(0,s['umap_vendor_site'])
    import torch
    from experiments.scale_explained_20261026 import dose_fit,rank_sampling_core
    from experiments.openalex_scale48_20261024.public_source import Source,ReferenceView
    from basemap.pumap.parametric_umap.models.mlp import ResidualBottleneckMLP
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(.90);torch.cuda.reset_peak_memory_stats()
    prototype=ResidualBottleneckMLP(768,width,2,num_layers=3,neck_fraction=.75)
    params=sum(p.numel() for p in prototype.parameters());assert params==WIDTHS[width];del prototype
    source=Source(ds);x=ReferenceView(source,'train_2m',2000000)
    er=read(checked(r['inputs'][ds]['edges_receipt']));edge=checked(dict(path=s['edges_path'],sha256=er['edges']['sha256']))
    recipe=dose_fit.controlled_config(2000000,er['edge_count'],2,768,target_updates=2048)
    assert recipe['runtime_positive_rows_per_update']==1638
    kwargs=dict(recipe['kwargs'],hidden_dim=width,gpu_resident_data=True,gpu_resident_vram_budget_gb=26)
    policy=dict(clock='successful_updates',refresh_period=1024,rank_seed_base=271028,
                repulsion_scale=.5**.75,checkpoint_period=2048)
    identity=dict(registration=bind(REG),dataset=ds,width=width,scope='cost_only')
    Base=rank_sampling_core.factory(policy,identity)
    class Timed(Base):
        def _controlled_refresh(self,loader,successful):
            a=time.monotonic();result=super()._controlled_refresh(loader,successful);torch.cuda.synchronize()
            self.refresh_times=getattr(self,'refresh_times',[])+[dict(successful_updates=successful,seconds=time.monotonic()-a)]
            return result
    folder=ROOT/'data'/'calibration'/f'{ds}-w{width}';folder.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    model=Timed(**kwargs);fit_started=time.monotonic()
    model.fit(x,precomputed_edges_path=str(edge),random_state=42,checkpoint_every_epochs=0,checkpoint_dir=str(folder),verbose=False)
    torch.cuda.synchronize();fit_seconds=time.monotonic()-fit_started
    stats=model._train_stats;assert stats['positive_lr_optimizer_steps']==2048 and model._fast_device_path
    assert sum(p.numel() for p in model.model.parameters())==params
    assert all(torch.isfinite(p).all() for p in model.model.parameters())
    result=dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),dataset=ds,width=width,
        parameter_count=params,weight_bytes_fp32=params*4,recipe=recipe,constructor=kwargs,
        train_rows=2000000,successful_updates=2048,training_stats=stats,fit_seconds=fit_seconds,
        refresh_times=model.refresh_times,init_state_sha256=model.init_state_sha256,
        torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        exposed_training_only=True,scientific_quality_outcomes=False,elapsed_seconds=time.monotonic()-started,completed_utc=now())
    result['retired_own_calibration_checkpoints']=[dict(**bind(p),bytes=p.stat().st_size,reason='Cost-only scratch; no scientific endpoint or resume obligation after complete calibration.') for p in folder.glob('ckpt-step*.pt')]
    out=ROOT/'reports'/f'cost-{ds}-w{width}-v1.json';immutable(out,result)
    for b in result['retired_own_calibration_checkpoints']:checked(dict(path=b['path'],sha256=b['sha256'])).unlink()
    source.close();print(json.dumps(dict(dataset=ds,width=width,fit_seconds=fit_seconds,parameters=params,train_stats=stats)),flush=True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
