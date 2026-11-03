"""Full-working-set timing only; scratch trajectories cannot become controls."""
from .durable_common import *
from . import sources
from experiments.universality_capacity_20261028 import observed_training
import numpy as np
import sys,time,gc,gzip,shutil,resource

REG=ROOT/'registrations/phase-a-cost-fit-v1.json'


def run(ds,width):
    width=int(width);assert ds in ['openalex','monet'] and width in [1024,2048]
    r=read(REG)
    for binding in r['sources']:checked(binding)
    from basemap.run_controller import require_active_lease
    require_active_lease();began=time.monotonic()
    sys.path.insert(0,'/data/latent-basemap/parametric-umap06-site')
    import torch
    from experiments.scale_explained_20261026.dose_fit import controlled_config,model_state_sha
    from experiments.universality_capacity_20261028.projections_v2 import forward,latency
    from basemap.pumap.parametric_umap.core import ParametricUMAP
    from threadpoolctl import threadpool_info
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(26*GIB/torch.cuda.get_device_properties(0).total_memory);torch.cuda.reset_peak_memory_stats()
    out=ROOT/'phase-a/cost-fits'/f'{ds}-w{width}-v1';mkdir_durable(out)
    source=sources.Source(ds);role=source.role('train_A_2000000');assert len(role)==2000000
    fr=read(ROOT/'phase-a/graphs'/f'{ds}-A-2000000-v1/fuzzy.json');gr=read(checked(fr['graph']))
    assert fr['status']==gr['status']=='complete'
    q=time.monotonic();x=role.materialize();load_seconds=time.monotonic()-q
    digest=hashlib.sha256(memoryview(x).cast('B')).hexdigest();assert digest==gr['normalized_input_sha256']
    recipe=controlled_config(len(role),fr['edge_count'],2,768,seed=42,target_updates=650874)
    kwargs=dict(recipe['kwargs'],hidden_dim=width,gpu_resident_data=True,gpu_resident_vram_budget_gb=26,
        require_graph_manifest=True,graph_manifest_path=str(checked(fr['manifest'])),graph_manifest_sha256=fr['manifest']['sha256'])
    policy=dict(clock='successful_updates',refresh_period=1024,rank_seed_base=271028,repulsion_scale=.5**.75,checkpoint_period=1024,segment_stop_updates=2176)
    identity=dict(registration=bind(REG),dataset=ds,width=width,input_sha256=digest,purpose='Cost-only scratch; not a scientific trajectory or production initialization')
    immutable(out/'identity.json',identity)
    timings=[];markers={};panels=PREV/'data'/ds/'learning-panels-v2/complete.json'
    evaluator=observed_training.CurveEvaluator(panels,out/'curves')
    def event(name,fn,*args,**kwargs):
        torch.cuda.synchronize();a=time.monotonic();value=fn(*args,**kwargs);torch.cuda.synchronize();b=time.monotonic()
        timings.append(dict(name=name,start=a,end=b,seconds=b-a));return value
    def curve(model,update):return event('curve',evaluator,model,update)
    observation=dict(curve_updates=[128,2176],export_updates=[128,2176],checkpoint_dir=str(out),model_dir=str(out),curve_callback=curve)
    Base=observed_training.factory(policy,identity,observation)
    class TimingObserver:
        def __init__(self,model,base):self.model,self.base=model,base
        def __bool__(self):return True
        def __contains__(self,attempt):
            result=attempt in self.base;u=int(self.model._train_stats['positive_lr_optimizer_steps'])
            if u in [128,1152,2176] and u not in markers:
                torch.cuda.synchronize();markers[u]=time.monotonic()
            return result
    class Timed(Base):
        @Base._checkpoint_step_targets.setter
        def _checkpoint_step_targets(self,value):
            self._uc_observer=TimingObserver(self,observed_training.Observer(self,value,observation)) if value is not None else None
        def _controlled_refresh(self,loader,successful):return event('rank_refresh',super()._controlled_refresh,loader,successful)
    original_save=torch.save
    def timed_save(value,path,*args,**kwargs):
        return event('serialization',original_save,value,path,*args,**kwargs)
    torch.manual_seed(42);torch.cuda.manual_seed_all(42);model=Timed(**kwargs)
    q=time.monotonic();torch.save=timed_save
    try:model.fit(x,precomputed_edges_path=str(checked(fr['edges'])),random_state=42,checkpoint_every_epochs=0,checkpoint_dir=str(out),verbose=False)
    finally:torch.save=original_save
    torch.cuda.synchronize();fit_seconds=time.monotonic()-q
    s=model._train_stats;assert int(s['positive_lr_optimizer_steps'])==2176 and model._fast_device_path
    assert int(s['uc_last_counted_update'])==2176 and s['uc_curves_done']==[128,2176]
    assert len(s['rank_sampling_control']['refreshes'])==3
    parameters=sum(p.numel() for p in model.model.parameters());assert parameters=={1024:3545346,2048:12595714}[width]
    windows=[]
    for a,b in [(128,1152),(1152,2176)]:
        left,right=markers[a],markers[b]
        overhead=sum(max(0,min(right,t['end'])-max(left,t['start'])) for t in timings)
        assert right-left>overhead
        windows.append(dict(start_update=a,end_update=b,updates=b-a,wall_seconds=right-left,periodic_seconds=overhead,
            steady_seconds_per_update=(right-left-overhead)/(b-a)))
    # Projection/cold load uses the full calibration panel only. Fixed batch
    # arithmetic matches the saved-map producer, and both widths are measured.
    calibration=np.load(checked(read(panels)['panels']['calibration']['vectors']))
    latest=out/'model-u2176.pt';q=time.monotonic();loaded=ParametricUMAP.load(str(latest),device='cuda');loaded.model.eval()
    torch.cuda.synchronize();reload_seconds=time.monotonic()-q
    assert model_state_sha(loaded.model)==model_state_sha(model.model)
    assert np.array_equal(forward(loaded,calibration[:32]),forward(loaded,calibration[:32][::-1].copy())[::-1])
    projection=[]
    for _ in range(2):
        q=time.monotonic();z=forward(loaded,calibration);torch.cuda.synchronize();projection.append(time.monotonic()-q)
        assert len(z)==len(calibration)
    latency_record=latency(loaded,calibration)
    checkpoints=sorted(out.glob('ckpt-step*.pt'),key=lambda p:int(p.stem.split('step')[1]));latest_checkpoint=checkpoints[-1]
    retire=[dict(**bind(p),bytes=p.stat().st_size,reason='Consumed cost-only checkpoint superseded by retained archive-measurement input') for p in checkpoints[:-1]]
    result=dict(status='complete',purpose='Cost-only; no support/capacity quality inference',registration=bind(REG),dataset=ds,width=width,
        actual_support=len(role),successful_updates=2176,schedule_horizon=650874,parameter_count=parameters,input_sha256=digest,
        graph=fr['graph'],edges=fr['edges'],recipe=recipe,rank_policy=policy,load_seconds=load_seconds,fit_seconds=fit_seconds,
        windows=windows,periodic_timing_events=timings,steady_timing_method='Synchronized boundary intervals minus intersecting measured rank refresh, curve and torch.save intervals. Two1024-update windows. Whole prefix includes all cold work.',
        production_refresh_period=29813,cost_probe_refresh_period=1024,refresh_count=3,
        model_reload_exact=True,reload_seconds=reload_seconds,inference_reverse_parity=True,
        projection_calibration_rows=len(calibration),projection_calibration_seconds=projection,latency=latency_record,
        latest_checkpoint=dict(**bind(latest_checkpoint),bytes=latest_checkpoint.stat().st_size),
        inference_exports=[dict(**bind(p),bytes=p.stat().st_size) for p in sorted(out.glob('model-u*.pt'))],
        retired_checkpoints=retire,observer_retirements=s.get('uc_retired_checkpoints',[]),
        scratch_file_bytes={p.name:p.stat().st_size for p in out.glob('*') if p.is_file()},
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        host_process_maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,source_pca_verified_rows=source.verified_rows,
        threadpools=threadpool_info(),elapsed_seconds=time.monotonic()-began,completed_utc=now())
    assert all(v['num_threads']==1 for v in result['threadpools'])
    immutable(out/'cost.json',result)
    for b in retire:checked(b).unlink()
    source.close();del loaded,model,x;gc.collect();torch.cuda.empty_cache()


def archive(ds,width):
    width=int(width);out=ROOT/'phase-a/cost-fits'/f'{ds}-w{width}-v1';r=read(out/'cost.json');assert r['status']=='complete'
    checkpoint=checked(r['latest_checkpoint']);compressed=out/'resume.pt.gz';restored=out/'resume.restored.pt';timings={}
    start=time.monotonic()
    with checkpoint.open('rb') as source,compressed.open('wb') as raw:
        with gzip.GzipFile(filename='',mode='wb',compresslevel=1,fileobj=raw,mtime=0) as target:shutil.copyfileobj(source,target,length=8*1024**2)
        raw.flush();os.fsync(raw.fileno())
    timings['compress_seconds']=time.monotonic()-start;start=time.monotonic()
    with gzip.open(compressed,'rb') as source,restored.open('wb') as target:
        shutil.copyfileobj(source,target,length=8*1024**2);target.flush();os.fsync(target.fileno())
    timings['decompress_seconds']=time.monotonic()-start
    assert sha(restored)==r['latest_checkpoint']['sha256'] and restored.stat().st_size==checkpoint.stat().st_size
    # Cold checkpoint deserialization checks full optimizer/sampler state without
    # resuming a pilot trajectory. The first qualification proved exact resume.
    import torch
    start=time.monotonic();state=torch.load(restored,map_location='cpu',weights_only=False);timings['cold_load_seconds']=time.monotonic()-start
    assert state['step_checkpoint'] and state['train_stats']['uc_last_counted_update']==2176
    del state;gc.collect()
    retired=[dict(**bind(p),bytes=p.stat().st_size,reason='Consumed scratch-only model or checkpoint; production never reuses pilot weights')
        for p in sorted(out.glob('*')) if p.suffix in ['.pt','.gz']]
    receipt=dict(status='complete',registration=bind(REG),cost_receipt=bind(out/'cost.json'),compression='gzip level1, one thread',
        timings=timings,compressed_bytes=compressed.stat().st_size,raw_bytes=checkpoint.stat().st_size,
        simultaneous_archive_file_bytes=sum(p.stat().st_size for p in [checkpoint,compressed,restored]),
        exact_decompressed_sha256=sha(restored),cold_state_load_valid=True,retired=retired,completed_utc=now())
    immutable(out/'archive-cost.json',receipt)
    for b in retired:checked(b).unlink()


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
