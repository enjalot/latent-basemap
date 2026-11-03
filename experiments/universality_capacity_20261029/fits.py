"""Frozen 2D/3D fits using inherited, qualified observer and source paths."""
from .common import *
from experiments.universality_capacity_20261028 import sources,observed_training,rank_core,main_fits,graph_ram_v2
from contextlib import contextmanager
import numpy as np
import sys,time,signal
REG=ROOT/'registrations/fits-v1.json'
LONG,SHORT=650874,323102

@contextmanager
def graph_bytes(c):
    fr=read(checked(c['fuzzy']));gr=read(checked(fr['graph']))
    binding=fr['edges'];p=Path(binding['path']);fd=None
    if p.exists():
        checked(binding);edge=p
    else:
        record=read(checked(c['edge_archive']))
        if 'files' in record:
            record=next(v for v in record['files'] if v['original']['sha256']==binding['sha256'])
        assert record['original']['sha256']==binding['sha256']
        fd,target,size=graph_ram_v2.ram_file(record['original'],record['archive']);edge=Path(target)
    try:yield edge,fr,gr
    finally:
        if fd is not None:os.close(fd)

def run(name,registration=None):
    global REG
    if registration is not None:REG=Path(registration)
    r=read(REG);c=next(v for v in r['cells'] if v['id']==name)
    source=sources.Source(c['dataset'])
    if c.get('selection'):
        selection=read(checked(c['selection']))
        rows=np.load(checked(selection['rows']));ids=np.load(checked(selection['ids']))
        role=sources.Role(source,'batch2_selection',rows,ids)
    else:role=source.role(c['role'])
    try:
        with graph_bytes(c) as (edge,fr,gr):numerical_fit(name,edge,fr,gr,role,source)
    finally:source.close()

def numerical_fit(name,edge,fr,gr,role,source):
    from basemap.run_controller import require_active_lease
    require_active_lease();started=time.monotonic();r=read(REG)
    for b in r['sources']:checked(b)
    c=next(v for v in r['cells'] if v['id']==name);ds,n,w=c['dataset'],c['n'],c['width']
    sys.path.insert(0,'/data/latent-basemap/parametric-umap06-site')
    import torch,gc
    from experiments.scale_explained_20261026.dose_fit import controlled_config,model_state_sha
    from basemap.pumap.parametric_umap.core import ParametricUMAP
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(.90);torch.cuda.reset_peak_memory_stats()
    out=SECONDARY/'fits'/name;out.mkdir(parents=True,exist_ok=True)
    assert bind(source.role_path)==r['roles'][ds]
    actual=len(role)
    assert fr['status']==gr['status']=='complete' and gr['actual_n']==actual
    load_start=time.monotonic();x=role.materialize();load_seconds=time.monotonic()-load_start
    input_sha=hashlib.sha256(memoryview(x).cast('B')).hexdigest()
    assert input_sha==gr['normalized_input_sha256'],'Whole normalized training input differs from the graph input'
    assert sha(edge)==fr['edges']['sha256']
    manifest=checked(fr['manifest'])
    recipe=controlled_config(actual,fr['edge_count'],2,768,seed=42,target_updates=LONG)
    recipe['dimension']=c['dimension'];recipe['kwargs']['n_components']=c['dimension']
    if c.get('negative_window') is not None:recipe['kwargs']['rankneg_window']=c['negative_window']
    kwargs=dict(recipe['kwargs'],hidden_dim=w,gpu_resident_data=True,gpu_resident_vram_budget_gb=26,
                require_graph_manifest=True,graph_manifest_path=str(manifest),graph_manifest_sha256=sha(manifest))
    dose=round(SHORT*actual/2000000)
    curves=sorted(set([round(f*LONG) for f in [.1,.25,.5,.75,1]]+[SHORT,dose]))
    curves=[u for u in curves if u<=c['stop_update']]
    exports=sorted(set(u for u in [SHORT,dose,c['stop_update']] if u<=c['stop_update']))
    identity=dict(registration=bind(REG),cell=c,source_role=c['training_role_binding'],
                  graph=fr['graph'],fuzzy_graph=fr['edges'],input_sha256=input_sha,
                  schedule_horizon=LONG,seed=42)
    immutable(out/'identity.json',identity)
    policy=dict(clock='successful_updates',refresh_period=29813,rank_seed_base=271028,
                repulsion_scale=.5**.75,checkpoint_period=50000)
    if c['stop_update']<LONG:policy['segment_stop_updates']=c['stop_update']
    panels=PREV/'data'/ds/'learning-panels-v2/complete.json'
    evaluator=observed_training.CurveEvaluator(panels,out/'curves')
    observation=dict(curve_updates=curves,export_updates=exports,checkpoint_dir=str(out),
                     model_dir=str(out),curve_callback=evaluator)
    cls=observed_training.factory(policy,identity,observation)
    torch.manual_seed(42);torch.cuda.manual_seed_all(42);model=cls(**kwargs)
    def request_stop(signum,frame):model._uc_stop_requested=True
    signal.signal(signal.SIGTERM,request_stop)
    fit_start=time.monotonic()
    model.fit(x,precomputed_edges_path=str(edge),random_state=42,checkpoint_every_epochs=0,
              checkpoint_dir=str(out),verbose=False)
    torch.cuda.synchronize();fit_seconds=time.monotonic()-fit_start
    s=model._train_stats;updates=int(s['positive_lr_optimizer_steps'])
    assert updates==c['stop_update'] and model._fast_device_path
    assert sum(p.numel() for p in model.model.parameters())==c['parameter_count']
    assert all(torch.isfinite(p).all() for p in model.model.parameters())
    assert s['uc_curves_done']==curves and s['uc_last_counted_update']==updates
    exposure={k:v.detach().cpu().numpy() for k,v in s['uc_exposure'].items()}
    np.savez_compressed(out/'exposure-counts.npz',**exposure)
    components=np.load(PREV/'data'/ds/'components.u32.npy',mmap_mode='r');families=components[role.rows]
    exposure_summary={}
    for k,v in exposure.items():
        exposure_summary[k]=dict(distinct_rows=int(np.count_nonzero(v)),distinct_families=int(len(np.unique(families[v>0]))),
            events=int(v.sum()),count_quantiles=np.quantile(v,[0,.1,.5,.9,.99,1]).tolist())
        assert int(v.sum())==s['uc_positive_pair_events' if k.startswith('positive') else 'uc_negative_pair_events']
    inference={}
    for u in exports:
        p=out/f'model-u{u}.pt';assert p.exists();inference[str(u)]=dict(**bind(p),bytes=p.stat().st_size)
    final=out/f'model-u{updates}.pt';loaded=ParametricUMAP.load(str(final),device='cuda')
    assert model_state_sha(loaded.model)==model_state_sha(model.model);del loaded
    stats=observed_training.clean({k:v for k,v in s.items() if k!='uc_exposure'})
    checkpoints=sorted(out.glob('ckpt-step*.pt'),key=lambda p:int(p.stem.split('step')[1]))
    retired=[dict(**bind(p),bytes=p.stat().st_size,reason='Complete stage retains its latest full resume state and all registered inference checkpoints.') for p in checkpoints[:-1]]
    retained=checkpoints[-1]
    result=dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),cell=c,
        graph_transport='Hash-verified inherited or newly qualified graph; sealed RAM if archived.',
        scientific_horizon_status='complete' if updates==LONG else 'partial_common_schedule_checkpoint',
        actual_n=actual,distinct_training_families=int(len(np.unique(families))),parameter_count=c['parameter_count'],
        weight_bytes_fp32=4*c['parameter_count'],source_roles=bind(source.role_path),graph=fr['graph'],edges=fr['edges'],
        full_input_sha256=input_sha,recipe=recipe,constructor=kwargs,rank_policy=policy,training_stats=stats,
        successful_updates=updates,actual_positive_pair_events=s['uc_positive_pair_events'],actual_negative_pair_events=s['uc_negative_pair_events'],
        exposure_counts=bind(out/'exposure-counts.npz'),exposure_summary=exposure_summary,
        curves=[bind(out/'curves'/f'u{u}.json') for u in curves],inference_models=inference,
        latest_resume_checkpoint=dict(**bind(retained),bytes=retained.stat().st_size),retired_checkpoints=retired,
        init_state_sha256=model.init_state_sha256,final_state_sha256=model_state_sha(model.model),inference_reload_exact=True,
        load_seconds=load_seconds,fit_seconds=fit_seconds,pca_recomputed_rows=source.verified_rows,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        rough_dense_training_flops=12*c['parameter_count']*(s['uc_positive_pair_events']+s['uc_negative_pair_events']),
        flops_scope='Arithmetic estimate: two endpoints per pair, forward+backward approximately 6P each. Excludes graph, refresh, optimizer, projection, scoring and hardware utilization.',
        scope='Exploratory stream A, seed 42. Fitted/calibration panels are diagnostics; full reference dev outcomes are separate. No confirmation or promotion.',
        elapsed_seconds=time.monotonic()-started,completed_utc=now())
    immutable(out/'fit.json',result)
    for b in retired:checked(dict(path=b['path'],sha256=b['sha256'])).unlink()
    source.close();del model,x;gc.collect();torch.cuda.empty_cache()
    write(out/'live.json',dict(status='complete',successful_updates=updates,scientific_horizon_status=result['scientific_horizon_status'],receipt=bind(out/'fit.json'),updated_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
