"""Prospective capacity/support matrix with full common-horizon training."""
from .common import *
from .jobs import spec, enqueue
from . import sources, observed_training, rank_core
import numpy as np
import sys, time, signal

REG = ROOT/'registrations/U2-capacity-support-v1.json'
LONG, SHORT = 650874, 323102
PARAMETERS = {1024:3545346, 2048:12595714, 4096:47211522}


def graph_dir(ds, n):
    suffix = '-v4' if n == 4000000 else ('-v3' if ds == 'monet' else '')
    return SECONDARY/'graphs'/f'{ds}-A-{n}{suffix}'


def cell_id(ds, n, width):
    return f'{ds}-A{n}-w{width}-d2-s42'


def register():
    from experiments.scale_explained_20261026 import dose_fit
    inputs = [__file__, sources.__file__, observed_training.__file__, rank_core.__file__,
              dose_fit.__file__, REPO/'basemap/pumap/parametric_umap/core.py',
              REPO/'basemap/pumap/parametric_umap/datasets/edge_list_dataset.py',
              REPO/'basemap/pumap/parametric_umap/models/mlp.py',
              REPO/'experiments/sandbox/image_map_pipeline.py', REPO/'experiments/sandbox/knobs_2m.py']
    cells = [dict(id=cell_id(ds,n,w), dataset=ds, n=n, width=w, stop_update=LONG,
                  parameter_count=PARAMETERS[w], admission='initial_full_horizon')
             for n in [1000000,4000000] for w in [1024,2048] for ds in ['openalex','monet']]
    cells += [dict(id=cell_id(ds,1000000,4096), dataset=ds, n=1000000, width=4096,
                   stop_update=SHORT, parameter_count=PARAMETERS[4096],
                   admission='conditional_remaining_time_and_storage',
                   interpretation='Common-schedule Wshort checkpoint; Wlong remains unfinished.')
              for ds in ['openalex','monet']]
    cost = {p.stem:bind(p) for p in sorted((ROOT/'reports').glob('cost-*-v1.json'))}
    assert len(cost)==6
    immutable(REG, dict(status='registered', experiment_id='UC-U2-capacity-support-v1',
        created_utc=now(), campaign=bind(ROOT/'campaign.json'), sources=[bind(p) for p in inputs],
        roles={ds:bind(ROOT/'data'/ds/'roles.json') for ds in ['openalex','monet']},
        cost_calibrations=cost, cells=cells,
        hypothesis='At fixed work and output dimension, more support and more network parameters can have different effects on fitted versus unseen quality. Their interaction may distinguish undercoverage from undercapacity; continuing curves can instead reveal insufficient optimization.',
        registered_contrasts='Within each space and W: 4M minus 1M separately at widths 1024/2048; 2048 minus 1024 separately at 1M/4M; difference of these differences. At Wshort, conditional 4096 minus 2048 at 1M. Two spaces are reported separately. No fit or draw replication claim.',
        construction=dict(architecture='ResidualBottleneckMLP', layers=3, neck_fraction=.75,
            input_dimension=768, output_dimension=2, fit_seed=42, batch_size=16384,
            nominal_positive_pairs=1638, nominal_negative_pairs=14746,
            long_horizon=LONG, short_checkpoint=SHORT, dose='round(323102 * actual_n / 2000000)',
            cosine_horizon=LONG, rank_window='round(0.25 * actual_n)',
            rank_refresh_successful_updates=29813, direction_seed_base=271028,
            repulsion_scale=.5**.75, optimizer='unchanged champion AdamW, learning_rate 0.001, FP16 AMP'),
        observations='Curves at 10/25/50/75/100 percent of Wlong, Wshort and the support-specific dose point. Exact fitted/calibration panel truth and relation losses are diagnostics; independent dev/reference evaluation is a separate job. Actual positive and negative events, unique endpoints, source-family counts and rank-window samples are retained. AMP skips are separately counted.',
        gates=dict(useful_absolute_B15=.005, relation_error_relative=.10, cost_relative=.20,
            unfinished_last_quarter_relation_error=.01, unfinished_last_quarter_B15=.001,
            broader_recall_flag=-.005, zero_recovery_flag=.01, p95_distance_excess_relative_flag=.10),
        uncertainty='Family-paired query intervals describe these fixed fits and populations; they do not estimate independent fit, draw, graph or encoder variation. No promotion and no confirmation opening.',
        forecast=dict(full_eight_fits_expected_gpu_hours=18.5, conditional_two_prefixes_expected_gpu_hours=10.5,
            source_loading_refresh_and_observation_included_as_allowance=True,
            per_job_bounds_hours={'1024':2,'2048':4,'4096_prefix':6},
            remaining_budget_review='Conditional large-width admissions require updated measured forecast; per-job bounds may leave later cells pending. Bounds are ceilings, not simultaneous reservations or promises of completion.',
            disk_strategy='Graphs and model/checkpoint artifacts on /data. Two rolling full checkpoints while active, one after completion; inference weights at Wshort/dose/final. Per-query curves and endpoint exposure arrays retained.'),
        stopping='Fail closed on source/graph mismatch, nonfinite weights, sampler change, broken resume parity or resource limits. A segment that reaches Wshort is not a completed Wlong fit. Do not change this roster or numerical gates based on dev outcomes. Changed hypotheses require new identities.'))
    for c in cells:
        if c['admission']=='initial_full_horizon':admit(c['id'])


def admit(name):
    r=read(REG);c=next(v for v in r['cells'] if v['id']==name)
    if c['admission']!='initial_full_horizon':
        approval=ROOT/'registrations'/f'U2-admit-{name}.json'
        assert approval.exists() and read(approval)['status']=='admitted', 'A measured remaining-resource forecast is required.'
    ds,n,w=c['dataset'],c['n'],c['width'];out=SECONDARY/'fits'/name
    j=spec('10-fit-'+name,MODULE+'.main_fits',['run',name],threads=4,memory=64 if n==4000000 else 32,
        seconds={1024:7200,2048:14400,4096:21600}[w],gpu=True,disk=3.6 if n==4000000 else 2.2,fit=True,
        outputs=[out/'fit.json'],card='U2',experiment=r['experiment_id'],registration=REG,
        sources=[b['path'] for b in r['sources']])
    j['disk_by_volume_gib']={'/data':j['disk_gib']-.1,'/data2':.1}
    j['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'}
    enqueue(j,[dict(path=str(ROOT/'reports/training-observation-v2.json'),status='complete'),
               dict(path=str(graph_dir(ds,n)/'fuzzy.json'),status='complete'),
               dict(path=str(ROOT/'data'/ds/'learning-panels-v2/complete.json'),status='complete')])


def run(name):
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
    source=sources.Source(ds);assert bind(source.role_path)==r['roles'][ds]
    role=source.role(f'train_A_{n}');actual=len(role)
    fr=read(graph_dir(ds,n)/'fuzzy.json');gr=read(checked(fr['graph']))
    assert fr['status']==gr['status']=='complete' and gr['actual_n']==actual
    load_start=time.monotonic();x=role.materialize();load_seconds=time.monotonic()-load_start
    input_sha=hashlib.sha256(memoryview(x).cast('B')).hexdigest()
    assert input_sha==gr['normalized_input_sha256'],'Whole normalized training input differs from the graph input'
    edge=checked(fr['edges']);manifest=checked(fr['manifest'])
    recipe=controlled_config(actual,fr['edge_count'],2,768,seed=42,target_updates=LONG)
    kwargs=dict(recipe['kwargs'],hidden_dim=w,gpu_resident_data=True,gpu_resident_vram_budget_gb=26,
                require_graph_manifest=True,graph_manifest_path=str(manifest),graph_manifest_sha256=sha(manifest))
    dose=round(SHORT*actual/2000000)
    curves=sorted(set([round(f*LONG) for f in [.1,.25,.5,.75,1]]+[SHORT,dose]))
    curves=[u for u in curves if u<=c['stop_update']]
    exports=sorted(set(u for u in [SHORT,dose,c['stop_update']] if u<=c['stop_update']))
    identity=dict(registration=bind(REG),cell=c,source_role=source.roles['records'][role.name],
                  graph=fr['graph'],fuzzy_graph=fr['edges'],input_sha256=input_sha,
                  schedule_horizon=LONG,seed=42)
    immutable(out/'identity.json',identity)
    policy=dict(clock='successful_updates',refresh_period=29813,rank_seed_base=271028,
                repulsion_scale=.5**.75,checkpoint_period=50000)
    if c['stop_update']<LONG:policy['segment_stop_updates']=c['stop_update']
    panels=ROOT/'data'/ds/'learning-panels-v2/complete.json'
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
    components=np.load(ROOT/'data'/ds/'components.u32.npy',mmap_mode='r');families=components[role.rows]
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
