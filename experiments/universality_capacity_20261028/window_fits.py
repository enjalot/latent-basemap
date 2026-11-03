"""Contingent two-space negative-window intervention at the common prefix."""
from .common import *
from .jobs import spec,enqueue
from . import sources,observed_training,rank_core,main_fits,graph_ram_v2,checkpoint_archive
from .checkpoint_archive import decompressed_sha
from contextlib import contextmanager
import numpy as np
import sys,time,signal,gzip,shutil,fcntl,math

REG=ROOT/'registrations/U3-window1M-prefix-v1.json'
ADMISSION=ROOT/'reports/window1M-prefix-admission-v1.json'
LONG,SHORT=main_fits.LONG,main_fits.SHORT
graph_dir=main_fits.graph_dir


def cell_id(ds):return f'{ds}-A1000000-w1024-d2-s42-window500k'


@contextmanager
def graph_inputs(ds):
    from .scheduler import alive,process
    reg=read(REG);records=reg['monet_graph_archives'];fds=[];links=[];started=time.monotonic()
    if ds=='openalex':
        # Its1M graph remains physical and is checked again by the fit.
        yield dict(transport='existing qualified physical graph',restored_bytes=0)
        return
    marker=ROOT/'data/monet/window-graph-ram-live.json';lock=ROOT/'locks/window-graph-monet1M.lock';lock.parent.mkdir(exist_ok=True)
    with lock.open('a') as held:
        fcntl.flock(held,fcntl.LOCK_EX)
        old=read(marker) if marker.exists() else {}
        if old.get('status')=='active':
            assert not alive(old['owner'])
            for item in old['links']:
                p=Path(item['path']);assert p.is_relative_to(graph_dir(ds,1000000))
                if os.path.lexists(p):assert p.is_symlink() and os.readlink(p)==item['target'];p.unlink()
        try:
            for binding in records:
                record=read(checked(binding));p=Path(record['original']['path']);assert p.is_relative_to(graph_dir(ds,1000000)) and not os.path.lexists(p)
                fd,target,size=graph_ram_v2.ram_file(record['original'],record['archive']);fds.append(fd)
                assert sum(os.fstat(f).st_size for f in fds)<.5*GIB
                links.append(dict(path=str(p),target=target,bytes=size,sha256=record['original']['sha256']))
            write(marker,dict(status='active',owner=process(os.getpid()),links=links,updated_utc=now()))
            for item in links:os.symlink(item['target'],item['path'])
            for item in links:assert sha(item['path'])==item['sha256']
            yield dict(transport='qualified hash-verified sealed RAM restoration',restored_bytes=sum(v['bytes'] for v in links),all_original_hashes_exact=True,read_only_kernel_seals=True,restoration_seconds=time.monotonic()-started)
        finally:
            for item in links:
                p=Path(item['path'])
                if os.path.lexists(p):assert p.is_symlink() and os.readlink(p)==item['target'];p.unlink()
            for fd in fds:os.close(fd)
            write(marker,dict(status='released',owner=process(os.getpid()),links=[],updated_utc=now()))


def run(name):
    r=read(REG);c=next(v for v in r['cells'] if v['id']==name);ds=c['dataset'];start=time.monotonic();state='failed';restoration=None
    try:
        with graph_inputs(ds) as restoration:numerical_fit(name)
        state='complete'
    finally:
        immutable(ROOT/'reports'/f'window-graph-reader-{ds}-v1.json',dict(status=state,registration=bind(REG),restoration=restoration,aliases_released=ds=='openalex' or read(ROOT/'data/monet/window-graph-ram-live.json')['status']=='released',elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def numerical_fit(name):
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
    out=SECONDARY/'window-fits'/name;out.mkdir(parents=True,exist_ok=True)
    source=sources.Source(ds);assert bind(source.role_path)==r['roles'][ds]
    role=source.role(f'train_A_{n}');actual=len(role)
    fr=read(graph_dir(ds,n)/'fuzzy.json');gr=read(checked(fr['graph']))
    assert fr['status']==gr['status']=='complete' and gr['actual_n']==actual
    load_start=time.monotonic();x=role.materialize();load_seconds=time.monotonic()-load_start
    input_sha=hashlib.sha256(memoryview(x).cast('B')).hexdigest()
    assert input_sha==gr['normalized_input_sha256'],'Whole normalized training input differs from the graph input'
    edge=checked(fr['edges']);manifest=checked(fr['manifest'])
    recipe=controlled_config(actual,fr['edge_count'],2,768,seed=42,target_updates=LONG)
    assert recipe['kwargs']['rankneg_window']==250000
    recipe['kwargs']['rankneg_window']=500000
    recipe['window_intervention']=dict(primary_absolute_window=250000,candidate_absolute_window=500000,repulsion_scale_unchanged=.5**.75)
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
    baseline=read(SECONDARY/'fits'/main_fits.cell_id(ds,1000000,1024)/'fit.json')
    assert model.init_state_sha256==baseline['init_state_sha256'],'Initialization differs from the matched baseline'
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
        scope='Exploratory A1M/small/seed42 negative-window250k-to500k intervention at Wshort on the unchanged Wlong schedule. Original medium2M/4M control and convergence remain untested. No confirmation or promotion.',
        elapsed_seconds=time.monotonic()-started,completed_utc=now())
    immutable(out/'fit.json',result)
    immutable(ROOT/'reports'/f'window-fit-evidence-{ds}-v1.json',dict(status='complete',fit=bind(out/'fit.json'),record=result))
    for b in retired:checked(dict(path=b['path'],sha256=b['sha256'])).unlink()
    source.close();del model,x;gc.collect();torch.cuda.empty_cache()
    write(out/'live.json',dict(status='complete',successful_updates=updates,scientific_horizon_status=result['scientific_horizon_status'],receipt=bind(out/'fit.json'),updated_utc=now()))

def archive(name):
    t=time.monotonic();r=read(REG);[checked(b) for b in r['sources']];fit_path=SECONDARY/'window-fits'/name/'fit.json';fit=read(fit_path)
    assert fit['status']=='complete';b=fit['latest_resume_checkpoint'];original=checked(dict(path=b['path'],sha256=b['sha256']))
    assert original.is_relative_to(SECONDARY/'window-fits'/name) and original.name.startswith('ckpt-step')
    folder=SECONDARY/'window-checkpoint-archives'/name;folder.mkdir(parents=True,exist_ok=True);dest=folder/(original.name+'.gz')
    assert not dest.exists();temp=dest.with_suffix(dest.suffix+'.tmp')
    with original.open('rb') as source,temp.open('wb') as raw:
        with gzip.GzipFile(filename='',mode='wb',compresslevel=1,fileobj=raw,mtime=0) as target:
            shutil.copyfileobj(source,target,length=8*1024**2)
        raw.flush();os.fsync(raw.fileno())
    got,n=decompressed_sha(temp);assert got==b['sha256'] and n==b['bytes'] and sha(original)==got
    os.replace(temp,dest)
    receipt=dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),fit=bind(fit_path),
        original=b,archive=dict(**bind(dest),bytes=dest.stat().st_size),decompressed_sha256=got,decompressed_bytes=n,
        lossless_verified=True,bytes_saved=n-dest.stat().st_size,
        restore_command=f'{PYTHON} -m {MODULE}.window_fits restore {name}',
        uncompressed_retirement='Only after complete fit and independent full decompression verification. Inference exports and scientific curves are untouched.',
        elapsed_seconds=time.monotonic()-t,completed_utc=now())
    immutable(ROOT/'archives'/(name+'.json'),receipt);original.unlink()

def restore(name):
    r=read(ROOT/'archives'/(name+'.json'));assert r['status']=='complete' and r['lossless_verified']
    source=checked(dict(path=r['archive']['path'],sha256=r['archive']['sha256']));dest=Path(r['original']['path'])
    assert dest.is_relative_to(SECONDARY/'window-fits'/name)
    if dest.exists():assert sha(dest)==r['original']['sha256'];return
    assert shutil.disk_usage(dest.parent).free-r['original']['bytes']>=60*GIB,'Restoration would cross the free-space floor'
    temp=dest.with_suffix(dest.suffix+'.restore.tmp')
    with gzip.open(source,'rb') as a,temp.open('wb') as b:shutil.copyfileobj(a,b,length=8*1024**2)
    assert sha(temp)==r['original']['sha256'] and temp.stat().st_size==r['original']['bytes']
    os.replace(temp,dest);print(str(dest))


def register():
    from . import window_evaluation,large_evaluation,contrasts,profiles,projections_v2
    from experiments.scale_explained_20261026 import dose_fit
    from experiments.benchmark_20261019 import metrics,map_rank_tree,truth
    assert not REG.exists()
    files=[__file__,window_evaluation.__file__,large_evaluation.__file__,contrasts.__file__,profiles.__file__,projections_v2.__file__,graph_ram_v2.__file__,checkpoint_archive.__file__,dose_fit.__file__,metrics.__file__,map_rank_tree.__file__,truth.__file__,*[b['path'] for b in read(main_fits.REG)['sources']]]
    files=list(dict.fromkeys(map(str,files)));costs={};cells=[]
    bounds={'monet':3600,'openalex':3300}
    for ds in ['monet','openalex']:
        fp=SECONDARY/'fits'/main_fits.cell_id(ds,1000000,1024)/'fit.json';f=read(fp)
        assert f['status']=='complete' and f['successful_updates']==LONG
        forecast=1.35*(f['fit_seconds']*SHORT/LONG+f['load_seconds']+60)+120
        assert forecast<bounds[ds]
        costs[ds]=dict(baseline_fit=bind(fp),forecast_fit_seconds=forecast,bounded_fit_seconds=bounds[ds],basis='1.35*(measured matching full fit time times SHORT/LONG + measured source load +60s graph transport), plus120s margin.')
        assert f['latest_resume_checkpoint']['bytes']<.28*GIB
        cells.append(dict(id=cell_id(ds),dataset=ds,n=1000000,width=1024,dimension=2,stop_update=SHORT,parameter_count=main_fits.PARAMETERS[1024],negative_window=500000,admission='conditional_remaining_resources_after_core_GPU'))
    core=[]
    for p in sorted((ROOT/'specs').glob('*.job.json')):
        s=read(p)
        if s['gpu'] and not (ROOT/'jobs'/s['id']/'receipt.json').exists():core.append(dict(id=s['id'],spec=bind(p)))
    archives=[bind(p) for p in sorted((ROOT/'cold-archives/graph1m-monet').glob('*-retirement.json'))];assert len(archives)==3
    for b in archives:
        record=read(checked(b));assert record['lossless_verified'];checked(dict(path=record['archive']['path'],sha256=record['archive']['sha256']))
    immutable(REG,dict(status='registered',experiment_id='UC-U3-window1M-prefix-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),sources=[bind(p)for p in files],
        roles={ds:bind(ROOT/'data'/ds/'roles.json')for ds in ['monet','openalex']},cells=cells,cost_forecasts=costs,primary_unfinished_gpu=core,monet_graph_archives=archives,
        hypothesis='Doubling the absolute negative-sampling rank window250k to500k at fixed1M support changes map utility or error distribution even without adding training data. This can establish sensitivity to one support-policy confound; it cannot decompose the original1M-to4M effect.',
        adaptation='Two small-body A1M Wshort fits, one per space, reuse already scored controls. This is a cheaper changed-hypothesis pilot of the U3 sampler question, not completion of the original medium2M/4M full-horizon control. The original2M500k-versus25percent case coincides and is not duplicated. The new1M windows differ.',
        exposure='Existing capacity/support/development and source-geometry results are exposed. No new-window outcome exists. Both spaces, windows, horizon, score populations and continuation limits freeze now; no result selects the second space or a new window.',
        controls='Exact same A1M source/family role and graph, small2D body, seed42 and initial-weight hash, successful-update323102 prefix of the650874 cosine schedule,16384 batch, positive policy, AdamW/LR,FP16 AMP,29813-update rank refresh and isolated direction seeds. Change only rankneg_window250000 to500000; keep repulsion .5**.75 fixed. The learned rank order and actual negative pairs may diverge as consequences. All AMP skips, refresh events, sampled actual negative rank offsets, exposure and curves remain.',
        evaluation='Original qualified fixed4096 GPUFP32 mapping, clean1M references and all6656 query-pack rows, plus existing alignment panels for retained future diagnostics. Exact source truth/map ties, six budgets, zero fractions, inverse tails, source excess, coordinate density/collisions, source regions and2000 paired-family intervals at Wshort. All populations remain separate. Main promotion-style margins are unchanged and not family-rejection rules.',
        stopping='One fixed changed window per space; no window sweep, quality-selected dataset, LR change, retraining or long continuation. Failed identity/finite/reload/sampler/resource checks stop the affected stage and retain safe checkpoints. Incomplete or unadmitted comparisons remain unresolved. No confirmation or new dataset.',
        resources=dict(fit_seconds=bounds,fit_threads=4,fit_memory_gib=32,fit_disk_gib=.85,projection_each_seconds=300,projection_threads=4,projection_memory_gib=16,projection_disk_gib=.03,score_each_seconds=1800,score_threads=4,score_memory_gib=8,score_disk_gib=.03,contrast_each_seconds=600,archive_each_seconds=600,archive_disk_gib=.32,maximum_new_gpu_stage_seconds_with_controller_allowance=7580,maximum_cpu_core_hours_with_controllers=19,
            fit_disk_derivation='Two matching-body resume files at measured maximum292078221 bytes plus16MiB margin, one14.2MB model export,32MB exposure-counter allowance and128MiB metadata margin total under0.73GiB. Reserve0.85GiB. MONET archived graph is restored into under0.5GiB sealed RAM; no physical graph copy.',
            retained_forecast_each_gib=.35,peak_pair_disk_forecast_gib=1.25,extra_closeout_disk_reserve_gib=.5),
        admission='Wait until every current core GPU job is terminal or blocked by terminal dependency failures. A report-timer hook releases a one-shot cost gate; it also releases that gate when the complete pair can no longer fit, so an unexecuted disposition is written. Before enqueuing either fit, charge all actual/active resources, reserve7580 GPU seconds,19CPU hours plus12CPU-hour closeout, and forecast1.25GiB pair peak plus0.5GiB closeout and per-volume floors. Require enough clock for6900fit seconds +600s first archive +120s scheduling margin before the fit cutoff, then300s projection +1800s score +600s contrast before the ordinary-work cutoff. Never admit a fit from favorable quality.',
        interpretation='Matched-prefix window-policy effect, conditional on one fit and finite populations. No convergence, capacity plateau, architecture-family, draw robustness or unique causal fraction of scaling claim.'))
    enqueue(spec('09z-window1M-resource-admission',MODULE+'.window_fits',['admit'],threads=1,memory=1,seconds=120,disk=.005,outputs=[ADMISSION],card='U3',experiment='UC-U3-window1M-prefix-v1',registration=REG,sources=files,category='preparation'),
        [dict(path=str(ROOT/'reports/window-primary-gpu-settled-v1.json'),status='complete')])
    immutable(ROOT/'accounting/window1M-preparation-v1.json',dict(id='window1M-preparation-v1',category='preparation',card='U3',cpu_seconds=120,gpu_stage_seconds=0,created_utc=now()))


def primary_dispositions():
    reg=read(REG);queue={};outputs={}
    for p in (ROOT/'queue').glob('*.json'):
        q=read(p);s=read(checked(q['spec']));queue[s['id']]=(q,s)
        for output in s['expected_outputs']:outputs.setdefault(output,[]).append(s['id'])
    def status(name,trail=()):
        rp=ROOT/'jobs'/name/'receipt.json'
        if rp.exists():return dict(settled=True,disposition=read(rp)['status'])
        if name in trail:return dict(settled=False,disposition='dependency_cycle')
        q,s=queue[name]
        for d in q['dependencies']:
            p=Path(d['path']);satisfied=p.exists() and (d.get('status') is None or read(p).get('status')==d['status']) and (not d.get('sha256') or sha(p)==d['sha256'])
            if satisfied:continue
            producers=outputs.get(str(p),[])
            if producers and all(status(k,(*trail,name))['settled']for k in producers):return dict(settled=True,disposition='blocked_by_terminal_dependency',dependency=str(p),producers=producers)
        return dict(settled=False,disposition='active_or_waiting')
    return {v['id']:status(v['id'])for v in reg['primary_unfinished_gpu']}


def maybe_open():
    marker=ROOT/'reports/window-primary-gpu-settled-v1.json'
    if not REG.exists() or marker.exists() or ADMISSION.exists():return
    d=primary_dispositions();contract=read(ROOT/'campaign.json')
    too_late=datetime.now(timezone.utc).timestamp()+7620>=datetime.fromisoformat(contract['new_fit_cutoff_utc']).timestamp()
    if all(v['settled']for v in d.values()) or too_late:
        immutable(marker,dict(status='complete',registration=bind(REG),dispositions=d,trigger='core_GPU_settled' if all(v['settled']for v in d.values())else'latest_pair_admission_time_reached',created_utc=now()))


def admit():
    from . import scheduler,materialized_disk_v2
    reg=read(REG)
    for b in reg['sources']:checked(b)
    contract=read(ROOT/'campaign.json');cap=contract['resources'];active=[]
    for p in (ROOT/'jobs').glob('*/state.json'):
        s=read(p)
        if s.get('status')=='running' and (scheduler.alive(s.get('controller',{}))or scheduler.alive(s.get('child',{}))):active.append(s)
    d=primary_dispositions();totals=scheduler.expenditure(ROOT,active)['all'];disk=materialized_disk_v2.usage(ROOT,active);start=datetime.now(timezone.utc).timestamp();reasons=[]
    if not all(v['settled']for v in d.values()):reasons.append('Core GPU work is still active or waiting at the pair admission cutoff.')
    if totals[1]+7580>34*3600:reasons.append('The complete pair would exceed the remaining34GPU-stage-hour ceiling.')
    if totals[0]+(19+12)*3600>864*3600:reasons.append('The pair plus closeout would exceed the remainingCPU ceiling.')
    if start+7620>=datetime.fromisoformat(contract['new_fit_cutoff_utc']).timestamp():reasons.append('The complete serial fit/archive pair no longer fits the fit cutoff.')
    if start+7620+2700>=datetime.fromisoformat(contract['new_work_cutoff_utc']).timestamp():reasons.append('Full projection/profile/contrast closeout no longer fits ordinary work.')
    if disk['peak_reserved_bytes']+1.75*GIB>cap['new_disk_bytes_cap']:reasons.append('The1.25GiB pair peak plus0.5GiB closeout does not fit current physical/reserved storage.')
    if shutil.disk_usage('/data').free<(cap['data_free_floor_gib']+1.25)*GIB or shutil.disk_usage('/data2').free<(cap['data_free_floor_gib']+.5)*GIB:reasons.append('Per-volume free-space floor plus new/closeout allowance is insufficient.')
    status='admitted' if not reasons else 'not_admitted_resource_limited'
    result=dict(status=status,registration=bind(REG),reasons=reasons,primary_dispositions=d,cpu_seconds_charged_or_reserved=totals[0],gpu_seconds_charged_or_reserved=totals[1],disk=disk,added_gpu_seconds_bound=7580,added_cpu_hours_bound=19,scientific_rejection=False,created_utc=now())
    immutable(ADMISSION,result)
    if reasons:return
    files=[b['path']for b in reg['sources']];previous=None
    for ds in ['monet','openalex']:
        name=cell_id(ds);fp=SECONDARY/'window-fits'/name/'fit.json';projection=ROOT/'data'/ds/'window-projections-v1/complete.json';fit_id='12w-window-fit-'+ds
        j=spec(fit_id,MODULE+'.window_fits',['run',name],threads=4,memory=32,seconds=reg['resources']['fit_seconds'][ds],gpu=True,disk=.85,fit=True,
            outputs=[fp,ROOT/'reports'/f'window-fit-evidence-{ds}-v1.json',ROOT/'reports'/f'window-graph-reader-{ds}-v1.json'],card='U3',experiment=reg['experiment_id'],registration=REG,sources=files)
        j['disk_by_volume_gib']={'/data':.80,'/data2':.05};j['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'}
        deps=[dict(path=str(ADMISSION),status='admitted')]
        if previous:deps.extend([dict(path=str(previous['archive']),status='complete'),dict(path=str(previous['projection']),status='complete')])
        enqueue(j,deps)
        arc=ROOT/'archives'/(name+'.json');j=spec('20w-window-archive-'+ds,MODULE+'.window_fits',['archive',name],threads=2,memory=2,seconds=600,disk=.32,outputs=[arc],card='U3',experiment=reg['experiment_id'],registration=REG,sources=files,category='preparation');j['disk_by_volume_gib']={'/data':.32}
        enqueue(j,[dict(path=str(ROOT/'jobs'/fit_id/'receipt.json'),status='complete')])
        j=spec('14w-window-project-'+ds,MODULE+'.window_evaluation',['project',ds],threads=4,memory=16,seconds=300,gpu=True,disk=.03,outputs=[projection],card='U3',experiment=reg['experiment_id'],registration=REG,sources=files);j['disk_by_volume_gib']={'/data':.03};j['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'}
        enqueue(j,[dict(path=str(fp),status='complete')])
        score=ROOT/'reports/window-scores'/f'{ds}-n1000000-w1024-u323102-clean-r1000000.json'
        enqueue(spec('16w-window-score-'+ds,MODULE+'.window_evaluation',['score',ds,1000000,1024,SHORT,'clean',1000000],threads=4,memory=8,seconds=1800,disk=.03,outputs=[score],card='U3',experiment=reg['experiment_id'],registration=REG,sources=files),[dict(path=str(projection),status='complete')])
        enqueue(spec('19w-window-contrast-'+ds,MODULE+'.window_evaluation',['contrast',ds],threads=2,memory=4,seconds=600,disk=.01,outputs=[ROOT/'contrasts'/f'window500k-minus250k-{ds}-v1.json'],card='U3',experiment=reg['experiment_id'],registration=REG,sources=files),[dict(path=str(score),status='complete')])
        previous=dict(archive=arc,projection=projection)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
