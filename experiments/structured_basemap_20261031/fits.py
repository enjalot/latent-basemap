"""Full-horizon controls, derived from the exact inherited main_fits runner.

No optimizer/sampler/schedule change. One library thread, explicit safe resume,
new source/graph bindings and isolated paths. Production needs measured review.
"""
from .durable_common import *
from . import sources
from experiments.universality_capacity_20261028 import observed_training,rank_core
import numpy as np
import sys,time,signal,re

REG=ROOT/'registrations/phase-a-execution-v1.json'
SECONDARY=ROOT/'phase-a'
LONG,SHORT=650874,323102

def graph_dir(ds,n):
    assert int(n)==2000000
    return SECONDARY/'graphs'/f'{ds}-A-{n}-v1'

def run(name,resume_record=None):
    for key,value in dict(GROUPED_NEGATIVES='0',ENDPOINT_REUSE='0',PER_BATCH_EDGE_THRESHOLD='400000000').items():os.environ[key]=value
    from basemap.run_controller import require_active_lease
    require_active_lease();started=time.monotonic();r=read(REG)
    for b in r['sources']:checked(b)
    c=next(v for v in r['cells'] if v['id']==name);ds,n,w=c['dataset'],c['n'],c['width']
    sys.path.insert(0,'/data/latent-basemap/parametric-umap06-site')
    import torch,gc
    from experiments.scale_explained_20261026.dose_fit import controlled_config,model_state_sha
    from basemap.pumap.parametric_umap.core import ParametricUMAP
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(26*GIB/torch.cuda.get_device_properties(0).total_memory);torch.cuda.reset_peak_memory_stats()
    out=SECONDARY/'fits'/name;out.mkdir(parents=True,exist_ok=True)
    source=sources.Source(ds);assert bind(source.role_path)==r['roles'][ds]
    role=source.role(f'train_A_{n}');actual=len(role)
    fr=read(graph_dir(ds,n)/'fuzzy.json');gr=read(checked(fr['graph']))
    assert bind(graph_dir(ds,n)/'fuzzy.json')==r['targets'][ds]['fuzzy'] and fr['graph']==r['targets'][ds]['graph']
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
    panels=PREV/'data'/ds/'learning-panels-v2/complete.json'
    evaluator=observed_training.CurveEvaluator(panels,out/'curves')
    observation=dict(curve_updates=curves,export_updates=exports,checkpoint_dir=str(out),
                     model_dir=str(out),curve_callback=evaluator)
    Base=observed_training.factory(policy,identity,observation)
    class InitialIdentityChecked(Base):
        def _init_model(self,input_dim):
            super()._init_model(input_dim)
            assert self.init_state_sha256==r['initialization_fingerprints'][str(w)],'Inherited initial parameter fingerprint changed'
    cls=InitialIdentityChecked
    torch.manual_seed(42);torch.cuda.manual_seed_all(42);model=cls(**kwargs)
    def request_stop(signum,frame):model._uc_stop_requested=True
    signal.signal(signal.SIGTERM,request_stop)
    resume=None
    if resume_record:
        continuation=read(resume_record)
        assert continuation['scientific_registration']==bind(REG)
        assert continuation['cell']==name and continuation['status']=='registered'
        resume=checked(continuation['input_checkpoint'])
        saved=torch.load(resume,map_location='cpu',weights_only=False)
        assert saved['step_checkpoint'] and saved['card012_identity']==identity
        assert saved['train_stats']['uc_last_counted_update']==continuation['start_successful_updates']
        assert 0<continuation['start_successful_updates']<c['stop_update'], 'A completed checkpoint requires a separately reviewed no-step receipt-finalization path; never call fit again at the horizon'
        review=read(continuation['independent_review_path'])
        assert review['status']=='passed' and not review['unresolved_material_objections']
        assert review['continuation']==bind(resume_record)
        # A killed writer can leave observations newer than the last complete
        # resumable state. Replaying into those immutable records is invalid.
        start_u=continuation['start_successful_updates'];stale=[]
        for p in list((out/'curves').glob('u*'))+list(out.glob('model-u*.pt')):
            match=re.search(r'u(\d+)',p.name)
            if match and int(match.group(1))>start_u:stale.append(p)
        for p in out.glob('ckpt-step*.pt'):
            match=re.fullmatch(r'ckpt-step(\d+)\.pt',p.name)
            if match and p!=resume and int(match.group(1))>saved['global_step']:stale.append(p)
        for p in out.rglob('*'):
            if p.is_file() and (p.name.endswith('.tmp') or '.tmp.' in p.name):
                assert p.parent in [out,out/'curves'] and p.name.startswith(('u','ckpt-','model-u','live.json','identity.json','fit.json'))
                stale.append(p)
        stale=sorted(set(stale));assert resume not in stale
        planned={b['path']:b for b in continuation['rollback_artifacts']}
        assert set(planned)==set(map(str,stale)), 'Prospectively reviewed rollback inventory required'
        for p in stale:checked(planned[str(p)])
        for u in saved['train_stats'].get('uc_curves_done',[]):
            curve=read(out/'curves'/f'u{u}.json');assert curve['successful_updates']==u
            for panel in curve['panels'].values():checked(panel['per_query'])
        rollback=ROOT/'phase-a/continuations'/Path(resume_record).stem/'rollback.json'
        immutable(rollback,dict(status='registered_retirement_before_replay',continuation=bind(resume_record),review=bind(continuation['independent_review_path']),
            selected_checkpoint=continuation['input_checkpoint'],artifacts=[dict(**planned[str(p)],bytes=p.stat().st_size) for p in stale],
            reason='Owned failed-attempt observations/checkpoints beyond selected complete state; exact replay will regenerate them.',created_utc=now()))
        for p in stale:p.unlink()
        del saved
    fit_start=time.monotonic()
    model.fit(x,precomputed_edges_path=str(edge),random_state=42,checkpoint_every_epochs=0,
              checkpoint_dir=str(out),resume_from=str(resume) if resume else None,verbose=False)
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
        scientific_horizon_status='complete' if updates==LONG else 'partial_common_schedule_checkpoint',
        actual_n=actual,distinct_training_families=int(len(np.unique(families))),parameter_count=c['parameter_count'],
        weight_bytes_fp32=4*c['parameter_count'],source_roles=bind(source.role_path),graph=fr['graph'],edges=fr['edges'],
        full_input_sha256=input_sha,recipe=recipe,constructor=kwargs,rank_policy=policy,training_stats=stats,
        successful_updates=updates,actual_positive_pair_events=s['uc_positive_pair_events'],actual_negative_pair_events=s['uc_negative_pair_events'],
        exposure_counts=bind(out/'exposure-counts.npz'),exposure_summary=exposure_summary,
        curves=[bind(out/'curves'/f'u{u}.json') for u in curves],inference_models=inference,
        latest_resume_checkpoint=dict(**bind(retained),bytes=retained.stat().st_size),retired_checkpoints=retired,
        init_state_sha256=model.init_state_sha256,initialization_fingerprint_scope='Inherited truncated64-bit parameter SHA fingerprint, checked before updates; not a full SHA256 collision guarantee.',final_state_sha256=model_state_sha(model.model),inference_reload_exact=True,
        load_seconds=load_seconds,fit_seconds=fit_seconds,pca_recomputed_rows=source.verified_rows,
        continuation=bind(resume_record) if resume_record else None,fit_seconds_scope='Current execution segment; complete cumulative cost is in charge-once stage receipts.',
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
