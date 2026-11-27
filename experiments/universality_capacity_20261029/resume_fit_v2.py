"""Exact-state continuation after a bounded job's verified safe timeout."""
from .common import *
from . import fits
from .jobs import spec,enqueue
import re
import statistics
import sys
import time


def resumed_factory(original,checkpoint,expected_identity):
    def factory(policy,identity,observation):
        assert identity==expected_identity
        Base=original(policy,identity,observation)
        class Resumed(Base):
            def fit(self,X,*args,**kwargs):
                assert kwargs.get('resume_from') is None
                return super().fit(X,*args,**dict(kwargs,resume_from=str(checkpoint)))
        return Resumed
    return factory


def register(job_id):
    from .scheduler_v3 import alive,expenditure
    from .operational import contract
    import torch
    torch.set_num_threads(1)
    folder=ROOT/'jobs'/job_id;receipt=read(folder/'receipt.json');old=read(folder/'spec.json')
    assert old['is_fit'] and old['gpu'] and old['argv'][2]==MODULE+'.fits'
    assert receipt['status']=='failed' and receipt['returncode']==124, 'Only a verified bounded timeout is eligible'
    if (folder/'state.json').exists():
        state=read(folder/'state.json')
        assert not alive(state.get('child',{})), 'Numerical child still live'
    parent=checked(old['registration']);science=read(parent)
    name=old['argv'][4];cell=next(v for v in science['cells'] if v['id']==name)
    out=SECONDARY/'fits'/name;identity=read(out/'identity.json')
    assert identity['registration']==bind(parent) and identity['cell']==cell
    assert not (out/'fit.json').exists()
    original=max(out.glob('ckpt-step*.pt'),key=lambda p:int(p.stem.split('step')[1]))
    ck=torch.load(original,map_location='cpu',weights_only=False);stats=ck['train_stats']
    assert ck['step_checkpoint'] and ck['card012_identity']==identity
    assert stats.get('uc_safe_stop_requested'), 'Timeout did not produce a qualified safe-stop state'
    start=int(stats['positive_lr_optimizer_steps']);target=int(cell['stop_update'])
    assert 0<start<target and stats['uc_last_counted_update']==start
    assert stats['nonfinite_gradient_skips']==0 and stats['nonfinite_loss_skips']==0
    for k,v in stats['uc_exposure'].items():
        expected=stats['uc_positive_pair_events' if k.startswith('positive') else 'uc_negative_pair_events']
        assert int(v.sum())==expected
    fields=['model','optimizer','scheduler','scaler','torch_rng','cuda_rng','loader_gen','loader_perm',
            'loader_pos_idx','loader_batch_no','loader_rank_of_node','loader_node_at_rank','rankneg_scale','train_stats']
    assert all(k in ck for k in fields)
    rates=[int(x) for x in re.findall(r'update\s+\d+/\d+\s+\|\s+(\d+) upd/s',(folder/'stdout.log').read_text())]
    assert len(rates)>=3
    rate=statistics.median(rates[-3:]);assert rate>0
    seconds=int(np_ceil((target-start)/rate*1.25+300))
    # Do not admit a continuation that consumes the remaining campaign by itself.
    c=contract();deadline=datetime.fromisoformat(c['new_fit_cutoff_utc'])
    assert seconds < (deadline-datetime.now(timezone.utc)).total_seconds()
    assert seconds<=8*3600, 'Current measured rate exceeds the bounded continuation allowance'
    path=ROOT/'registrations'/(name+'-safe-resume-v2.json')
    assert not path.exists(), 'One execution continuation per original fit; review a further failure separately'
    sources=[__file__,*[b['path'] for b in science['sources']]]
    for b in science['sources']:checked(b)
    retained=ROOT/'resume-inputs'/name/(original.name+'.input')
    retained.parent.mkdir(parents=True,exist_ok=True)
    if not retained.exists():os.link(original,retained)
    assert sha(retained)==sha(original)
    preserved=[bind(p) for p in sorted([*out.glob('model-u*.pt'),*(out/'curves').glob('*')]) if p.is_file()]
    qualification=(PREV/'reports/training-observation-v2.json' if cell['dimension']==2
                   else ROOT/'reports/training-observation-d3-v1.json')
    q=read(qualification);assert q['bitwise_resume_weights_equal'] and q['exposure_resume_equal']
    adapter=ROOT/'reports/safe-resume-adapter-qualification-v2.json'
    aq=read(adapter);assert aq['status']=='passed' and aq['source']==bind(__file__)
    pending=[]
    for p in (ROOT/'queue').glob('*.json'):
        s=read(checked(read(p)['spec']))
        if not (ROOT/'jobs'/s['id']/'receipt.json').exists():pending.append(s)
    totals=expenditure(ROOT)['all']
    forecast=dict(seconds=seconds,remaining_updates=target-start,recent_rates=rates[-3:],median_updates_per_second=rate,
        formula='ceil(1.25*remaining_successful_updates/median(last3 logged rates)+300seconds)',
        candidate_gpu_stage_hours=seconds/3600,candidate_cpu_core_hours_bound=(seconds+20)*5/3600,
        enrolled_remaining_gpu_bounds=sum(s['seconds'] for s in pending if s['gpu'])/3600,
        enrolled_remaining_cpu_bounds=sum((s['seconds']+20)*(s['threads']+1) for s in pending)/3600,
        note='Full reservations, not spending targets. Terminal charges and physical ceilings are rechecked by the scheduler. Not-yet-admitted dense scoring remains separately forecast after calibration.')
    assert totals[1]+seconds+20 < c['resources']['gpu_stage_hours_cap']*3600
    assert totals[0]+(seconds+20)*5 < (c['resources']['cpu_core_hours_cap']-8)*3600
    immutable(path,dict(status='registered',experiment_id='UC-B2-safe-resume-v2',created_utc=now(),
        scientific_registration=bind(parent),original_job=bind(folder/'receipt.json'),original_spec=bind(folder/'spec.json'),
        source=bind(__file__),sources=[bind(p) for p in sources],cell=name,identity=bind(out/'identity.json'),
        checkpoint=dict(**bind(retained),bytes=retained.stat().st_size),consumed_original_checkpoint_path=str(original),
        start_successful_updates=start,target_successful_updates=target,complete_state_fields=fields,
        preexisting_scientific_exports=preserved,resume_qualification=bind(qualification),adapter_qualification=bind(adapter),forecast=forecast,
        hypothesis='No changed scientific hypothesis. Finish the originally registered full horizon after an operational timeout, without restarting initialization, optimizer, schedule, sampler, exposure or learning curves.',
        retained_state='The input checkpoint has a hard link so the original rolling-checkpoint pruner cannot remove the registered continuation input. Physical inode bytes are counted once; later new checkpoints count normally.',
        controls='Original scientific source and identity remain byte-identical. Inject only resume_from into the existing qualified observed model factory. Full-state loading validates exact identity before taking a step. Original failed attempt and all occupancy remain charged.',
        stopping='One bounded exact-state continuation under a new execution identity. A further failure requires fresh review, never an automatic unchanged restart. No extension of the36hour batch or scientific update target.'))
    new_id=job_id+'-resume-v2'
    j=spec(new_id,MODULE+'.resume_fit_v2',['run',str(path)],threads=old['threads'],memory=old['memory_gib'],
        seconds=seconds,gpu=True,disk=max(.9,old['disk_gib']),fit=True,outputs=old['expected_outputs'],card=old['card'],
        experiment='UC-B2-safe-resume-v2',registration=path,sources=sources)
    j['priority']=25;j['disk_by_volume_gib']={'/data':j['disk_gib']};j['env']=old.get('env',{})
    enqueue(j)
    replaced=[]
    for p in sorted((ROOT/'queue').glob('*.json')):
        item=read(p)
        if not any(v.get('path')==str(folder/'receipt.json') for v in item['dependencies']):continue
        s=read(checked(item['spec']));assert not (ROOT/'jobs'/s['id']/'receipt.json').exists()
        state_path=ROOT/'jobs'/s['id']/'state.json'
        if state_path.exists():
            live=read(state_path);assert not (live['status']=='running' and (alive(live.get('controller',{})) or alive(live.get('child',{}))))
        retired=ROOT/'retired-queue'/p.name;assert not retired.exists();os.replace(p,retired)
        successor=dict(s,id=s['id']+'-resume-v2')
        deps=[dict(v,path=str(ROOT/'jobs'/new_id/'receipt.json')) if v.get('path')==str(folder/'receipt.json') else v for v in item['dependencies']]
        enqueue(successor,deps);replaced.append(dict(retired=bind(retired),successor=successor['id']))
    immutable(ROOT/'reports'/(name+'-resume-admission-v2.json'),dict(status='complete',registration=bind(path),job=new_id,
        dependencies_replaced=replaced,forecast=forecast,scientific_horizon_unchanged=True,created_utc=now()))
    print(json.dumps(dict(registration=str(path),job=new_id,forecast=forecast),indent=2))


def np_ceil(x):
    import math
    return math.ceil(x)


def run(path):
    r=read(path)
    for b in r['sources']:checked(b)
    assert read(checked(r['original_job']))['status']=='failed'
    parent=checked(r['scientific_registration']);identity=read(checked(r['identity']))
    checkpoint=checked({k:r['checkpoint'][k] for k in ['path','sha256']})
    original_factory=fits.observed_training.factory;original_immutable=fits.immutable
    out=SECONDARY/'fits'/r['cell'];fit_path=out/'fit.json'
    def record(target,value):
        if Path(target)==fit_path:
            for b in r['preexisting_scientific_exports']:checked(b)
            value=dict(value,execution_continuation=dict(registration=bind(path),original_job=r['original_job'],
                checkpoint=r['checkpoint'],start_successful_updates=r['start_successful_updates'],
                successful_updates_added=value['successful_updates']-r['start_successful_updates'],
                preexisting_scientific_exports_unchanged=True),
                fit_seconds_scope='Current resumed execution segment only. Cumulative GPU/CPU costs include the original failed stage and this successor in the resource ledger. Exposure/events/FLOP estimate cover the full scientific trajectory.')
        original_immutable(target,value)
    fits.observed_training.factory=resumed_factory(original_factory,checkpoint,identity)
    fits.immutable=record
    try:fits.run(r['cell'],str(parent))
    finally:
        fits.observed_training.factory=original_factory;fits.immutable=original_immutable


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
