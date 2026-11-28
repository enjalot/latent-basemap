"""Account for and recover work interrupted by the05:33 service restart."""
from .common import *
from .jobs import enqueue
from .scheduler_v3 import admission_lock,alive,source_snapshot,charged_cpu_seconds
import sys,subprocess

REG=ROOT/'registrations/operations-accounting-restart-recovery-v1.json'
AUDIT=ROOT/'audits/accounting-restart-v1'
END='2026-10-30T05:33:33.711713+00:00'
FIT='13-fit-openalex-A1000000-w1024-d2-s42-window500k-archive-order-v1-reader-v1'
CELL='openalex-A1000000-w1024-d2-s42-window500k'


def register():
    from . import native_support_score_cost_v4 as scorer,window_archive_reader as reader,resume_fit_v2 as resume
    import torch
    torch.set_num_threads(1);AUDIT.mkdir(parents=True,exist_ok=True)
    journal=subprocess.run(['journalctl','--user','-u','basemap-universality-capacity-batch2.service','--since','2026-10-30 05:32:00','--until','2026-10-30 05:34:00','--no-pager','-o','short-iso-precise'],check=True,capture_output=True,text=True).stdout
    assert '2026-10-30T05:33:33.711713+00:00' in journal and "KeyError: 'category'" in journal
    (AUDIT/'systemd-journal.txt').write_text(journal)
    records=[];sources=[str(__file__),str(scorer.__file__),str(reader.__file__),str(resume.__file__)]
    for p in sorted((ROOT/'jobs').glob('*/state.json')):
        state=read(p)
        if state['status']!='running' or (p.parent/'receipt.json').exists():continue
        if alive(state.get('controller',{})) or alive(state.get('child',{})):continue
        name=state['id'];assert name==FIT or (name.startswith('26-support-score-') and name.endswith('-cost-v4'))
        samples=[json.loads(x) for x in (p.parent/'resources.jsonl').read_text().splitlines()]
        assert samples and '2026-10-30T05:33:10'<=samples[-1]['utc']<'2026-10-30T05:33:13'
        assert not any(Path(x).exists() for x in state['spec']['expected_outputs'])
        oldstate=AUDIT/(name+'-state.json');immutable(oldstate,state)
        item=read(ROOT/'queue'/(name+'.json'));old=read(checked(item['spec']));assert old==state['spec']
        for b in [old['registration'],*old['source_bindings']]:checked(b)
        elapsed=(datetime.fromisoformat(END)-datetime.fromisoformat(state['started_utc'])).total_seconds()
        assert samples[-1]['elapsed_seconds']<=elapsed<old['seconds']
        records.append(dict(id=name,successor=name+'-restart-recovery-v1',state=bind(oldstate),spec=bind(p.parent/'spec.json'),
            samples=bind(p.parent/'resources.jsonl'),stdout=bind(p.parent/'stdout.log'),wall_upper_seconds=elapsed,
            cpu_upper_seconds=elapsed*(old['threads']+1),gpu_upper_seconds=elapsed if old['gpu'] else 0,item=item))
        sources += [b['path'] for b in old['source_bindings']]
    assert len(records)==10 and sum(x['id']==FIT for x in records)==1
    folder=SECONDARY/'fits'/CELL;identity=read(folder/'identity.json');checkpoint=folder/'ckpt-step2071.pt'
    ck=torch.load(checkpoint,map_location='cpu',weights_only=False);stats=ck['train_stats']
    assert ck['step_checkpoint'] and ck['card012_identity']==identity and stats['uc_safe_stop_requested']
    assert stats['positive_lr_optimizer_steps']==stats['uc_last_counted_update']==2071
    assert stats['nonfinite_gradient_skips']==stats['nonfinite_loss_skips']==0
    fields=['model','optimizer','scheduler','scaler','torch_rng','cuda_rng','loader_gen','loader_perm','loader_pos_idx','loader_batch_no','loader_rank_of_node','loader_node_at_rank','rankneg_scale','train_stats']
    assert all(k in ck for k in fields)
    for k,v in stats['uc_exposure'].items():assert int(v.sum())==stats['uc_positive_pair_events' if k.startswith('positive') else 'uc_negative_pair_events']
    retained=ROOT/'resume-inputs'/CELL/'service-restart-2071.pt.input';retained.parent.mkdir(parents=True,exist_ok=True);assert not retained.exists();os.link(checkpoint,retained)
    assert sha(retained)==sha(checkpoint)
    qualification=PREV/'reports/training-observation-v2.json';q=read(qualification)
    assert q['bitwise_resume_weights_equal'] and q['exposure_resume_equal']
    sources=list(dict.fromkeys(sources));mapping={v['id']:v['successor'] for v in records}
    with admission_lock(ROOT):
        immutable(REG,dict(status='registered',experiment_id='UC-B2-accounting-restart-recovery-v1',created_utc=now(),
            sources=[bind(p) for p in sources],journal=bind(AUDIT/'systemd-journal.txt'),corrected_accounting=bind(ROOT/'accounting/h7-h8-and-dependency-review-v1.json'),
            cause='A new180CPU-second preparation entry omittedcategory/card. Progress aggregation raisedKeyError; systemd KillMode=control-group terminated nine scoring workers and one sampler fit. The accounting metadata was corrected with the charge unchanged. This was an agent operational error, not scientific evidence.',
            interrupted=records,termination_upper_utc=END,
            accounting='No raw wait4 CPU receipt survived. Charge each interrupted stage by its affinity threads+one controller for the full start-to-first-restart upper interval; GPU-stage occupancy uses the same conservative interval. Preserve sampled resource evidence and explicitly unknown returncode. Do not charge the unused full runtime reservation as actual work.',
            score_recovery='One new execution identity per interrupted score, same exact numerical code, rosters, scientific gates and already-admitted v4wall bound. New calibration receipt filename avoids overwriting pre-interruption evidence. A genuine cost-gate failure is not retried by this recovery.',
            fit_recovery=dict(cell=CELL,identity=bind(folder/'identity.json'),scientific_registration=identity['registration'],checkpoint=bind(retained),
                checkpoint_bytes=retained.stat().st_size,complete_state_fields=fields,start_successful_updates=2071,target_successful_updates=323102,schedule_horizon=650874,
                resume_qualification=bind(qualification),same_bound_seconds=3450,
                forecast='Same3450s original bound; observed pre-interruption131updates/s gives ceil(1.25*321031/131+300)=3364seconds. Original optimizer/RNG/loader/exposure/schedule retained; no fresh initialization.'),
            stopping='One bounded operational continuation for this external interruption, with all prior spending charged. No extra scientific tuning or automatic cost-bound enlargement. Other completed outcomes and unrelated jobs are preserved.'))
        # Retire receipt-dependent consumers before creating recovered terminal
        # receipts, so partial analyses cannot mistake interruption for finality.
        children=[]
        for p in sorted((ROOT/'queue').glob('*.json')):
            item=read(p);replacements={str(ROOT/'jobs'/old/'receipt.json'):str(ROOT/'jobs'/new/'receipt.json') for old,new in mapping.items()}
            if not any(d['path'] in replacements for d in item['dependencies']):continue
            old=read(checked(item['spec']));assert not (ROOT/'jobs'/old['id']/'receipt.json').exists()
            statepath=ROOT/'jobs'/old['id']/'state.json'
            if statepath.exists():
                st=read(statepath);assert not (st['status']=='running' and (alive(st.get('child',{})) or alive(st.get('controller',{}))))
            os.replace(p,ROOT/'retired-queue'/p.name)
            child=dict(old,id=old['id']+'-restart-recovery-v1')
            deps=[dict(d,path=replacements[d['path']]) if d['path'] in replacements else d for d in item['dependencies']]
            children.append((child,deps))
        after=source_snapshot(ROOT)
        for v in records:
            old=read(checked(v['spec']));state=read(checked(v['state']));before=read(state['source_snapshot_before']['path'])
            changed=sorted(p for p in before['files'].keys()|after['files'].keys() if before['files'].get(p)!=after['files'].get(p))
            bound={b['path'] for b in old['source_bindings']};assert not any(str(REPO/p) in bound for p in changed)
            receipt=dict(id=v['id'],status='failed',reason='External service restart after accounting-schema error; recovered terminal receipt.',
                recovered_receipt=True,recovery_registration=bind(REG),returncode=None,returncode_scope='Unknown: scheduler terminated with its service cgroup.',
                started_utc=state['started_utc'],ended_utc=END,wall_seconds=v['wall_upper_seconds'],wall_seconds_scope='Conservative start-to-first-successful-service-restart upper bound.',
                cpu_seconds=v['cpu_upper_seconds'],charged_cpu_seconds=v['cpu_upper_seconds'],cpu_measurement='Unavailable; conservative affinity+controller upper charge, not measured CPU.',
                gpu_stage_seconds=v['gpu_upper_seconds'],expected_outputs=old['expected_outputs'],log=str(ROOT/'jobs'/v['id']/'stdout.log'),spec_sha256=state['spec_sha256'],
                source_snapshot_before=state['source_snapshot_before'],source_snapshot_after={k:x for k,x in after.items() if k!='files'},source_files_changed_during_job=changed)
            immutable(ROOT/'jobs'/v['id']/'receipt.json',receipt)
            write(ROOT/'jobs'/v['id']/'state.json',dict(state,status='failed',reason=receipt['reason'],updated_utc=now(),recovery_registration=bind(REG)))
            path=ROOT/'queue'/(v['id']+'.json');os.replace(path,ROOT/'retired-queue'/path.name)
        # Terminal charges replace prior outstanding reservations exactly once.
        from .density_cache_retirement import forecast
        new=sum((read(checked(v['spec']))['seconds']+20)*(read(checked(v['spec']))['threads']+1) for v in records)
        bounds=forecast(new)
        for v in records:
            old=read(checked(v['spec']));action='fit' if v['id']==FIT else 'score'
            job=dict(old,id=v['successor'],registration=bind(REG),source_bindings=[bind(p) for p in sources],
                argv=[PYTHON,'-m',MODULE+'.accounting_restart_recovery',action,v['id']])
            enqueue(job,v['item']['dependencies'])
        for job,deps in children:enqueue(job,deps)
        immutable(AUDIT/'enrollment.json',dict(status='complete',registration=bind(REG),forecast=bounds,
            interrupted_cpu_upper_seconds=sum(v['cpu_upper_seconds'] for v in records),interrupted_gpu_upper_seconds=sum(v['gpu_upper_seconds'] for v in records),
            successor_jobs=list(mapping.values()),rewired_consumers=[j['id'] for j,d in children],created_utc=now()))
    print(json.dumps(read(AUDIT/'enrollment.json'),indent=2))


def registry():
    r=read(REG)
    for b in r['sources']:checked(b)
    return r


def score(old_job):
    from . import native_support_score_cost_v4 as scorer,native_support_evaluate as evaluation
    r=registry();entry=next(v for v in r['interrupted'] if v['id']==old_job);old=read(checked(entry['spec']))
    assert old_job!=FIT;ds,pop,model=old['argv'][-3:]
    previous=evaluation.immutable
    def write_record(path,value):
        path=Path(path)
        if path.name.endswith('-cost-admission-v4.json'):
            path=path.with_name(path.name.replace('-cost-admission-v4.json','-cost-admission-restart-recovery-v1.json'))
        previous(path,dict(value,interruption_recovery_registration=bind(REG)))
    evaluation.immutable=write_record
    try:scorer.score(ds,pop,model)
    finally:evaluation.immutable=previous


def fit(old_job):
    from . import fits,window_archive_reader as reader,resume_fit_v2 as resume
    r=registry();assert old_job==FIT;f=r['fit_recovery'];identity=read(checked(f['identity']));checkpoint=checked(f['checkpoint'])
    factory=fits.observed_training.factory;writer=fits.immutable
    fits.observed_training.factory=resume.resumed_factory(factory,checkpoint,identity)
    def record(path,value):
        if Path(path)==SECONDARY/'fits'/CELL/'fit.json':
            value=dict(value,execution_continuation=dict(registration=bind(REG),checkpoint=f['checkpoint'],start_successful_updates=2071,
                successful_updates_added=value['successful_updates']-2071,reason='Exact-state recovery after service interruption; original cost remains charged.'))
        writer(path,value)
    fits.immutable=record
    try:reader.run()
    finally:fits.observed_training.factory=factory;fits.immutable=writer


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
