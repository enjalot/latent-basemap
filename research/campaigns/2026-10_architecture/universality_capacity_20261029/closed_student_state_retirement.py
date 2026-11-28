"""Retire completed student execution state and reference caches with exact evidence."""
from .common import *
from . import chart_capacity_work_register as budgets
from .completed_state_retirement import open_consumers
from .closed_affine_cache_retirement import sync
from .scheduler_v3 import admission_lock, alive
from .jobs import spec, enqueue
import numpy as np
import sys
import time

REG=ROOT/'registrations/operations-closed-student-state-v1.json'
FOLDER=ROOT/'retentions/closed-student-state-v1'
OUTPUT=FOLDER/'complete.json'
ENROLLED=ROOT/'audits/closed-student-state-enrollment-v1.json'
JOB='04-retire-closed-student-state-v1'


def consumers():
    terminal=[];independent=[]
    for p in sorted((ROOT/'queue').glob('*.json')):
        j=read(checked(read(p)['spec']));rp=ROOT/'jobs'/j['id']/'receipt.json'
        if rp.exists():
            r=read(rp);assert r['status'] in ('complete','failed')
            state=rp.parent/'state.json'
            if state.exists():
                v=read(state);assert not alive(v.get('child',{})) and not alive(v.get('controller',{}))
            terminal.append(bind(rp));continue
        if j['id']==JOB:
            continue
        assert j['id'].startswith('74-full-window-lookup-'), 'Unknown unfinished consumer '+j['id']
        assert j['registration']==bind(ROOT/'registrations/hierarchy-full-window-lookup-v1.json')
        assert j['argv'][2]==MODULE+'.full_window_lookup'
        independent.append(dict(spec=read(p)['spec'],reason='Reviewed H36 uses H24 native fits, H27 full hashes, retained native coordinates and H28 index code. No H21/H23/H25 student checkpoint or predicted reference cache is read.'))
    return dict(terminal_receipts=terminal,independent_unfinished=independent,
        future_consumers='Proposed objective/depth studies start new fits from the fixed rule; they use retained H25 labels, normalization, inference weights, profiles and explicit query retention. No old optimizer or student reference cache is required. Future restoration requires separate admission.')


def register():
    assert not REG.exists();items=[];evidence=[];folders=[]
    for ds in ('openalex','monet'):
        for rel in ('dense-chart-projector-v1','chart-capacity-work-v1/small_long','chart-capacity-work-v1/wide_short','chart-supervision-v1/broad_supervision'):
            d=ROOT/'hierarchy'/ds/rel;folders.append(d)
            projection=d/'projection.json';v=read(projection);assert v['status']=='complete'
            name=ds+'-'+rel.replace('/','-')
            items.append(dict(name=name+'-references',kind='completed_student_reference_cache',original=v['arrays'],manifest=bind(projection),
                retained_path=str(FOLDER/(name+'-queries.npz'))))
            if rel!='dense-chart-projector-v1':
                p=d/'fit-attempt.json';v=read(p);fit=read(checked(v['fit']))
                assert v['scientific_status']=='complete' and fit['status']=='complete'
                checked(fit['weights'])
                items.append(dict(name=name+'-optimizer',kind='completed_student_optimizer_state',original=v['optimizer_checkpoint'],
                    manifest=bind(p),fit=v['fit'],weights=fit['weights'],retained_path=str(FOLDER/(name+'-rng.npz'))))
    originals={i['original']['path'] for i in items};assert len(originals)==14
    for i in items:
        p=checked(i['original']);st=p.stat();assert p.is_relative_to(ROOT) and not p.is_symlink() and st.st_nlink==1
        i.update(bytes=st.st_size,allocated_bytes=st.st_blocks*512)
    for d in folders:
        for p in sorted(d.rglob('*')):
            if p.is_file() and str(p) not in originals:
                evidence.append(bind(p))
    assert not open_consumers(originals)
    paths=[__file__,str(RUNTIME/'common.py'),str(RUNTIME/'completed_state_retirement.py'),
        str(RUNTIME/'closed_affine_cache_retirement.py'),budgets.__file__,str(RUNTIME/'jobs.py'),
        str(RUNTIME/'scheduler_v3.py'),str(RUNTIME/'operational.py')]
    stage=dict(id=JOB,action='retire',seconds=300,threads=2,memory=4,disk=.006,gpu=False,fit=False)
    with admission_lock(ROOT):
        proof=consumers();f=budgets.forecast([stage]);assert not budgets.failures(f),budgets.failures(f)
        immutable(REG,dict(status='registered',experiment_id='UC-B2-closed-student-state-v1',created_utc=now(),
            campaign=bind(ROOT/'operational-contract-v2.json'),sources=[bind(p) for p in paths],items=items,retained_evidence=evidence,
            consumer_proof=proof,stage=stage,forecasts=f,
            authorization='Owner authorized cleanup of repeatable research assets no longer directly needed. All consuming H21/H23/H25 stages are terminal. Proposed new objective/depth fits use existing final inference models, training labels and scientific profiles; remaining H36 is independent.',
            controls='Preserve all final model tensors, targets, normalization, roles, learning curves, per-query profiles, diagnostics and nonreference prediction members. Verify every checkpoint model equals retained inference weights exactly, checkpoint update equals completed fit, and retain RNG/scalar/group metadata plus full optimizer tensor hashes. For each reference cache, retain all nonreference members exactly and record every member hash/dtype/shape. Synchronize a complete intent and retained artifacts before unlink.',
            consequence='Not lossless archival. Immediate optimizer continuation and eight original reference-cache NPZ containers are relinquished. Final inference models and scientific evidence remain available. Original serialized bytes are not promised reproducible. A future reconstruction or fit replay requires new resource admission; none is authorized by this operation.',
            stopping='One 300s CPU2 stage, 4GiB RAM and .006GiB retained/temporary storage. Stop before unlink on unknown/open consumer, input mismatch, model mismatch or incomplete retention. Credit no reclaimed bytes until completion. No automatic transaction replay.'))
        j=spec(JOB,MODULE+'.closed_student_state_retirement',['run'],threads=2,memory=4,seconds=300,disk=.006,outputs=[OUTPUT],
            card='shared',experiment='UC-B2-closed-student-state-v1',registration=REG,sources=paths,category='preparation')
        enqueue(j,[dict(path=str(ENROLLED),status='complete')])
        immutable(ENROLLED,dict(status='complete',registration=bind(REG),created_utc=now()))
    immutable(ROOT/'accounting/closed-student-state-preparation-v1.json',dict(category='preparation',card='shared',cpu_seconds=90.,gpu_stage_seconds=0.,
        scope='Identify only terminal student states/caches, retained-model consumers and future dependency requirements; source and storage review before enrollment.',created_utc=now()))
    print(json.dumps(dict(registration=bind(REG),files=len(items),gross_gib=sum(i['allocated_bytes'] for i in items)/GIB,forecast=f),indent=2))


def array_record(v):
    return dict(dtype=str(v.dtype),shape=list(v.shape),sha256=hashlib.sha256(v.tobytes()).hexdigest())


def run():
    start=time.monotonic();r=read(REG)
    for b in r['sources']:
        checked(b)
    for b in r['retained_evidence']:
        checked(b)
    names={i['original']['path'] for i in r['items']};assert not open_consumers(names);consumers()
    FOLDER.mkdir(parents=True,exist_ok=True);items=[];retained=[]
    import torch
    torch.set_num_threads(2)
    for i in r['items']:
        p=checked(i['original']);assert p.stat().st_size==i['bytes'] and p.stat().st_nlink==1 and not p.is_symlink()
        dest=Path(i['retained_path']);item=dict(i)
        if i['kind']=='completed_student_reference_cache':
            members=[];kept={}
            with np.load(p) as arrays:
                refs=[k for k in arrays.files if k.startswith('reference_')]
                assert refs and all(k in ('reference_d2','reference_d3') for k in refs)
                for k in arrays.files:
                    v=arrays[k];isref=k in refs
                    assert not isref or (v.shape[0]==1000000 and v.shape[1] in (2,3))
                    members.append(dict(name=k,**array_record(v),policy='retire_reference' if isref else 'retain_member'))
                    if not isref:
                        kept[k]=v
            np.savez_compressed(dest,**kept)
            with np.load(dest) as check:
                assert set(check.files)==set(kept)
                for k,v in kept.items():
                    assert check[k].dtype==v.dtype and np.array_equal(check[k],v)
            item.update(members=members,retained_queries=bind(dest),regeneration=dict(
                availability='Original full NPZ unavailable; every nonreference member retained exactly. No scientific profile or final model is removed.',
                recipe='Separately admit original bound student projection with retained final models/source/roles; verify every generated reference content hash and retained query member. Original serialization bytes are not guaranteed.',
                future_gpu_stage_seconds_bound=900,future_cpu_core_hours_bound=920*5/3600,memory_gib=12,disk_gib=.025,new_replay_authorized=False))
        else:
            f=read(checked(i['fit']));c=torch.load(p,map_location='cpu',weights_only=False)
            weights=torch.load(checked(i['weights']),map_location='cpu',weights_only=True)
            assert c['step']==c['horizon']==f['successful_updates'] and set(c['model'])==set(weights)
            assert all(torch.equal(c['model'][k],weights[k]) for k in weights)
            assert c['normalization']==f['normalization'] and c['targets']==f['targets']
            model={k:array_record(v.numpy()) for k,v in weights.items()}
            optimizer={str(k):{name:array_record(value.numpy()) if torch.is_tensor(value) else value for name,value in state.items()}
                for k,state in c['optimizer']['state'].items()}
            rng=c['rng'].numpy();np.savez_compressed(dest,rng=rng)
            with np.load(dest) as a:
                assert a['rng'].dtype==rng.dtype and np.array_equal(a['rng'],rng)
            receipts=[]
            for rp in (ROOT/'jobs').glob('*/receipt.json'):
                sp=read(rp.parent/'spec.json')
                if sp.get('is_fit') and str(p.parent/'fit-attempt.json') in sp['expected_outputs']:
                    receipts.append(bind(rp))
            item.update(checkpoint_step=c['step'],checkpoint_horizon=c['horizon'],model_tensors=model,optimizer_tensors=optimizer,
                optimizer_parameter_groups=c['optimizer']['param_groups'],checkpoint_registration=c['registration'],
                normalization=c['normalization'],targets=c['targets'],retained_rng=bind(dest),final_inference_weights_exact=True,
                prior_fit_receipts=receipts,regeneration=dict(
                    availability='Final inference weights remain exact; original optimizer state and immediate exact continuation are unavailable. RNG and state tensor hashes are retained.',
                    recipe='A future fit replay needs a separately admitted execution identity using the frozen initial rule, labels, sampling RNG, schedule and update horizon; verify final model/optimizer tensors and curves. Original serialized bytes and historical timing are not guaranteed.',
                    prior_gpu_stage_seconds=sum(read(checked(b)).get('gpu_stage_seconds',0) for b in receipts),new_replay_authorized=False))
        sync(dest);retained.append(bind(dest));items.append(item)
    assert sum(Path(b['path']).stat().st_blocks*512 for b in retained)<.006*GIB
    proof=consumers();assert not open_consumers(names)
    for i in items:
        checked(i['original'])
    intent=FOLDER/'intent.json';immutable(intent,dict(status='verified_ready_for_retirement',registration=bind(REG),items=items,
        verified_retained_evidence=[*r['retained_evidence'],*retained],consumer_proof=proof,created_utc=now()))
    sync(intent);sync(FOLDER)
    for i in items:
        p=Path(i['original']['path']);p.unlink();sync(p.parent)
    gross=sum(i['allocated_bytes'] for i in items);new=sum(Path(b['path']).stat().st_blocks*512 for b in retained)
    immutable(OUTPUT,dict(status='complete',registration=bind(REG),intent=bind(intent),retired_artifacts=items,
        verified_retained_evidence=[*r['retained_evidence'],*retained],lossless_archive=False,immediate_optimizer_continuation_available=False,
        final_inference_models_preserved=True,nonreference_members_preserved=True,scientific_profiles_changed=False,
        allocated_bytes_reclaimed=gross,retained_allocated_bytes=new,net_allocated_bytes_reclaimed=gross-new,
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    sync(OUTPUT);sync(FOLDER)


if __name__=='__main__':
    globals()[sys.argv[1]]()
