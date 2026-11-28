"""Explicit retirement of completed, reconstructible execution/cache state.

This operation is not lossless archival. Scientific models, curves, per-query
results, source truth, directed KNN evidence and fuzzy graphs stay available.
"""
from .common import *
from .jobs import spec,enqueue
from .scheduler_v3 import admission_lock,alive
import sys
import zipfile
import shutil

REG=ROOT/'registrations/operations-completed-state-retirement-v1.json'
FOLDER=ROOT/'retentions/completed-state-v1'
OUT=FOLDER/'complete.json'
FIT_NAMES=[f'{ds}-{suffix}' for ds in ('openalex','monet') for suffix in (
    'A4000000-w1024-d3-s42','coverage1000000-w1024-d2-s42','A1000000-w1024-d2-s42-window500k')]


def entry(binding,kind,evidence,regeneration):
    b={k:binding[k] for k in ('path','sha256')};p=checked(b)
    assert p.is_relative_to(ROOT) and not p.is_symlink()
    st=p.stat();assert st.st_nlink==1, f'Unexpected remaining hardlink: {p}'
    return dict(original=b,bytes=st.st_size,allocated_bytes=st.st_blocks*512,
                kind=kind,evidence=evidence,regeneration=regeneration)


def consumer_proof():
    """Registered consumers of retired projections/final state must be terminal."""
    receipts=[];failed=[]
    for p in (ROOT/'queue').glob('*.json'):
        j=read(checked(read(p)['spec']));args=' '.join(j['argv'])
        relevant=('native_support' in args or 'training-observation-d3' in j['id'] or
                  any(name in args for name in FIT_NAMES) or 'resume_input_storage' in args)
        if not relevant:continue
        rp=ROOT/'jobs'/j['id']/'receipt.json';r=read(rp)
        assert r['status'] in ('complete','failed')
        sp=rp.parent/'state.json'
        if sp.exists():
            s=read(sp)
            assert not alive(s.get('controller',{})) and not alive(s.get('child',{})),j['id']
        receipts.append(bind(rp))
        if r['status']=='failed':failed.append(j['id'])
    return dict(terminal_receipts=sorted(receipts,key=lambda b:b['path']),failed_stage_ids=sorted(failed),
        unresolved='The OpenAlex4M/fixed1M/2D/all-anchor H6 cost-limited cell remains unresolved. Its original profile is not recreated or silently dropped; optional future scoring requires separately admitted projection regeneration.')


def open_consumers(paths):
    """Exclude this verifier; detect any other open descriptor/mapping by path."""
    names=set(map(str,paths));found=[]
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit() or int(proc.name)==os.getpid():continue
        try:
            for fd in (proc/'fd').iterdir():
                try:
                    target=os.readlink(fd)
                    if target in names:found.append(dict(pid=int(proc.name),path=target,kind='open_fd'))
                except OSError:pass
            for line in (proc/'maps').read_text().splitlines():
                fields=line.split(None,5)
                if len(fields)==6 and fields[5] in names:found.append(dict(pid=int(proc.name),path=fields[5],kind='mapping'))
        except (OSError,PermissionError):continue
    return found


def register():
    from .capacity_dimension import forecast
    roster=[];aliases=[];retained=[]
    for name in FIT_NAMES:
        fp=SECONDARY/'fits'/name/'fit.json';f=read(fp);assert f['status']=='complete'
        ap=ROOT/'archives'/f'{name}.json';a=read(ap);assert a['status']=='complete' and a['lossless_verified']
        kept=[bind(fp),f['exposure_counts'],*f['curves'],*[{k:b[k] for k in ('path','sha256')} for b in f['inference_models'].values()]]
        for b in kept:checked(b)
        retained.extend(kept)
        relevant=[]
        for rp in (ROOT/'jobs').glob('*/receipt.json'):
            j=read(rp.parent/'spec.json')
            if j['is_fit'] and name in ' '.join(j['argv']):relevant.append(read(rp).get('gpu_stage_seconds',0))
        roster.append(entry(a['archive'],'completed_optimizer_state',[bind(ap),bind(fp)],dict(
            availability='Full optimizer/RNG/loader/exposure snapshot will be unavailable. Immediate exact continuation is relinquished; inference and scientific evaluation remain available.',
            recipe='Replay this bound scientific fit recipe under a NEW execution/output identity, using retained source/role/fuzzy graph and pinned numerical code. Compare retained model/exposure/curve identities. Original serialized checkpoint bytes are not promised; historical timing/metadata can differ.',
            prior_fit_gpu_stage_seconds_including_failures=sum(relevant),new_replay_authorized=False,
            admission='A future replay needs a new resource forecast and registration; no automatic restoration or replication is queued.')))
        aliases.append(dict(original={k:a['original'][k] for k in ('path','sha256')},container={k:a['archive'][k] for k in ('path','sha256')},prior_archive=bind(ap)))
    for filename,kind in (('resume-inputs-solid-v1.json','superseded_resume_inputs'),('qualification-d3-solid-v1.json','synthetic_qualification_state')):
        p=ROOT/'archives'/filename;r=read(p);assert r['status']=='complete' and r['lossless_verified']
        if kind=='synthetic_qualification_state':
            qualification=ROOT/'reports/training-observation-d3-v1.json';q=read(qualification)
            assert q['bitwise_observation_weights_equal'] and q['bitwise_resume_weights_equal'] and q['exposure_resume_equal']
            retained.append(bind(qualification))
            regen=dict(recipe='Re-execute the bound synthetic width2048/native3D fixture with its fixed source, seed and128-update full/prefix/resume protocol in a NEW output namespace.',
                prior_gpu_stage_seconds=12.2864,prior_cpu_seconds=13.515,
                future_bound_gpu_seconds=300,future_cpu_core_hours_bound=320*5/3600,
                availability='Original checkpoint/export bytes unavailable; original equality results and hashes remain. Numerical state reproduction can be checked, but identical serialized bytes are unproved.',new_replay_authorized=False)
        else:regen=dict(recipe='Old coverage interruption inputs are superseded by completed final fits. Reconstructing these exact historical states would require replay of the pinned fit to the recorded update with its exact interruption/schedule history.',
            availability='Historical direct restart-state inspection and immediate restart at these old points are relinquished. Final weights, full exposure/curves and all original interruption evidence remain.',
            exact_original_serialized_bytes_proved_reproducible=False,new_replay_authorized=False)
        roster.append(entry(r['archive'],kind,[bind(p)],regen))
        for f in r['files']:aliases.append(dict(original={k:f['original'][k] for k in ('path','sha256')},container={k:r['archive'][k] for k in ('path','sha256')},prior_archive=bind(p)))
    rp=ROOT/'registrations/operations-accounting-restart-recovery-v1.json';recovery=read(rp)
    b=recovery['fit_recovery']['checkpoint'];assert (SECONDARY/'fits'/FIT_NAMES[2]/'fit.json').exists()
    roster.append(entry(b,'superseded_sampler_restart_input',[bind(rp)],dict(
        availability='The2071-update interruption input is superseded by the completed323102-update scientific prefix. Original restart receipt, identity, state checks, charges and final scientific artifacts remain.',
        recipe='Future reconstruction requires a new registered replay of the original fixed recipe to2071; exact historical serialized bytes are unproved.',new_replay_authorized=False)))
    name='openalex-A4000000-w1024-d3-s42';p=SECONDARY/'density'/name/'complete.json';v=read(p)
    scores=sorted((ROOT/'density-scores').glob(name+'-*.json'));comparisons=sorted((ROOT/'reports').glob('density-contrast-'+name+'-*.json'))
    tiers=read(PREV/'data/openalex/density-truth-v1/complete.json')['records']
    assert len(scores)==len(comparisons)==len(tiers)
    expected={name+'-'+v['policy']+'-r'+str(v['references'])+'.json' for v in tiers.values()}
    assert {x.name for x in scores}==expected
    assert {x.name.removeprefix('density-contrast-') for x in comparisons}==expected
    for x in scores:
        z=read(x);assert z['status']=='complete'
        for b in z['per_query'].values():checked(b);retained.append(b)
    assert all(read(x)['status']=='complete' for x in comparisons)
    roster.append(entry(v['serving_coordinates'],'completed_serving_coordinate_cache',[bind(p),*[bind(x) for x in scores+comparisons]],dict(
        recipe='Separately registered replay of the bound density.project CPU-FP32/fixed4096 procedure into a fresh path; verify original source/chunk/model/role/query identities and full coordinate SHA.',
        original_full_sha_check_required=True,prior_wall_seconds=v['elapsed_seconds'],future_wall_bound_seconds=3000,
        future_cpu_core_hours_bound=3020*9/3600,disk_gib=.24,memory_gib=16,new_replay_authorized=False)))
    for ds in ('openalex','monet'):
        p=ROOT/'hierarchy'/ds/'support-scale-v1/projection.json';v=read(p)
        for k in ('preparation','registration','execution_registration'):checked(v[k]);retained.append(v[k])
        original=checked(v['arrays']);members=[]
        with zipfile.ZipFile(original) as z:
            for info in z.infolist():
                if info.filename.startswith('reference_d'):continue
                assert '/' not in info.filename and info.filename.endswith('.npy')
                members.append(dict(name=info.filename,bytes=info.file_size,zip_crc32=info.CRC))
        assert len(members)==11
        item=entry(v['arrays'],'completed_H6_reference_coordinate_cache',[bind(p)],dict(
            recipe='Separately registered replay of native_support_fast.project with retained preparation, native fits, exact selection qualification, source roles/embeddings and same GPU arithmetic; preserve original manifest, verify every generated NPY member and original whole-file hash if serialization reproduces it.',
            availability='Original projection NPZ unavailable. Its11 nonreference members are retained byte-for-byte in separate NPY files. Six4M reference-coordinate arrays are reproducible caches; all per-query scores/truth, fitted coordinates and source identities remain.',
            future_gpu_stage_seconds_bound=4800,future_cpu_core_hours_bound=4820*5/3600,disk_gib=.30,memory_gib=28,new_replay_authorized=False))
        item['retained_members']=members;item['dataset']=ds;roster.append(item)
    proof=consumer_proof()
    assert not open_consumers([v['original']['path'] for v in roster])
    bounds=forecast([dict(seconds=600,threads=2,gpu=False)])
    with admission_lock(ROOT):
        immutable(REG,dict(status='registered',experiment_id='UC-B2-completed-state-retirement-v1',created_utc=now(),sources=[bind(__file__),bind(REPO/'experiments/universality_capacity_20261029/common.py')],
            authorization='Owner explicitly requested cleanup of repeatable assets not directly needed by this campaign. Completed execution states/caches are traded for two new cross-dataset global-capacity investigations. No unrelated owner artifacts are changed.',
            scope='Preserve every scientific inference model, exposure/learning curve, profile/per-query outcome, source truth, source selector, directed KNN evidence, fuzzy graph, protected role and bound original manifest. No active job input is retired.',
            lossless_archive=False,immediate_continuation_relinquished=True,original_serialized_state_regeneration_guaranteed=False,
            roster=roster,unavailable_original_aliases=aliases,retained_evidence=list({(b['path'],b['sha256']):b for b in retained}.values()),
            proof=proof,forecast=bounds,extraction_disk_gib=.04,wall_seconds_bound=600,
            retained_qualification='The original pass/fail result and exact equality checks remain historical evidence. Full raw fixture snapshots cannot be re-inspected after retirement; the12.29-second controlled fixture may be re-executed under a fresh admitted identity.',
            stopping='Verify every original file and retained dependency before removal; write a complete intent and extracted-member SHA ledger first. Fail closed on missing/changed input or live consumer. No GPU replay and no automatic regeneration.'))
        j=spec('05-retire-completed-state-v1',MODULE+'.completed_state_retirement',['run'],threads=2,memory=2,seconds=600,disk=.04,
            outputs=[OUT],card='shared',experiment='UC-B2-completed-state-retirement-v1',registration=REG,sources=[__file__,REPO/'experiments/universality_capacity_20261029/common.py'],category='preparation')
        enqueue(j)
    print(json.dumps(dict(files=len(roster),allocated_bytes_before_extraction=sum(v['allocated_bytes'] for v in roster),forecast=bounds),indent=2))


def run():
    from .scheduler import campaign_disk_used
    r=read(REG)
    for b in r['sources']:checked(b)
    assert consumer_proof()==r['proof']
    for b in r['retained_evidence']:checked(b)
    paths=[v['original']['path'] for v in r['roster']];assert not open_consumers(paths)
    intent=FOLDER/'intent.json';FOLDER.mkdir(parents=True,exist_ok=True)
    if not intent.exists():
        for item in r['roster']:
            p=checked(item['original']);assert p.stat().st_size==item['bytes'] and p.stat().st_nlink==1
        extracted=[]
        for item in r['roster']:
            if 'retained_members' not in item:continue
            folder=FOLDER/('h6-'+item['dataset']);folder.mkdir(exist_ok=True)
            with zipfile.ZipFile(item['original']['path']) as z:
                for member in item['retained_members']:
                    dest=folder/member['name'];temp=dest.with_suffix('.tmp')
                    with z.open(member['name']) as a,temp.open('wb') as b:shutil.copyfileobj(a,b,8*1024**2)
                    assert temp.stat().st_size==member['bytes']
                    h=hashlib.sha256()
                    with z.open(member['name']) as a:
                        for block in iter(lambda:a.read(8*1024**2),b''):h.update(block)
                    assert sha(temp)==h.hexdigest();os.replace(temp,dest)
                    extracted.append(dict(original_container=item['original'],member=member['name'],retained=bind(dest),bytes=dest.stat().st_size,byte_identical=True))
        immutable(intent,dict(status='verified_before_retirement',registration=bind(REG),extracted=extracted,roster=r['roster'],
            before_allocated_bytes=campaign_disk_used(ROOT),verified_utc=now()))
    planned=read(intent);assert planned['registration']==bind(REG)
    for member in planned['extracted']:checked(member['retained'])
    assert not open_consumers(paths)
    for item in r['roster']:
        p=Path(item['original']['path'])
        if p.exists():checked(item['original']);p.unlink()
    assert all(not Path(p).exists() for p in paths)
    immutable(OUT,dict(status='complete',registration=bind(REG),intent=bind(intent),lossless_archive=False,
        retired_artifacts=r['roster'],unavailable_original_aliases=r['unavailable_original_aliases'],retained_members=planned['extracted'],
        verified_retained_evidence=r['retained_evidence'],retired_allocated_bytes=sum(v['allocated_bytes'] for v in r['roster']),
        retained_member_allocated_bytes=sum(Path(v['retained']['path']).stat().st_blocks*512 for v in planned['extracted']),
        after_campaign_allocated_bytes=campaign_disk_used(ROOT),immediate_exact_continuation_available=False,
        scientific_outcomes_changed=False,original_full_serialized_state_recreation_guaranteed=False,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
