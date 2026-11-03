"""Two-phase retirement of consumed4M caches, retaining exact1M/query members."""
from .common import *
from . import capacity_dimension
from .completed_state_retirement import open_consumers
from .jobs import spec,enqueue
from .scheduler_v3 import admission_lock,campaign_disk_used
from .operational import contract
import numpy as np
import sys,time,shutil


def regpath(phase):return ROOT/f'registrations/operations-closed-chart-retirement-{phase}-v1.json'
def folder(phase):return ROOT/f'retentions/closed-charts-{phase}-v1'
def output(phase):return folder(phase)/'complete.json'
def enrolled(phase):return ROOT/f'audits/closed-chart-retirement-{phase}-enrolled-v1.json'
def jobid(phase):return f'04-retire-closed-charts-{phase}-v1'


def consumer_proof(own):
    terminal=[];independent=[]
    for p in (ROOT/'queue').glob('*.json'):
        j=read(checked(read(p)['spec']));rp=ROOT/'jobs'/j['id']/'receipt.json'
        if rp.exists():terminal.append(bind(rp));continue
        if j['id']==own:continue
        assert j['id'].startswith('54-full-window-'),f'Unreviewed unfinished consumer {j["id"]}'
        assert j['argv'][2]==MODULE+'.full_window_population' and j['argv'][3] in ('run','compare')
        independent.append(dict(spec=read(p)['spec'],reason='Reviewed H22context reads H14d2 overview andH20 dense coordinates; no H14d3/H18 fullcoordinate payload. Boundsourcecode andinputmanifest preserved.'))
    return dict(terminal_receipts=terminal,independent_unfinished=independent)


def register(phase):
    assert phase in ('h14','h18');reg=regpath(phase);assert not reg.exists()
    if phase=='h18':assert read(output('h14'))['status']=='complete'
    paths=[str(__file__),str(RUNTIME/'common.py'),str(RUNTIME/'completed_state_retirement.py'),capacity_dimension.__file__];items=[];proof=[]
    for ds in ('openalex','monet'):
        base=ROOT/'hierarchy'/ds/('window-four-million-v1' if phase=='h14' else 'finer-atlas-v1');profiles=ROOT/'hierarchy'/ds/('window-four-million-reference-cache-v2' if phase=='h14' else 'finer-atlas-v1')
        for dim in ((3,) if phase=='h14' else (2,3)):
            p=base/f'projection-d{dim}.json';v=read(p);assert v['status']=='complete';original=v['arrays'];path=checked(original);assert path.stat().st_nlink==1 and not path.is_symlink();items.append(dict(name=f'{ds}-d{dim}',original=original,projection=bind(p),retained_path=str(folder(phase)/f'{ds}-d{dim}-clean1m-and-queries.npz')));proof.append(bind(p))
            for key in ('fit','preparation','old_projection'):
                if key in v:
                    proof.append(v[key]);record=read(checked(v[key]))
                    for subkey in ('coordinates','roles','state','arrays','fit'):
                        b=record.get(subkey)
                        if isinstance(b,dict) and set(b)=={'path','sha256'}:proof.append(b)
        for p in profiles.glob('*.json'):
            if p.name.startswith(('1000000','4000000','density-','movement','performance')):
                proof.append(bind(p));v=read(p)
                if isinstance(v.get('per_query'),dict) and set(v['per_query'])=={'path','sha256'}:proof.append(v['per_query'])
        # The root used by H22 and both current teacher fits stay present.
        h22=read(ROOT/'registrations/hierarchy-full-window-population-v1.json')['inputs'][ds]
        for key in ('support_prepare','root_projection','cohort_projection','fit_d2','fit_d3','projection_d2','projection_d3'):
            b=h22[key];proof.append(b);v=read(checked(b))
            for k in ('arrays','coordinates','state','roles'):
                if isinstance(v.get(k),dict) and set(v[k])=={'path','sha256'}:proof.append(v[k])
    proof=list({(b['path'],b['sha256']):b for b in proof}.values());targets={x['original']['path'] for x in items};assert not targets.intersection(b['path'] for b in proof)
    for b in proof:checked(b)
    assert not open_consumers(targets);job=dict(id=jobid(phase),seconds=600,threads=2,gpu=False);disk=.06 if phase=='h14' else .09
    with admission_lock(ROOT):
        consumers=consumer_proof(job['id']);bounds=capacity_dimension.forecast([job]);actual=campaign_disk_used(ROOT)/GIB;pending=[read(checked(read(p)['spec'])) for p in (ROOT/'queue').glob('*.json') if not (ROOT/'jobs'/p.stem/'receipt.json').exists()];peak=actual+sum(j['disk_gib'] for j in pending)+disk+.2;assert peak<6
        assert shutil.disk_usage('/data').free/GIB-(peak-actual)>=60 and shutil.disk_usage('/data2').free/GIB>=60 and shutil.disk_usage('/').free/GIB>=20
        assert datetime.now(timezone.utc).timestamp()+620<datetime.fromisoformat(contract()['new_work_cutoff_utc']).timestamp()
        immutable(reg,dict(status='registered',experiment_id=f'UC-B2-closed-chart-retirement-{phase}-v1',created_utc=now(),campaign=bind(ROOT/'operational-contract-v2.json'),sources=[bind(p) for p in paths],items=items,retained_evidence=proof,consumer_proof=consumers,stage=job,
            authorization='Owner requested cleanupofrepeatable researchassets notdirectlyneeded. These completed chartbranch fullcoordinate caches have no unfinished consumer; activeH22 uses retainedH14d2overview/H20densegeometry. Separate phases keep actualplusfullreservations under6GiB.',
            controls='Everyoriginalfilehash/one-link, fullarraydtype/shape/contenthash, exact1Mreferenceprefix andallnonreference/query/alignmentmembers verified beforeanyunlink. Preservefittedcharts, source/roles, quality/tail/coverage/density/movement/costreports andallfailedreceipts. CheckactiveopenFD/maps andonlyreviewedH22pendingjobs beforedeletion; durableintentprecedesunlink.',
            consequence='Notlosslessfull-cachearchive. Original4Mcoordinatepayloadunavailable; exact1Mprefix/allquerymembers retained. Rebuildinglargercoordinatesrequires separateforecast/identity andverificationagainstretainedwholearrayhashes. No scientificreplication/replayauthorized.',
            forecasts=dict(**bounds,actual_storage_gib=actual,new_retained_gib_bound=disk,prospective_storage_with_all_reservations_and_closeout_gib=peak),stopping='One600sCPU2attempt perphase. Changedsource, unknownconsumer, openFD orprefixmismatch stopsbeforeunlink; no automaticpartialtransactionreplay.'))
        j=spec(job['id'],MODULE+'.closed_chart_retirement',['run',phase],threads=2,memory=6,seconds=600,disk=disk,outputs=[output(phase)],card='shared',experiment=read(reg)['experiment_id'],registration=reg,sources=paths,category='preparation');enqueue(j,[dict(path=str(enrolled(phase)),status='complete')]);immutable(enrolled(phase),dict(status='complete',registration=bind(reg),created_utc=now()))
    print(json.dumps(read(reg)['forecasts'],indent=2))


def run(phase):
    start=time.monotonic();reg=regpath(phase);r=read(reg);out=folder(phase);out.mkdir(parents=True,exist_ok=True)
    for b in r['sources']:checked(b)
    consumers=consumer_proof(jobid(phase));targets=[x['original']['path'] for x in r['items']];assert not open_consumers(targets)
    for b in r['retained_evidence']:checked(b)
    items=[];kept=[]
    for item in r['items']:
        p=checked(item['original']);stat=p.stat();assert stat.st_nlink==1 and not p.is_symlink();arrays=np.load(p);retained={};members=[]
        for name in arrays.files:
            value=arrays[name];isref=name.startswith('reference_');assert not isref or len(value)==4000000;part=value[:1000000] if isref else value;retained[name]=part.copy();members.append(dict(name=name,original_shape=list(value.shape),retained_shape=list(part.shape),dtype=str(value.dtype),full_array_sha256=hashlib.sha256(value.tobytes()).hexdigest(),retained_array_sha256=hashlib.sha256(part.tobytes()).hexdigest(),policy='exactfirst1Mreference' if isref else 'entiremember'))
        target=Path(item['retained_path']);np.savez_compressed(target,**retained)
        with np.load(target) as loaded:
            assert set(loaded.files)==set(arrays.files)
            for m in members:
                v=arrays[m['name']];v=v[:1000000] if m['policy']=='exactfirst1Mreference' else v;assert np.array_equal(v,loaded[m['name']]) and v.dtype==loaded[m['name']].dtype
        arrays.close();kept.append(bind(target));items.append(dict(original=item['original'],kind='completed_four_million_chart_coordinate_cache',bytes=stat.st_size,allocated_bytes=stat.st_blocks*512,projection=item['projection'],retained_exact_prefix_and_queries=bind(target),members=members,regeneration=dict(recipe='Separately admit original frozenprojection recipe undernewoutputidentity usingretainedchartfits,overview,routing,source/PCA androles. Checkallfullarrayhashes andexactretained1M/querymembers; originalNPZserializedbytesnotpromised.',wall_seconds_bound=3600,gpu_stage_hours_bound=3620/3600,cpu_core_hours_bound=3620*5/3600,memory_gib=16,disk_gib=.15,new_replay_authorized=False)))
    assert not open_consumers(targets);consumers=consumer_proof(jobid(phase))
    for item in items:assert bind(item['original']['path'])==item['original']
    intent=out/'intent.json';immutable(intent,dict(status='verified_ready_for_retirement',registration=bind(reg),items=items,verified_retained_evidence=[*r['retained_evidence'],*kept],consumer_proof=consumers,all_prefix_and_query_members_byte_exact=True,created_utc=now()))
    for item in items:Path(item['original']['path']).unlink()
    reclaimed=sum(x['allocated_bytes'] for x in items);immutable(output(phase),dict(status='complete',registration=bind(reg),intent=bind(intent),retired_artifacts=items,verified_retained_evidence=[*r['retained_evidence'],*kept],lossless_archive=False,original_full_coordinate_bytes_available=False,allocated_bytes_reclaimed=reclaimed,net_allocated_bytes_reclaimed=reclaimed-sum(Path(b['path']).stat().st_blocks*512 for b in kept),elapsed_seconds=time.monotonic()-start,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
