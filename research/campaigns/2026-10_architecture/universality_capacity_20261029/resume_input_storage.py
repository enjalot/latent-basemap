"""Losslessly archive completed continuation inputs through the qualified codec."""
from .common import *
from . import fixture_archive as codec
from .jobs import spec,enqueue
from .scheduler_v3 import admission_lock,charged_cpu_seconds
import sys

REG=ROOT/'registrations/operations-resume-input-solid-archive-v1.json'
OUT=ROOT/'archives/resume-inputs-solid-v1.json'
BASE=ROOT/'resume-inputs'
DEST=ROOT/'cold-archives/resume-inputs-v1.tar.zst'
MAX_BYTES=int(.45*GIB)


def register():
    cells=['openalex-coverage1000000-w1024-d2-s42','monet-coverage1000000-w1024-d2-s42']
    fits=[];preserved=[]
    for cell in cells:
        p=SECONDARY/'fits'/cell/'fit.json';r=read(p)
        assert r['status']=='complete' and r['successful_updates']==650874
        fits.append(bind(p));preserved += [{k:v[k] for k in ('path','sha256')} for v in r['inference_models'].values()]
        preserved += r['curves']+[r['exposure_counts']]
    for b in preserved:checked(b)
    files=[dict(original=dict(**bind(p),bytes=p.stat().st_size),member=str(p.relative_to(BASE))) for p in sorted(BASE.rglob('*.input'))]
    assert len(files)==3 and all(Path(v['original']['path']).parent.name in cells for v in files)
    parents=[ROOT/'registrations'/f'{cell}-safe-resume-v2.json' for cell in cells]
    parents += [ROOT/'registrations/operations-openalex-coverage-attempt-allowance-v1.json']
    registered=[read(p)['checkpoint'] for p in parents]
    assert {(x['path'],x['sha256']) for x in registered}=={(x['original']['path'],x['original']['sha256']) for x in files}
    terminal=set();cpu=gpu=0.
    for p in (ROOT/'jobs').glob('*/receipt.json'):
        j=read(p.parent/'spec.json');v=read(p);terminal.add(j['id']);cpu+=charged_cpu_seconds(v,p.parent);gpu+=v.get('gpu_stage_seconds',0)
    for p in (ROOT/'accounting').glob('*.json'):
        v=read(p)
        if 'cpu_seconds' in v:cpu+=v['cpu_seconds'];gpu+=v.get('gpu_stage_seconds',0)
    for p in (ROOT/'queue').glob('*.json'):
        j=read(checked(read(p)['spec']))
        if j['id'] not in terminal:cpu+=(j['seconds']+20)*(j['threads']+1);gpu+=j['seconds']+20 if j['gpu'] else 0
    assert (cpu+1860)/3600<232 and gpu/3600<24
    with admission_lock(ROOT):
        prerequisite=ROOT/'reports/resume-input-archive-prerequisites-v1.json'
        immutable(prerequisite,dict(status='complete',created_utc=now(),completed_fits=fits,preserved_scientific_exports=preserved,
            continuation_registrations=[bind(p) for p in parents],inputs=files,
            scope='All consumers completed their fixed successful-update horizon. This is a storage prerequisite, not another scientific qualification.'))
        immutable(REG,dict(status='registered',experiment_id='UC-B2-operations-resume-input-storage-v1',created_utc=now(),
            source=bind(codec.__file__),adapter_source=bind(__file__),campaign=bind(ROOT/'operational-contract-v2.json'),
            qualification=bind(prerequisite),files=files,preserved_scientific_exports=preserved,
            sources=[bind(__file__),bind(codec.__file__)],
            purpose='Recover headroom from three full optimizer/RNG continuation inputs after both coverage fits completed. Preserve all bytes, identities, successful exports and restoration.',
            procedure='Reuse unchanged qualified fixture_archive streaming tar/zstd codec with only registered namespace/root/limit parameters. Compress in RAM, independently decode every member and check full SHA/length, persist at most0.45GiB, write immutable member ledger, then retire originals. Any failure before verification preserves originals.',
            audit='Closed audit resolves missing resume-input bindings only through this verified archive/member ledger. Restoration uses the same codec and rechecks physical quota, active reservations and60GiB floor.',
            stopping='One600second2-thread4GiB-RAM operation. No active fit artifact or new dataset/embedding. The original scientific sources and registrations remain unchanged.',
            forecast=dict(new_cpu_core_hours_bound=1860/3600,new_gpu_stage_hours=0,transient_disk_gib=.45,
                original_bytes=sum(v['original']['bytes'] for v in files),campaign_cpu_core_hours_full_bound=(cpu+1860)/3600,campaign_gpu_stage_hours_full_bound=gpu/3600),
            restore=f'{PYTHON} -m {MODULE}.resume_input_storage restore'))
        job=spec('05-archive-completed-resume-inputs-v1',MODULE+'.resume_input_storage',['run'],threads=2,memory=4,seconds=600,disk=.45,
            outputs=[OUT],card='shared',experiment='UC-B2-operations-resume-input-storage-v1',registration=REG,sources=[__file__,codec.__file__],category='preparation')
        job['disk_by_volume_gib']={'/data':.45};enqueue(job)
    print(json.dumps(read(REG)['forecast'],indent=2))


def configure():
    r=read(REG)
    for b in r['sources']:checked(b)
    for name,value in [('REG',REG),('OUT',OUT),('BASE',BASE),('DEST',DEST),('MAX_BYTES',MAX_BYTES)]:setattr(codec,name,value)
    return r


def run():
    r=configure()
    for b in r['preserved_scientific_exports']:checked(b)
    codec.run()
    for b in r['preserved_scientific_exports']:checked(b)


def restore():
    configure();codec.restore()


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
