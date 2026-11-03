"""Repack completed full checkpoints; preserve original checkpoint bytes."""
from .common import *
from .jobs import spec, enqueue
from .scheduler_v3 import admission_lock, charged_cpu_seconds
import gzip, shutil, subprocess, sys, time

REG=ROOT/'registrations/operations-native-checkpoint-transport-v2.json'
LIMIT=int(.35*GIB)


def cell(ds):
    assert ds in ('openalex','monet')
    return ds+'-A4000000-w1024-d3-s42'


def output(ds):
    return ROOT/'archives'/(cell(ds)+'-transport-v2.json')


def register():
    inputs={}
    for ds in ('openalex','monet'):
        old=ROOT/'archives'/(cell(ds)+'.json');r=read(old)
        assert r['status']=='complete' and r['lossless_verified']
        checked({k:r['archive'][k] for k in ('path','sha256')})
        fit=read(checked(r['fit']));assert fit['status']=='complete'
        for b in fit['inference_models'].values():checked({k:b[k] for k in ('path','sha256')})
        inputs[ds]=bind(old)
    terminal=set();cpu=gpu=0.
    for p in (ROOT/'jobs').glob('*/receipt.json'):
        j=read(p.parent/'spec.json');r=read(p);terminal.add(j['id']);cpu+=charged_cpu_seconds(r,p.parent);gpu+=r.get('gpu_stage_seconds',0)
    for p in (ROOT/'accounting').glob('*.json'):
        r=read(p)
        if 'cpu_seconds' in r:cpu+=r['cpu_seconds'];gpu+=r.get('gpu_stage_seconds',0)
    for p in (ROOT/'queue').glob('*.json'):
        j=read(checked(read(p)['spec']))
        if j['id'] not in terminal:cpu+=(j['seconds']+20)*(j['threads']+1);gpu+=j['seconds']+20 if j['gpu'] else 0
    assert (cpu+3720)/3600<232 and gpu/3600<24
    with admission_lock(ROOT):
        immutable(REG,dict(status='registered',experiment_id='UC-B2-checkpoint-transport-v2',created_utc=now(),
            source=bind(__file__),inputs=inputs,campaign=bind(ROOT/'operational-contract-v2.json'),
            purpose='Recover campaign headroom while preserving completed checkpoint/model/optimizer/RNG bytes. Both full native3D fits and downstream projections are complete; no active reader consumes these resume transports.',
            procedure='For each inherited gzip transport, stream decoded bytes into zstd3 with1GiB long window in RAM. Verify original checkpoint SHA/length during input and independent full decode. Persist only if <=0.35GiB and at least32MiB smaller. Write replacement ledger before retiring the superseded gzip transport. Scientific .pt bytes remain exact; old gzip bytes are retired as a redundant transport, with their hash/receipt retained.',
            stopping='One600second2-thread4GiB-RAM/.35GiB-disk attempt per checkpoint. If compression is insufficient, emit retained_original status and keep the original gzip. No compression sweep. Frozen scientific sources and old archive receipts remain unchanged.',
            audit='Original archive receipts resolve through the explicit replacement ledger only if the original checkpoint SHA/length agrees. New restore command replaces the obsolete gzip restore command; inference/curves/exposure are untouched.',
            forecast=dict(new_cpu_core_hours_bound=3720/3600,new_gpu_stage_hours=0,campaign_cpu_core_hours_full_bound=(cpu+3720)/3600)))
        for ds in inputs:
            j=spec('05-checkpoint-transport-v2-'+ds,MODULE+'.checkpoint_transport_v2',['run',ds],threads=2,memory=4,seconds=600,disk=.35,
                outputs=[output(ds)],card='shared',experiment='UC-B2-checkpoint-transport-v2',registration=REG,sources=[__file__],category='preparation')
            j['disk_by_volume_gib']={'/data':.35};enqueue(j)
    print(json.dumps(read(REG)['forecast'],indent=2))


def verify(stream, original, target=None):
    digest=hashlib.sha256();size=0
    for block in iter(lambda:stream.read(8*1024**2),b''):
        size+=len(block);assert size<=original['bytes'];digest.update(block)
        if target is not None:target.write(block)
    assert size==original['bytes'] and digest.hexdigest()==original['sha256']


def run(ds):
    start=time.monotonic();r=read(REG);checked(r['source']);old=read(checked(r['inputs'][ds]))
    oldpath=checked({k:old['archive'][k] for k in ('path','sha256')});original=old['original']
    fd=os.memfd_create('uc-checkpoint-zstd-transport',flags=0)
    try:
        with os.fdopen(os.dup(fd),'w+b') as ram:
            writer=subprocess.Popen(['zstd','-q','-3','--long=30','-T1','-c'],stdin=subprocess.PIPE,stdout=ram)
            try:
                with gzip.open(oldpath,'rb') as src:verify(src,original,writer.stdin)
                writer.stdin.close();assert writer.wait()==0
            except BaseException:writer.kill();writer.wait();raise
            size=os.fstat(fd).st_size
            if size>LIMIT or oldpath.stat().st_size-size<32*1024**2:
                immutable(output(ds),dict(status='retained_original',registration=bind(REG),prior_archive=r['inputs'][ds],
                    original=original,measured_zstd_bytes=size,reason='Registered size/savings gate failed; original gzip retained.',elapsed_seconds=time.monotonic()-start,completed_utc=now()))
                return
            ram.seek(0);reader=subprocess.Popen(['zstd','-q','-d','--long=30','-c'],stdin=ram,stdout=subprocess.PIPE)
            try:verify(reader.stdout,original);assert reader.wait()==0
            except BaseException:reader.kill();reader.wait();raise
            assert shutil.disk_usage(ROOT).free-size>=60*GIB
            dest=ROOT/'cold-archives'/(cell(ds)+'-checkpoint-v2.pt.zst');assert not dest.exists()
            temp=dest.with_suffix('.zst.tmp');ram.seek(0)
            with temp.open('wb') as dst:shutil.copyfileobj(ram,dst,length=8*1024**2);dst.flush();os.fsync(dst.fileno())
            assert temp.stat().st_size==size;os.replace(temp,dest)
            immutable(output(ds),dict(status='complete',registration=bind(REG),prior_archive=r['inputs'][ds],
                superseded_transport=old['archive'],original=original,archive=dict(**bind(dest),bytes=size),
                lossless_verified=True,bytes_saved=old['archive']['bytes']-size,
                restore_command=f'{PYTHON} -m {MODULE}.checkpoint_transport_v2 restore {ds}',
                elapsed_seconds=time.monotonic()-start,completed_utc=now()))
            checked({k:old['archive'][k] for k in ('path','sha256')}).unlink()
    finally:os.close(fd)


def restore(ds):
    from .scheduler_v3 import disk_used, alive
    from .operational import contract
    r=read(output(ds));assert r['status']=='complete' and r['lossless_verified']
    b=r['original'];target=Path(b['path']);assert target.is_relative_to(SECONDARY/'fits')
    if target.exists():checked({k:b[k] for k in ('path','sha256')});return
    with admission_lock(ROOT):
        active=[read(p) for p in (ROOT/'jobs').glob('*/state.json')]
        reserved=sum(x['spec']['disk_gib']*GIB for x in active if x['status']=='running' and (alive(x.get('controller',{})) or alive(x.get('child',{}))))
        assert disk_used(ROOT)+reserved+b['bytes']<=contract()['resources']['new_disk_bytes_cap']
        assert shutil.disk_usage(ROOT).free-b['bytes']>=60*GIB
        source=checked({k:r['archive'][k] for k in ('path','sha256')});temp=target.with_suffix('.pt.restore.tmp')
        reader=subprocess.Popen(['zstd','-q','-d','--long=30','-c',str(source)],stdout=subprocess.PIPE)
        try:
            with temp.open('wb') as dst:verify(reader.stdout,b,dst)
            assert reader.wait()==0;os.replace(temp,target)
        except BaseException:
            reader.kill();reader.wait();temp.unlink(missing_ok=True);raise


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
