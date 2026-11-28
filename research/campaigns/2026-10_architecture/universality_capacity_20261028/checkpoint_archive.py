"""Lossless, verified storage of completed full optimizer/RNG checkpoints."""
from .common import *
from .jobs import spec,enqueue
from . import main_fits,dimension_fits
import gzip,sys,time,shutil

REG=ROOT/'registrations/U0-checkpoint-archive-v1.json'


def decompressed_sha(path):
    h=hashlib.sha256();size=0
    with gzip.open(path,'rb') as f:
        for block in iter(lambda:f.read(8*1024**2),b''):h.update(block);size+=len(block)
    return h.hexdigest(),size


def register():
    immutable(REG,dict(status='registered',experiment_id='UC-U0-checkpoint-archive-v1',created_utc=now(),
        campaign=bind(ROOT/'campaign.json'),source=bind(__file__),
        purpose='Preserve every completed full optimizer/sampler/RNG resume checkpoint bit for bit while reducing disk occupied by redundant integer high bytes and sparse exposure counts. Scientific inference exports remain directly usable.',
        method='Deterministic gzip level1, mtime0. Hash original; stream-compress; independently stream-decompress and require exact original SHA256 and byte length before retiring the uncompressed file. Never archive or remove an active fit checkpoint.',
        identity='Immutable fit receipts retain the original checkpoint identity. Each archive receipt binds that identity to a verified compressed artifact and supplies restoration instructions. An archived path is resolved through the archive ledger, not mislabeled missing evidence.',
        forecast=dict(each_cpu_threads=2,each_wall_bound_seconds=900,host_gib=2,peak_new_disk_gib=1.5),
        caveat='Compression ratio is measured, not guaranteed. Completed checkpoints remain losslessly resumable; no statistical result or numerical training policy changes.'))
    for registration,prefix in [(main_fits.REG,'10-fit-'),(dimension_fits.REG,'11-fit-')]:
        for c in read(registration)['cells']:
            name=c['id']
            j=spec('20-archive-'+name,MODULE+'.checkpoint_archive',['archive',name],threads=2,memory=2,seconds=900,disk=1.5,
                outputs=[ROOT/'archives'/(name+'.json')],card='U0',experiment='UC-U0-checkpoint-archive-v1',registration=REG,sources=[__file__],category='preparation')
            j['disk_by_volume_gib']={'/data':1.5}
            enqueue(j,[dict(path=str(ROOT/'jobs'/(prefix+name)/'receipt.json'),status='complete')])


def archive(name):
    t=time.monotonic();r=read(REG);checked(r['source']);fit_path=SECONDARY/'fits'/name/'fit.json';fit=read(fit_path)
    assert fit['status']=='complete';b=fit['latest_resume_checkpoint'];original=checked(dict(path=b['path'],sha256=b['sha256']))
    assert original.is_relative_to(SECONDARY/'fits'/name) and original.name.startswith('ckpt-step')
    folder=SECONDARY/'checkpoint-archives'/name;folder.mkdir(parents=True,exist_ok=True);dest=folder/(original.name+'.gz')
    assert not dest.exists();temp=dest.with_suffix(dest.suffix+'.tmp')
    with original.open('rb') as source,temp.open('wb') as raw:
        with gzip.GzipFile(filename='',mode='wb',compresslevel=1,fileobj=raw,mtime=0) as target:
            shutil.copyfileobj(source,target,length=8*1024**2)
    got,n=decompressed_sha(temp);assert got==b['sha256'] and n==b['bytes'] and sha(original)==got
    os.replace(temp,dest)
    receipt=dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),fit=bind(fit_path),
        original=b,archive=dict(**bind(dest),bytes=dest.stat().st_size),decompressed_sha256=got,decompressed_bytes=n,
        lossless_verified=True,bytes_saved=n-dest.stat().st_size,
        restore_command=f'{PYTHON} -m {MODULE}.checkpoint_archive restore {name}',
        uncompressed_retirement='Only after complete fit and independent full decompression verification. Inference exports and scientific curves are untouched.',
        elapsed_seconds=time.monotonic()-t,completed_utc=now())
    immutable(ROOT/'archives'/(name+'.json'),receipt);original.unlink()


def restore(name):
    r=read(ROOT/'archives'/(name+'.json'));assert r['status']=='complete' and r['lossless_verified']
    source=checked(dict(path=r['archive']['path'],sha256=r['archive']['sha256']));dest=Path(r['original']['path'])
    assert dest.is_relative_to(SECONDARY/'fits'/name)
    if dest.exists():assert sha(dest)==r['original']['sha256'];return
    assert shutil.disk_usage(dest.parent).free-r['original']['bytes']>=60*GIB,'Restoration would cross the free-space floor'
    temp=dest.with_suffix(dest.suffix+'.restore.tmp')
    with gzip.open(source,'rb') as a,temp.open('wb') as b:shutil.copyfileobj(a,b,length=8*1024**2)
    assert sha(temp)==r['original']['sha256'] and temp.stat().st_size==r['original']['bytes']
    os.replace(temp,dest);print(str(dest))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
