"""Lossless, verified storage of completed full optimizer/RNG checkpoints."""
from .common import *
from .jobs import spec,enqueue
import gzip,sys,time,shutil

REG=ROOT/'registrations/archive-v1.json'


def decompressed_sha(path):
    h=hashlib.sha256();size=0
    with gzip.open(path,'rb') as f:
        for block in iter(lambda:f.read(8*1024**2),b''):h.update(block);size+=len(block)
    return h.hexdigest(),size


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
