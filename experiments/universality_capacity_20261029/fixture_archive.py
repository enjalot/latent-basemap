"""Lossless solid archive of completed qualification artifacts; no fit changes."""
from .common import *
from .jobs import spec, enqueue
import subprocess
import tarfile
import shutil
import sys
import time

REG = ROOT/'registrations/operations-fixture-solid-archive-v1.json'
OUT = ROOT/'archives/qualification-d3-solid-v1.json'
BASE = ROOT/'data/training-qualification-d3-v1'
DEST = ROOT/'cold-archives/qualification-d3-v1.tar.zst'
MAX_BYTES = int(.32*GIB)


def register():
    qualification = ROOT/'reports/training-observation-d3-v1.json'
    result = read(qualification)
    assert result['status'] == 'complete'
    assert result['bitwise_observation_weights_equal'] and result['bitwise_resume_weights_equal']
    files = [dict(original=dict(**bind(p), bytes=p.stat().st_size),
                  member=str(p.relative_to(BASE))) for p in sorted(BASE.rglob('*.pt'))]
    assert len(files) == 10
    immutable(REG, dict(status='registered', experiment_id='UC-B2-operations-fixture-archive-v1',
        created_utc=now(), source=bind(__file__), campaign=bind(ROOT/'operational-contract-v2.json'),
        qualification=bind(qualification), files=files,
        purpose='Recover space from the completed synthetic qualification fixture. Preserve every original byte and all numerical evidence; no active or scientific fit artifact is touched.',
        procedure='Stream deterministic tar into single-thread zstd1 with512MiB long-distance window, storing compressed output in RAM first. Independently decompress every member and verify exact original SHA256 and length. Persist archive only if it fits the registered disk bound. Write immutable archive identity/member ledger before retiring original files. Unchanged source/report identities remain resolvable through that ledger.',
        exposure='No new dataset, model, quality outcome, training or evaluation. Completed fixture checkpoint/model files only.',
        stopping='At most600wall seconds,2CPU threads,4GiB RAM,.32GiB new disk. If compressed bytes exceed the bound or any verification fails, preserve all originals. Physical floors and campaign ceilings remain enforced.',
        restore=f'{PYTHON} -m {MODULE}.fixture_archive restore'))
    j = spec('08b-fixture-solid-archive', MODULE+'.fixture_archive', ['run'],
        threads=2, memory=4, seconds=600, disk=.32, outputs=[OUT], card='U0',
        experiment='UC-B2-operations-fixture-archive-v1', registration=REG,
        sources=[__file__], category='preparation')
    j['disk_by_volume_gib'] = {'/data': .32}
    enqueue(j, [dict(path=str(ROOT/'jobs/07d-training-observation-d3/receipt.json'), status='complete')])


def verify_stream(stream, files, restore=False):
    expected = {v['member']: v['original'] for v in files}
    seen = set()
    with tarfile.open(fileobj=stream, mode='r|') as archive:
        for member in archive:
            assert member.isfile() and member.name in expected and member.name not in seen
            b = expected[member.name]; assert member.size == b['bytes']
            source = archive.extractfile(member); digest=hashlib.sha256(); size=0
            dst = Path(b['path']); temp = dst.with_suffix(dst.suffix+'.restore.tmp')
            if restore:
                assert dst.is_relative_to(BASE)
                if dst.exists(): assert sha(dst) == b['sha256']
                assert shutil.disk_usage(BASE).free-b['bytes'] >= 60*GIB
                output = temp.open('wb')
            else: output = None
            try:
                for block in iter(lambda: source.read(8*1024**2), b''):
                    digest.update(block); size += len(block)
                    if output: output.write(block)
            finally:
                if output: output.close()
            assert size == b['bytes'] and digest.hexdigest() == b['sha256']
            if restore: os.replace(temp, dst)
            seen.add(member.name)
    assert seen == set(expected)
    # Consume tar end padding, allowing the decompressor to exit normally.
    while stream.read(8*1024**2): pass


def run():
    start = time.monotonic(); r=read(REG); checked(r['source']); checked(r['qualification'])
    assert not DEST.exists() and not OUT.exists()
    fd = os.memfd_create('uc-qualified-fixture-solid-archive', flags=0)
    try:
        with os.fdopen(os.dup(fd), 'w+b') as ram:
            writer = subprocess.Popen(['zstd','-q','-1','--long=29','-T1','-c'], stdin=subprocess.PIPE, stdout=ram)
            try:
                with tarfile.open(fileobj=writer.stdin, mode='w|') as tar:
                    for item in r['files']:
                        b=item['original']; p=checked(dict(path=b['path'],sha256=b['sha256']))
                        assert p.is_relative_to(BASE) and p.stat().st_size == b['bytes']
                        info=tarfile.TarInfo(item['member']);info.size=b['bytes'];info.mtime=0;info.mode=0o600
                        with p.open('rb') as src: tar.addfile(info, src)
                writer.stdin.close(); assert writer.wait() == 0
            except BaseException:
                writer.kill(); writer.wait(); raise
            size=os.fstat(fd).st_size
            assert size <= MAX_BYTES, f'Solid archive {size}bytes exceeds registered{MAX_BYTES} disk bound; originals preserved'
            ram.seek(0)
            reader = subprocess.Popen(['zstd','-q','-d','--long=29','-c'], stdin=ram, stdout=subprocess.PIPE)
            try:
                verify_stream(reader.stdout, r['files']); assert reader.wait() == 0
            except BaseException:
                reader.kill(); reader.wait(); raise
            for item in r['files']:
                b=item['original']; checked(dict(path=b['path'],sha256=b['sha256']))
            assert shutil.disk_usage(ROOT).free-size >= 60*GIB
            DEST.parent.mkdir(parents=True, exist_ok=True)
            tmp=DEST.with_suffix('.zst.tmp');ram.seek(0)
            with tmp.open('wb') as target:
                shutil.copyfileobj(ram,target,length=8*1024**2);target.flush();os.fsync(target.fileno())
            assert tmp.stat().st_size==size
            os.replace(tmp,DEST)
            receipt=dict(status='complete',registration=bind(REG),qualification=r['qualification'],
                archive=dict(**bind(DEST),bytes=size),files=r['files'],lossless_verified=True,
                bytes_saved=sum(v['original']['bytes'] for v in r['files'])-size,
                restore_command=r['restore'],elapsed_seconds=time.monotonic()-start,completed_utc=now())
            immutable(OUT,receipt)
            for item in r['files']:
                b=item['original'];checked(dict(path=b['path'],sha256=b['sha256'])).unlink()
    finally: os.close(fd)


def restore():
    r=read(OUT);assert r['status']=='complete' and r['lossless_verified']
    from .scheduler_v3 import disk_used, admission_lock, alive
    from .operational import contract
    c=contract()
    with admission_lock(ROOT):
        active=[read(p) for p in (ROOT/'jobs').glob('*/state.json')]
        active=[v for v in active if v['status']=='running' and (alive(v.get('controller',{})) or alive(v.get('child',{})))]
        reserved=sum(v['spec']['disk_gib']*GIB for v in active)
        missing=sum(v['original']['bytes'] for v in r['files'] if not Path(v['original']['path']).exists())
        assert disk_used(ROOT)+missing+reserved <= c['resources']['new_disk_bytes_cap'], 'Restore needs a separately admitted disk allocation'
        archive=checked({k:r['archive'][k] for k in ['path','sha256']})
        with archive.open('rb') as f:
            reader=subprocess.Popen(['zstd','-q','-d','--long=29','-c'],stdin=f,stdout=subprocess.PIPE)
            try:
                verify_stream(reader.stdout,r['files'],restore=True);assert reader.wait()==0
            except BaseException:
                reader.kill();reader.wait();raise


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
