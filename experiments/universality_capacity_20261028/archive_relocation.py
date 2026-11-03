"""Verified relocation of closed lossless archives; original paths stay readable."""
from .common import *
from .jobs import spec, enqueue
import shutil
import sys
import time

REG = ROOT/'registrations/operations-closed-archive-relocation-v1.json'
OUT = ROOT/'reports/closed-archive-relocation-v1.json'


def register():
    records = []
    for p in sorted((ROOT/'archives').glob('*.json')):
        r = read(p)
        if not r.get('lossless_verified') or 'archive' not in r:
            continue
        source = Path(r['archive']['path'])
        base = SECONDARY/'checkpoint-archives'
        if not source.is_relative_to(base) or not source.is_file() or source.is_symlink():
            continue
        # Registration reads existing archive receipts, not multi-gigabyte data.
        assert source.stat().st_size == r['archive']['bytes']
        records.append(dict(receipt=bind(p), source=r['archive'],
                            destination=str(ROOT/'relocated-checkpoint-archives'/source.relative_to(base))))
    assert records
    peak = max(x['source']['bytes'] for x in records)
    assert peak + 64*1024**2 < .75*GIB
    immutable(REG, dict(status='registered', created_utc=now(), campaign=bind(ROOT/'campaign.json'),
        sources=[bind(__file__)], files=records, total_bytes=sum(x['source']['bytes'] for x in records),
        peak_copy_bytes=peak, disk_reservation_gib=.75,
        purpose='Release /data headroom by moving completed compressed resume archives to /data2 within the same campaign allocation. No artifact retirement or numerical change.',
        procedure='Copy one file at a time, fsync and verify full SHA256 and size, then atomically replace the old regular file with an absolute symlink. Preserve both original artifact identity and lossless restoration commands. A completed copy is reusable after interruption.',
        limits='Both physical copies count during verification; original paths remain readable. The existing 20GiB campaign cap and 60GiB per-volume free floor are unchanged.'))
    job = spec('20b-relocate-closed-archives', MODULE+'.archive_relocation', ['run'],
        threads=1, memory=1, seconds=600, disk=.75, outputs=[OUT], card='shared',
        experiment='UC-operations-closed-archive-relocation-v1', registration=REG,
        sources=[__file__], category='preparation')
    job['disk_by_volume_gib'] = {'/data2': .75}
    enqueue(job)


def run():
    started = time.monotonic(); r = read(REG)
    for b in r['sources']: checked(b)
    completed = []
    for item in r['files']:
        checked(item['receipt'])
        b = item['source']; source = Path(b['path']); dest = Path(item['destination'])
        dest.parent.mkdir(parents=True, exist_ok=True)
        if source.is_symlink():
            assert source.resolve() == dest and sha(dest) == b['sha256']
        else:
            assert source.stat().st_size == b['bytes'] and sha(source) == b['sha256']
            if not dest.exists():
                assert shutil.disk_usage('/data2').free - b['bytes'] >= 60*GIB
                tmp = dest.with_name(dest.name+'.copying')
                with source.open('rb') as src, tmp.open('wb') as dst:
                    shutil.copyfileobj(src, dst, 8*1024**2); dst.flush(); os.fsync(dst.fileno())
                assert tmp.stat().st_size == b['bytes'] and sha(tmp) == b['sha256']
                os.replace(tmp, dest)
            assert dest.stat().st_size == b['bytes'] and sha(dest) == b['sha256']
            alias = source.with_name(source.name+'.relocating')
            if alias.is_symlink(): alias.unlink()
            alias.symlink_to(dest)
            os.replace(alias, source)
        assert source.stat().st_size == b['bytes'] and sha(source) == b['sha256']
        completed.append(dict(original=b, retained=bind(dest), original_path_is_verified_alias=True,
                              receipt=item['receipt']))
    immutable(OUT, dict(status='complete', registration=bind(REG), files=completed,
        relocated_bytes=sum(x['source']['bytes'] for x in r['files']),
        numerical_contents_changed=False, original_paths_preserved=True,
        free_gib={v:shutil.disk_usage(v).free/GIB for v in ['/data','/data2']},
        elapsed_seconds=time.monotonic()-started, completed_utc=now()))


if __name__ == '__main__': globals()[sys.argv[1]]()
