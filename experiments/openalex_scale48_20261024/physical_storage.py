"""Count allocated file inodes once and share identical reviewed graph bytes."""
from .common import *
from . import scheduler_phase_v3 as original
import os
import stat
import tempfile
import sys


QUAL = ROOT/'reports/physical-storage-qualification-v1.json'


def allocation(root):
    seen = set(); unique = path_sum = files = duplicates = 0
    for base, dirs, names in os.walk(root, followlinks=False):
        for name in names:
            try:
                info = os.lstat(Path(base)/name)
            except FileNotFoundError:
                continue
            blocks = info.st_blocks*512
            path_sum += blocks; files += 1
            identity = (info.st_dev, info.st_ino)
            if identity in seen:
                duplicates += 1
            else:
                seen.add(identity); unique += blocks
    return dict(unique_allocated_bytes=unique, per_path_allocated_bytes=path_sum,
                duplicate_inode_entries=duplicates, file_entries=files,
                unique_file_inodes=len(seen))


def disk_used(root):
    return allocation(root)['unique_allocated_bytes']


def identity(path):
    s = os.lstat(path)
    return dict(device=s.st_dev, inode=s.st_ino, links=s.st_nlink, bytes=s.st_size,
                allocated_bytes=s.st_blocks*512, mode=s.st_mode, uid=s.st_uid, gid=s.st_gid,
                mtime_ns=s.st_mtime_ns)


def share_identical(source, target, expected):
    source, target = Path(source), Path(target)
    before = dict(source=identity(source), target=identity(target))
    for item in before.values():
        assert stat.S_ISREG(item['mode']) and item['bytes'] == expected['bytes']
    assert source.resolve() != target.resolve()
    assert all(before['source'][key] == before['target'][key] for key in ['device','mode','uid','gid'])
    assert bind(source)['sha256'] == bind(target)['sha256'] == expected['sha256']
    assert before == dict(source=identity(source), target=identity(target))
    if before['source']['inode'] == before['target']['inode']:
        return dict(status='already_shared', before=before, after=before,
                    unlinked_allocation_bytes=0)
    temporary = target.with_name(target.name+f'.share-{os.getpid()}.tmp')
    assert not temporary.exists()
    try:
        os.link(source, temporary, follow_symlinks=False)
        # The old target remains intact until the atomic directory-entry switch.
        assert identity(target) == before['target']
        linked = identity(temporary)
        assert (linked['device'],linked['inode']) == (before['source']['device'],before['source']['inode'])
        assert bind(temporary)['sha256'] == expected['sha256']
        os.replace(temporary, target)
    finally:
        if temporary.exists(): temporary.unlink()
    after = dict(source=identity(source),target=identity(target))
    assert (after['source']['device'],after['source']['inode']) == (after['target']['device'],after['target']['inode'])
    assert bind(source)['sha256'] == bind(target)['sha256'] == expected['sha256']
    return dict(status='shared',before=before,after=after,
                unlinked_allocation_bytes=before['target']['allocated_bytes'] if before['target']['links']==1 else 0)


def qualify():
    with tempfile.TemporaryDirectory(prefix='storage-qualification-',dir=ROOT/'data') as temp:
        root = Path(temp); a=root/'a'; b=root/'b'; c=root/'c'
        a.write_bytes(bytes(range(256))*32);b.write_bytes(a.read_bytes());c.write_bytes(b'different')
        assert disk_used(root) == original.disk_used(root)
        expected=dict(bytes=a.stat().st_size,sha256=bind(a)['sha256'])
        start=allocation(root);result=share_identical(a,b,expected);end=allocation(root)
        assert end['per_path_allocated_bytes']==start['per_path_allocated_bytes']
        assert start['unique_allocated_bytes']-end['unique_allocated_bytes']==result['unlinked_allocation_bytes']>0
        assert end['duplicate_inode_entries']==1
        assert share_identical(a,b,expected)['status']=='already_shared'
        unchanged=bind(c)
        try: share_identical(a,c,expected)
        except AssertionError: pass
        else: raise AssertionError('Different graph bytes accepted')
        assert bind(c)==unchanged
        (root/'link').symlink_to(a)
        (root/'dangling').symlink_to(root/'missing')
        sparse=root/'sparse'
        with sparse.open('wb') as f: f.seek(1024**2);f.write(b'x')
        measured=allocation(root)
        expected_unique=sum(os.lstat(p).st_blocks*512 for p in [a,c,root/'link',root/'dangling',sparse])
        assert measured['unique_allocated_bytes']==expected_unique
        assert sparse.stat().st_blocks*512<sparse.stat().st_size
        try: share_identical(a,root/'link',expected)
        except AssertionError: pass
        else: raise AssertionError('Symlink accepted as a graph target')
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),original_counter=bind(original.__file__),
        ordinary_files_match_old_counter=True,hardlinks_counted_once=True,allocated_sparse_blocks=True,
        symlinks_not_followed=True,atomic_identical_bytes_and_paths_preserved=True,
        different_bytes_and_symlink_targets_rejected=True,already_shared_idempotent=True,
        semantics='Count file allocation by (device,inode); directory-block accounting stays unchanged. Free-space floors independently cover open unlinked files and other filesystem allocation.',
        completed_utc=now()))
    print('Physical allocation and atomic graph sharing qualified')


def reviewed_graphs():
    result=[]
    for path in sorted((ROOT/'benchmarks').glob('*/4m/*/receipt.json')):
        review_path=path.with_name('review.json')
        if not review_path.exists(): continue
        fit,review=read(path),read(review_path)
        if fit.get('status')!='complete' or review.get('status')!='passed' or not fit.get('fit_state'): continue
        assert review['fit_receipt']==bind(path)
        graph=fit['fit_state'];p=Path(graph['path'])
        assert p.resolve().is_relative_to(ROOT.resolve()) and not p.is_symlink()
        assert p.name=='layout_graph.npz' and p.stat().st_size==graph['bytes']
        scheduler=read(review['scheduler_receipt']['path'])
        assert bind(review['scheduler_receipt']['path'])==review['scheduler_receipt'] and scheduler['status']=='complete'
        result.append(dict(fit=bind(path),review=bind(review_path),graph=graph))
    return result


def run():
    q=read(QUAL);assert q['status']=='passed' and q['source']==bind(Path(__file__))
    candidates=reviewed_graphs();groups={}
    for row in candidates:
        g=row['graph'];groups.setdefault((g['sha256'],g['bytes']),[]).append(row)
    operations=[];before=allocation(ROOT)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    folder=ROOT/'reports/storage-sharing'/stamp;folder.mkdir(parents=True)
    for group in groups.values():
        if len(group)<2:continue
        source=group[0]
        for target in group[1:]:
            for item in [source,target]:
                assert bind(item['fit']['path'])==item['fit'] and bind(item['review']['path'])==item['review']
            result=share_identical(source['graph']['path'],target['graph']['path'],source['graph'])
            for item in [source,target]:
                assert bind(item['fit']['path'])==item['fit'] and bind(item['review']['path'])==item['review']
            record=dict(source=source,target=target,result=result,completed_utc=now())
            p=folder/f'{len(operations):04d}.json';immutable(p,record);operations.append(bind(p))
    after=allocation(ROOT)
    output=folder/'complete.json'
    immutable(output,dict(status='complete',qualification=bind(QUAL),producer=bind(Path(__file__)),
        candidates=candidates,operations=operations,before=before,after=after,
        note='Completed, reviewed campaign-local layout graphs only. Full SHA256 and permissions match before atomic sharing; all fit/review bindings and graph bytes remain unchanged. Open readers may delay physical free-space recovery.',
        completed_utc=now()))
    write(ROOT/'reports/storage-sharing-latest.json',dict(report=bind(output)))
    print(json.dumps(dict(report=str(output),reviewed_graphs=len(candidates),operations=len(operations),
        unique_allocated_gib=after['unique_allocated_bytes']/1024**3,
        duplicate_path_gib=(after['per_path_allocated_bytes']-after['unique_allocated_bytes'])/1024**3)))


if __name__=='__main__': {'qualify':qualify,'run':run}[sys.argv[1]]()
