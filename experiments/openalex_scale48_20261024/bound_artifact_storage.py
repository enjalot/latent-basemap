"""Share byte-identical completed numerical arrays without changing any path."""
from .common import *
from . import physical_storage as original
from collections import defaultdict
import stat
import tempfile
import numpy as np
import sys

QUAL=ROOT/'reports/bound-artifact-storage-qualification-v1.json'
REG=ROOT/'registrations/bound-artifact-storage-v1.json'


def collect(value,container,candidates,root=ROOT):
    if isinstance(value,dict):
        if isinstance(value.get('path'),str) and isinstance(value.get('sha256'),str):
            p=Path(value['path'])
            if p.suffix in ['.npy','.npz'] and p.exists() and p.resolve().is_relative_to(root.resolve()) and not p.is_symlink():
                s=p.stat()
                if stat.S_ISREG(s.st_mode) and s.st_size>=16384:
                    key=str(p);old=candidates.get(key)
                    if old:assert old['array']['sha256']==value['sha256']
                    else:candidates[key]=dict(array=dict(path=key,sha256=value['sha256'],bytes=s.st_size),
                        container=container,identity=original.identity(p))
        for item in value.values():collect(item,container,candidates,root)
    elif isinstance(value,list):
        for item in value:collect(item,container,candidates,root)


def candidates():
    result={}
    def inspect(path):
        b=bind(path);value=read(path);assert bind(path)==b
        return b,value
    for path in sorted((ROOT/'fits').glob('*/fit.json')):
        binding,value=inspect(path)
        if value.get('status')!='complete':continue
        collect(value,binding,result)
        partition=value.get('partition')
        if partition:
            assert bind(partition['path'])==partition
            collect(read(partition['path']),partition,result)
    for folder in ['placements','scores','tile-scores']:
        for path in sorted((ROOT/folder).glob('**/*.json')):
            if folder!='placements' and path.name!='summary.json':continue
            binding,value=inspect(path)
            if value.get('status')=='complete':collect(value,binding,result)
    return list(result.values())


def qualify():
    q=read(original.QUAL);assert q['status']=='passed' and q['source']==bind(original.__file__)
    with tempfile.TemporaryDirectory(prefix='bound-array-sharing-',dir=ROOT/'data') as temp:
        root=Path(temp);a=root/'a.npy';b=root/'b.npy';c=root/'different.npy';link=root/'link.npy'
        values=np.arange(8192,dtype=np.int64);np.save(a,values);np.save(b,values);np.save(c,values+1);link.symlink_to(a)
        meta=root/'complete.json';immutable(meta,dict(status='complete',arrays=dict(a=bind(a),b=bind(b))))
        selected={};collect(dict(arrays=[bind(a),bind(b),bind(c),bind(link)],nested=dict(again=bind(a))),bind(meta),selected,root)
        assert set(selected)=={str(a),str(b),str(c)}
        try:collect(dict(path=str(a),sha256='changed'),bind(meta),selected,root)
        except AssertionError:pass
        else:raise AssertionError('Conflicting bindings accepted')
        before=original.allocation(root);binding=bind(meta);old_bytes=b.read_bytes()
        result=original.share_identical(a,b,selected[str(a)]['array']);after=original.allocation(root)
        assert before['unique_allocated_bytes']-after['unique_allocated_bytes']==result['unlinked_allocation_bytes']>0
        assert b.read_bytes()==old_bytes and bind(meta)==binding and bind(a)['sha256']==bind(b)['sha256']
        np.testing.assert_array_equal(np.load(a,mmap_mode='r'),np.load(b,mmap_mode='r'))
        assert original.share_identical(a,b,selected[str(a)]['array'])['status']=='already_shared'
        try:original.share_identical(a,c,selected[str(a)]['array'])
        except AssertionError:pass
        else:raise AssertionError('Different numerical bytes accepted')
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),existing_sharing=bind(original.__file__),
        existing_qualification=bind(original.QUAL),binding_collection_deduplicates_paths=True,
        conflicting_hashes_and_symlinks_rejected=True,different_array_contents_rejected=True,
        exact_container_bindings_and_numpy_mmap_values_unchanged=True,physical_savings_and_idempotence_replayed=True,
        no_production_artifact_changed=True,completed_utc=now()))


def run():
    q=read(QUAL);assert q['status']=='passed' and q['source']==bind(Path(__file__))
    assert q['existing_sharing']==bind(original.__file__) and q['existing_qualification']==bind(original.QUAL)
    if not REG.exists():
        immutable(REG,dict(status='registered',source=bind(Path(__file__)),qualification=bind(QUAL),
            policy='Campaign-local regular NPY/NPZ arrays>=16KiB directly hash-bound by completed fits, their bound partitions, completed placements, or completed global/tile scores. Group by full SHA256 and byte length; recheck exact bytes, permissions, provenance containers and filesystem identity before atomic hardlink replacement. Keep every pathname and numerical byte. No active producer output or external file is a target.',
            candidate_audit=bind(ROOT/'reports/storage-bound-artifact-candidates-v1.json'),
            no_deletion_of_logical_artifacts=True,no_resource_cap_changes=True,registered_utc=now()))
    assert read(REG)['source']==bind(Path(__file__))
    found=candidates();groups=defaultdict(list)
    for row in found:groups[(row['array']['sha256'],row['array']['bytes'])].append(row)
    before=original.allocation(ROOT);stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    folder=ROOT/'reports/bound-artifact-sharing'/stamp;folder.mkdir(parents=True);reports=[];saved=0;shared=0
    for group in groups.values():
        if len({(r['identity']['device'],r['identity']['inode']) for r in group})<2:continue
        source=group[0];operations=[]
        for target in group[1:]:
            for item in [source,target]:assert bind(item['container']['path'])==item['container']
            result=original.share_identical(source['array']['path'],target['array']['path'],source['array'])
            for item in [source,target]:assert bind(item['container']['path'])==item['container']
            saved+=result['unlinked_allocation_bytes'];shared+=result['status']=='shared'
            operations.append(dict(target=target,result=result))
        p=folder/f'{len(reports):04d}.json';immutable(p,dict(source=source,operations=operations,completed_utc=now()));reports.append(bind(p))
    after=original.allocation(ROOT);p=folder/'complete.json'
    immutable(p,dict(status='complete',registration=bind(REG),qualification=bind(QUAL),source=bind(Path(__file__)),
        candidate_count=len(found),group_reports=reports,shared_paths=shared,unlinked_allocation_bytes=saved,
        before=before,after=after,every_path_and_content_hash_preserved=True,completed_utc=now()))
    write(ROOT/'reports/bound-artifact-sharing-latest.json',dict(report=bind(p)))
    print(json.dumps(dict(report=str(p),shared_paths=shared,saved_gib=saved/1024**3,
        unique_allocated_gib=after['unique_allocated_bytes']/1024**3)),flush=True)


if __name__=='__main__':globals()[sys.argv[1]]()
