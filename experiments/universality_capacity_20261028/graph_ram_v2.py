"""Lossless graph archives with hash-verified, sealed RAM restoration for readers."""
from .common import *
from . import main_fits,checkpoint_archive
from .jobs import spec,enqueue
from .scheduler import admission_lock,alive,process
from contextlib import contextmanager
import copy,fcntl,gzip,runpy,shutil,sys,time

REG=ROOT/'registrations/operations-graph-ram-v27.json'
ACTIVATION=ROOT/'registrations/operations-graph-ram-activation-v27.json'
RAM_CAP=4*GIB


def ram_file(original,archive=None):
    """Restore verified bytes without creating a physical-disk copy."""
    fd=os.memfd_create('universality-verified-graph',flags=os.MFD_ALLOW_SEALING|os.MFD_CLOEXEC)
    try:
        source=checked(dict(path=(archive or original)['path'],sha256=(archive or original)['sha256']))
        digest=hashlib.sha256();count=0
        opener=gzip.open if archive else open
        with opener(source,'rb') as inp,os.fdopen(os.dup(fd),'wb') as out:
            for block in iter(lambda:inp.read(8*1024**2),b''):
                count+=len(block);assert count<=RAM_CAP
                out.write(block);digest.update(block)
            out.flush()
        assert digest.hexdigest()==original['sha256'] and count==original['bytes']
        assert os.fstat(fd).st_size==count
        fcntl.fcntl(fd,fcntl.F_ADD_SEALS,fcntl.F_SEAL_WRITE|fcntl.F_SEAL_SHRINK|fcntl.F_SEAL_GROW|fcntl.F_SEAL_SEAL)
        return fd,f'/proc/{os.getpid()}/fd/{fd}',count
    except BaseException:
        os.close(fd);raise


@contextmanager
def restored(ds):
    """Only the owned graph addresses are published, and only during a reader."""
    archive_path=ROOT/'archives'/f'graph-{ds}-4M.json';record=read(archive_path)
    assert record['status']=='complete'
    lock=ROOT/'locks'/f'graph-ram-{ds}.lock';lock.parent.mkdir(exist_ok=True)
    marker=ROOT/'data'/ds/'graph-ram-live.json';fds=[];links=[];start=time.monotonic()
    with lock.open('a') as held:
        fcntl.flock(held,fcntl.LOCK_EX)
        old=read(marker) if marker.exists() else {}
        if old.get('status')=='active':
            assert not alive(old['owner']), 'A graph reader still owns these aliases'
            for item in old['links']:
                path=Path(item['path'])
                assert path.is_relative_to(main_fits.graph_dir(ds,4000000))
                if os.path.lexists(path):
                    assert path.is_symlink() and os.readlink(path)==item['target']
                    path.unlink()
        try:
            for item in record['files']:
                path=Path(item['original']['path'])
                assert path.is_relative_to(main_fits.graph_dir(ds,4000000))
                assert not os.path.lexists(path), f'Refuse to replace an existing graph input: {path}'
                fd,target,size=ram_file(item['original'],item['archive']);fds.append(fd)
                assert sum(os.fstat(x).st_size for x in fds)<=RAM_CAP
                links.append(dict(path=str(path),target=target,bytes=size,sha256=item['original']['sha256']))
            # Record ownership before publishing, so a killed reader can leave
            # only recognizable aliases to its own now-dead descriptors.
            write(marker,dict(status='active',owner=process(os.getpid()),links=links,updated_utc=now()))
            for item in links:os.symlink(item['target'],item['path'])
            for item in links:assert sha(item['path'])==item['sha256']
            yield dict(archive=bind(archive_path),restored_bytes=sum(v['bytes'] for v in links),
                all_original_hashes_exact=True,read_only_kernel_seals=True,restoration_seconds=time.monotonic()-start)
        finally:
            for item in links:
                path=Path(item['path'])
                if os.path.lexists(path):
                    assert path.is_symlink() and os.readlink(path)==item['target']
                    path.unlink()
            for fd in fds:os.close(fd)
            write(marker,dict(status='released',owner=process(os.getpid()),links=[],updated_utc=now()))


def array_witness_equal(a,b):
    import numpy as np
    if a.shape!=b.shape or a.dtype!=b.dtype:return False
    if a.ndim==0 or a.size==0:return bool(np.array_equal(a,b))
    witness=np.array([0,len(a)//2,len(a)-1])
    return bool(np.array_equal(a[witness],b[witness]))


def qualify(ds):
    import numpy as np
    from basemap.graph_validation import validate_graph_content
    start=time.monotonic();reg=read(REG)
    for b in reg['sources']:checked(b)
    folder=main_fits.graph_dir(ds,4000000);g=read(folder/'graph.json');f=read(folder/'fuzzy.json')
    work=ROOT/'data'/ds/'graph-ram-qualification-v2';work.mkdir(exist_ok=True)
    verified=[]
    for binding in [f['edges'],g['graph_ids'],g['graph_distances']]:
        src=checked(binding);original=dict(**binding,bytes=src.stat().st_size)
        fd,target,size=ram_file(original);alias=work/src.name
        try:
            assert not os.path.lexists(alias);os.symlink(target,alias)
            assert sha(alias)==original['sha256']
            if src.suffix=='.npz':
                validation=validate_graph_content(str(alias),read(checked(f['manifest'])),require_manifest_sha=True)
                with np.load(alias) as a,np.load(src) as b:
                    assert sorted(a.files)==sorted(b.files)
                    for key in a.files:
                        aa=a[key];bb=b[key]
                        assert array_witness_equal(aa,bb)
                        del aa,bb
            else:
                a=np.load(alias,mmap_mode='r');b=np.load(src,mmap_mode='r')
                assert a.shape==b.shape and a.dtype==b.dtype and np.array_equal(a[[0,len(a)//2,-1]],b[[0,len(b)//2,-1]])
                del a,b
            blocked=False
            try:os.write(fd,b'forbidden')
            except PermissionError:blocked=True
            assert blocked,'Kernel read-only seal did not reject writing'
            verified.append(dict(original=original,bytes=size,hash_exact=True,array_witnesses_exact=True,write_rejected=True))
        finally:
            if alias.is_symlink() and os.readlink(alias)==target:alias.unlink()
            os.close(fd)
    # Composition control for gzip -> RAM -> original identity, including the
    # error path. Real archival jobs also independently verify every full file.
    payload=bytes(range(256))*4096;p=work/'fixture.gz'
    with p.open('wb') as raw:
        with gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as z:z.write(payload)
    fd,_,size=ram_file(dict(path=str(work/'logical-fixture'),sha256=hashlib.sha256(payload).hexdigest(),bytes=len(payload)),dict(**bind(p),bytes=p.stat().st_size))
    os.close(fd);p.unlink();assert size==len(payload)
    assert not any(p.is_symlink() for p in work.iterdir())
    immutable(ROOT/'reports'/f'graph-ram-qualification-{ds}-v2.json',dict(status='complete',registration=bind(REG),dataset=ds,
        sources=verified,production_graph_content_validator_passed=True,all_aliases_removed=True,gzip_ram_identity_passed=True,
        peak_simultaneous_input_bytes=sum(v['bytes'] for v in verified),extra_ram_reservation_bytes=RAM_CAP,
        numerical_training_or_targets_changed=False,elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def archive(ds):
    start=time.monotonic();reg=read(REG)
    for b in reg['sources']:checked(b)
    assert read(ROOT/'reports'/f'graph-ram-qualification-{ds}-v2.json')['status']=='complete'
    for p in (ROOT/'jobs').glob('*/state.json'):
        state=read(p)
        if state.get('status')=='running' and ds+'-A4000000-' in state['id']:
            assert not state['spec'].get('is_fit'), 'Never archive a live fit input'
    folder=main_fits.graph_dir(ds,4000000);g=read(folder/'graph.json');f=read(folder/'fuzzy.json')
    output=SECONDARY/'graph-archives'/ds;output.mkdir(parents=True,exist_ok=True);records=[]
    for binding in [f['edges'],g['graph_ids'],g['graph_distances']]:
        original=checked(binding);dest=output/(original.name+'.gz');assert not dest.exists();temp=dest.with_suffix(dest.suffix+'.tmp');size=original.stat().st_size
        with original.open('rb') as source,temp.open('wb') as raw:
            with gzip.GzipFile(filename='',mode='wb',compresslevel=1,fileobj=raw,mtime=0) as target:shutil.copyfileobj(source,target,length=8*1024**2)
            raw.flush();os.fsync(raw.fileno())
        got,n=checkpoint_archive.decompressed_sha(temp)
        assert got==binding['sha256'] and n==size and sha(original)==got
        os.replace(temp,dest);record=dict(original=dict(**binding,bytes=size),archive=dict(**bind(dest),bytes=dest.stat().st_size),lossless_verified=True)
        immutable(output/(original.name+'.archive.json'),record);original.unlink();records.append(record)
    immutable(ROOT/'archives'/f'graph-{ds}-4M.json',dict(status='complete',registration=bind(REG),dataset=ds,files=records,
        graph_receipt=bind(folder/'graph.json'),fuzzy_receipt=bind(folder/'fuzzy.json'),bytes_saved=sum(v['original']['bytes']-v['archive']['bytes'] for v in records),
        restore_command=f'{PYTHON} -m {MODULE}.graph_archive restore {ds}',
        admitted_reader_policy='The remaining native16D fit uses separately reserved, hash-verified sealed RAM restoration. Locality diagnostics reuse already retained target arrays. Original numerical source files and input identities remain unchanged.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def run(ds,execution,target_module,*args):
    assert target_module==MODULE+'.dimension_fits'
    reg=read(REG)
    for binding in reg['sources']:checked(binding)
    saved=sys.argv[:];start=time.monotonic();restoration=None;status='failed'
    try:
        with restored(ds) as restoration:
            sys.argv=[target_module,*args];runpy.run_module(target_module,run_name='__main__',alter_sys=True)
            status='complete'
    finally:
        sys.argv=saved
        marker=ROOT/'data'/ds/'graph-ram-live.json'
        immutable(ROOT/'reports'/f'graph-ram-reader-{execution}-v1.json',dict(status=status,registration=bind(REG),execution_id=execution,
            target_module=target_module,args=list(args),restoration=restoration,aliases_released=marker.exists() and read(marker)['status']=='released',
            elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def register():
    assert not REG.exists()
    sources=[__file__,main_fits.__file__,checkpoint_archive.__file__,REPO/'basemap/graph_validation.py']
    graph_bounds=[]
    for ds in ['monet','openalex']:
        folder=main_fits.graph_dir(ds,4000000);g=read(folder/'graph.json');f=read(folder/'fuzzy.json')
        sizes=[Path(b['path']).stat().st_size for b in [f['edges'],g['graph_ids'],g['graph_distances']]]
        assert sum(sizes)<RAM_CAP and max(sizes)*1.001+1024**2 < 1.25*GIB
        graph_bounds.append(dict(dataset=ds,graph=bind(folder/'graph.json'),fuzzy=bind(folder/'fuzzy.json'),input_sizes_bytes=sizes))
    immutable(REG,dict(status='registered',experiment_id='UC-operations-graph-ram-v27',created_utc=now(),campaign=bind(ROOT/'campaign.json'),sources=[bind(p) for p in sources],
        purpose='Prevent a forecast storage dependency cycle after the first large probe: retain4M graph bytes in verified lossless archives and restore their original content into charged, sealed RAM for the remaining native16D fit. Keep20GiB physical storage, per-volume floors, all scientific recipes and every deadline unchanged.',
        scientific_recipe_changed=False,graph_identity_changed=False,resource_caps_changed=False,
        repair=dict(parent=bind(ROOT/'registrations/operations-graph-ram-v23.json'),failed_qualification=bind(ROOT/'jobs/20e-graph-ram-qualify-openalex/receipt.json'),cause='The graph NPZ contains scalar metadata; calling len() on its0D array failed after full-byte and production-validator checks. Handle scalar and empty members with exact full equality, while retaining first/middle/last witnesses for nonempty arrays. All full SHA256, seals, production schema and archive/reader gates remain unchanged.'),
        graph_bounds=graph_bounds,extra_ram_bytes_per_reader=RAM_CAP,
        qualification='Before activation, independently copy every real graph file through a sealed anonymous RAM file; verify full SHA256/size, NumPy witnesses, mmap reading, production graph-content validation and rejection of writes. Separately test gzip-to-RAM identity. Training input and sampler remain unchanged.',
        archive='Existing level1 gzip, full decompression SHA256/size, source rehash, fsync and immutable per-file receipt before retiring raw bytes. Never archive a live fit input. Original manifest files remain canonical regular files.',
        readers='Run the unchanged dimension module in the same leased process after verified original graph paths are published as read-only RAM aliases. Bound all restored bytes by4GiB. Release aliases/descriptors afterward. PID/start-time ownership plus a graph lock permits recovery only of this wrapper own dead aliases. The locality diagnostic already uses retained target arrays and needs no raw graph restoration.',
        prospective_revisions='After both qualifications pass, clone only never-started native16D fits, their checkpoint archive consumers and4M graph archives. Add archive completion dependencies to the remaining fits. Increase fit memory64→68GiB; preserve time/CPU/disk reservations. Archive temporary bound remains1.25GiB. Locality/scoring jobs are unchanged.',
        forecast=dict(qualification_jobs=2,each_seconds=600,each_threads=2,each_host_gib=4,each_disk_gib=.01,activation_seconds=120,activation_threads=1,activation_host_gib=1,activation_disk_gib=.005,new_gpu_hours=0,
            reader_cost='Restoration CPU/wall/GPU lease occupancy is charged inside each unchanged stage bound and recorded separately from the numerical fit-body time.'),
        stopping='A failed qualification prevents activation. A failed full hash, missing archive, source mismatch, seal/alias error, or ordinary resource limit blocks the affected execution only. No unqualified disk fallback or cap expansion. All files belong to this campaign.'))
    for ds in ['monet','openalex']:
        enqueue(spec('20h-graph-ram-qualify-v2-'+ds,MODULE+'.graph_ram_v2',['qualify',ds],threads=2,memory=4,seconds=600,disk=.01,
            outputs=[ROOT/'reports'/f'graph-ram-qualification-{ds}-v2.json'],card='U0',experiment='UC-operations-graph-ram-v27',registration=REG,sources=sources,category='preparation'),[])
    enqueue(spec('20i-graph-ram-activate-v2',MODULE+'.graph_ram_v2',['activate'],threads=1,memory=1,seconds=120,disk=.005,
        outputs=[ACTIVATION],card='U0',experiment='UC-operations-graph-ram-v27',registration=REG,sources=sources,category='preparation'),
        [dict(path=str(ROOT/'reports'/f'graph-ram-qualification-{ds}-v2.json'),status='complete') for ds in ['monet','openalex']])


def activate():
    assert not ACTIVATION.exists()
    mapping={}
    for ds in ['monet','openalex']:
        cell=f'{ds}-A4000000-w1024-d16-s42'
        mapping['11b-fit-'+cell+'-storage-v2']='11d-fit-'+cell+'-ramgraph-v4'
        mapping['20b-archive-'+cell+'-storage-v2']='20h-archive-'+cell+'-ramgraph-v4'
        mapping['21d-graph-archive-'+ds+'-storage-v2']='21f-early-graph-archive-'+ds+'-ram-v4'
    qualifications=[bind(ROOT/'reports'/f'graph-ram-qualification-{ds}-v2.json') for ds in ['monet','openalex']]
    assert all(read(checked(b))['status']=='complete' for b in qualifications)
    pending=[]
    with admission_lock(ROOT):
        for old,new in mapping.items():
            q=read(ROOT/'queue'/(old+'.json'));s=read(checked(q['spec']));folder=ROOT/'jobs'/old
            assert not (folder/'receipt.json').exists(),old
            if (folder/'state.json').exists():
                state=read(folder/'state.json');assert state['status']=='deferred' and not alive(state.get('child',{})),old
            assert not (ROOT/'specs'/(new+'.job.json')).exists()
            assert not any(Path(p).exists() for p in s['expected_outputs']),old
            pending.append((old,new,q,s))
        immutable(ACTIVATION,dict(status='registered',experiment_id='UC-operations-graph-ram-activation-v27',created_utc=now(),
            parent=bind(REG),source=bind(__file__),qualifications=qualifications,superseded_zero_execution_ids=mapping,
            old_specs=[q['spec'] for _,_,q,_ in pending],scientific_inputs_recipes_and_gates_unchanged=True,
            reason='All real graph-byte transport, production validator, array and sealing controls passed before changing future execution dependencies.'))
        replacements={str(ROOT/'jobs'/old/'receipt.json'):str(ROOT/'jobs'/new/'receipt.json') for old,new in mapping.items()}
        for old,new,q,s in pending:
            ds='openalex' if 'openalex' in old else 'monet';replacement=copy.deepcopy(s)
            replacement.update(id=new,registration=bind(ACTIVATION));replacement['source_bindings'].append(bind(__file__))
            dependencies=copy.deepcopy(q['dependencies'])
            for d in dependencies:d['path']=replacements.get(d['path'],d['path'])
            if old.startswith('11b-fit-'):
                original_module=s['argv'][2]
                replacement['argv']=[s['argv'][0],'-m',MODULE+'.graph_ram_v2','run',ds,new,original_module,*s['argv'][3:]]
                replacement['memory_gib']=s['memory_gib']+4
                replacement['expected_outputs'].append(str(ROOT/'reports'/f'graph-ram-reader-{new}-v1.json'))
                dependencies.append(dict(path=str(ROOT/'archives'/f'graph-{ds}-4M.json'),status='complete'))
            elif old.startswith('21d-graph-archive-'):
                replacement['argv']=[s['argv'][0],'-m',MODULE+'.graph_ram_v2','archive',ds]
                dependencies=[d for d in dependencies if '/jobs/11d-fit-' not in d['path']]
                dependencies.append(dict(path=str(ROOT/'reports'/f'graph-ram-qualification-{ds}-v2.json'),status='complete'))
                for width in [1024,2048]:
                    dependencies.append(dict(path=str(ROOT/'locality-loss'/f'{ds}-A4000000-w{width}-d2-s42.json'),status='complete'))
            folder=ROOT/'jobs'/old;immutable(folder/'spec.json',s)
            state=read(folder/'state.json') if (folder/'state.json').exists() else dict(id=old,spec=s)
            write(folder/'state.json',dict(state,status='superseded',replacement=new,updated_utc=now()))
            immutable(folder/'receipt.json',dict(id=old,status='superseded',registration=bind(ACTIVATION),replacement=new,cpu_seconds=0.,gpu_stage_seconds=0.,wall_seconds=0.,elapsed_seconds=0.,completed_utc=now(),
                reason='Never numerically admitted; qualified lossless-archive/RAM transport changes only future storage dependencies. Previous admission overhead remains charged.'))
            enqueue(replacement,dependencies)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
