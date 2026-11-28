"""Reversibly retire one completed, exactly reproducible campaign input cache."""
from .common import *
from .public_source import Source
from .stage_benchmarks import job
from . import physical_storage
import hashlib
import io
import mmap
import numpy as np
import shutil
import stat
import sys
import tempfile
import time

DATASET='jina-fineweb-en'
BASE=ROOT/'benchmarks'/DATASET/'4m'
TARGET=BASE/'materialized/train_vectors.npy'
GATHER=BASE/'materialized/gather_receipt.json'
QUAL=ROOT/'reports/completed-vector-cache-retirement-qualification-v1.json'
REG=ROOT/'registrations/completed-fineweb-vector-cache-retirement-v1.json'
OUT=ROOT/'reports/completed-fineweb-vector-cache-retirement-v1.json'


def header(path):
    with Path(path).open('rb') as f:
        version=np.lib.format.read_magic(f)
        assert version==(1,0)
        shape,fortran,dtype=np.lib.format.read_array_header_1_0(f)
        assert not fortran and dtype.kind=='f'
        size=f.tell();f.seek(0);raw=f.read(size)
    return raw,shape,dtype


def stream(source,rows,dtype,raw_header,output=None,batch=1024,expected=None):
    digest=hashlib.sha256(raw_header)
    if output is not None:output.write(raw_header)
    for start in range(0,len(rows),batch):
        stop=min(start+batch,len(rows))
        values=np.ascontiguousarray(source.read_rows(rows[start:stop],dtype=dtype),dtype=dtype)
        assert values.shape==(stop-start,source.shape[1]) and np.isfinite(values).all()
        payload=values.tobytes(order='C')
        if expected is not None:
            assert payload==np.ascontiguousarray(expected[start:stop]).tobytes(order='C')
            expected._mmap.madvise(mmap.MADV_DONTNEED)
        digest.update(payload)
        if output is not None:output.write(payload)
        source.release()
    return digest.hexdigest()


def consumers():
    """All three canonical fits and their six scored public panels are closed."""
    evidence=[]
    for method in ['N2','U2-d','U2-n60']:
        directory=BASE/method
        fit=directory/('fit_receipt.json' if method=='N2' else 'receipt.json')
        review=directory/'review.json'
        f,v=read(fit),read(review)
        assert f['status']=='complete' and v['status']=='passed' and not v['failures']
        assert v['fit_receipt']==bind(fit)
        evidence.extend([bind(fit),bind(review)])
        if method!='N2':assert f['input_artifacts']['train_vectors']==read(GATHER)['output']
        panels=list((ROOT/'benchmark-scores'/DATASET/method).glob('**/summary.json'))
        # The canonical result tree includes the 4M support level.
        if not panels:panels=list((ROOT/'benchmark-scores'/DATASET/'4m'/method).glob('**/summary.json'))
        assert len(panels)==6,(method,len(panels))
        for p in panels:
            assert read(p)['status']=='complete';evidence.append(bind(p))
    remaining=[]
    for p in (ROOT/'queue').glob('*.json'):
        q=read(p);identifier=q['id']
        if DATASET not in identifier or (ROOT/'queue-cancelled'/(identifier+'.json')).exists():continue
        receipt=ROOT/'jobs'/identifier/'receipt.json'
        if receipt.exists() and read(receipt)['status']=='complete':continue
        if identifier.startswith('retire-completed-'):continue
        spec=read(q['job']['path'])
        assert identifier=='region-purity-source-jina-fineweb-en-train_4m',identifier
        assert spec['argv'][2:]==[MODULE+'.region_purity_source','universe',DATASET,'train_4m']
        assert not spec['is_fit']
        remaining.append(dict(queue=bind(p),spec=q['job'],uses_original_verified_source=True))
    return dict(completed=evidence,remaining=remaining,
        independent_source_reader=bind(REPO/'experiments/openalex_scale48_20261024/region_purity_source.py'))


def open_users(path):
    target=Path(path);result=[]
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit() or int(proc.name)==os.getpid():continue
        try:
            for fd in (proc/'fd').iterdir():
                try:
                    if fd.resolve()==target:result.append(dict(pid=int(proc.name),kind='fd'));break
                except (OSError,RuntimeError):pass
            if str(target) in (proc/'maps').read_text():result.append(dict(pid=int(proc.name),kind='mmap'))
        except (OSError,PermissionError,ProcessLookupError):pass
    return result


def validate():
    q=read(QUAL);assert q['status']=='passed' and q['source']==bind(Path(__file__))
    if REG.exists():
        r=read(REG);assert r['source']==bind(Path(__file__)) and r['qualification']==bind(QUAL)
        assert r['gather']==bind(GATHER)
        for b in r['dependencies']:assert bind(b['path'])==b


def qualify():
    with tempfile.TemporaryDirectory(prefix='cache-retirement-qualification-',dir=ROOT/'data') as temp:
        root=Path(temp);rng=np.random.default_rng(251710)
        values=rng.normal(size=(37,9)).astype(np.float16);values[0,:4]=[0.,-0.,np.finfo(np.float16).tiny,np.finfo(np.float16).max]
        rows=rng.permutation(len(values)).astype(np.int64);path=root/'original.npy';np.save(path,values[rows])
        raw,shape,dtype=header(path)
        class Fixture:
            def __init__(self):self.shape=values.shape;self.releases=0
            def read_rows(self,selection,dtype):return values[selection].astype(dtype)
            def release(self):self.releases+=1
        for batch in [1,7,100]:
            source=Fixture();data=io.BytesIO();a=np.load(path,mmap_mode='r')
            digest=stream(source,rows,dtype,raw,data,batch,a)
            assert digest==sha(path) and data.getvalue()==path.read_bytes()
            assert source.releases==(len(rows)+batch-1)//batch
            a._mmap.close()
        # The retained header and verified source reconstruct the full NPY,
        # including signed zero, selector order and dtype, after cache removal.
        expected=path.read_bytes();path.unlink();restored=root/'restored.npy'
        with restored.open('xb') as f:stream(Fixture(),rows,dtype,raw,f,batch=7)
        assert restored.read_bytes()==expected
        np.testing.assert_array_equal(np.load(restored).view(np.uint16),values[rows].view(np.uint16))
        assert not TARGET.is_symlink() and TARGET.resolve().is_relative_to(ROOT)
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),
        full_npy_bytes_and_sha256_replayed_across_three_batch_sizes=True,
        exact_dtype_selector_order_signed_zero_and_extremal_finite_values=True,
        removal_and_restoration_replayed_on_synthetic_cache=True,source_pages_released_each_batch=True,
        no_production_file_changed=True,completed_utc=now()))
    print('Completed-cache retirement/reconstruction qualification passed.',flush=True)


def stage():
    validate();g=read(GATHER);b=g['output']
    assert g['status']=='complete' and g['rows']==4000000 and g['dimensions']==768 and g['dtype']=='<f2'
    assert TARGET.is_file() and not TARGET.is_symlink() and str(TARGET)==b['path']
    assert bind(TARGET)['sha256']==b['sha256'] and TARGET.stat().st_size==b['bytes']
    raw,shape,dtype=header(TARGET);assert shape==(4000000,768) and dtype==np.float16
    closure=consumers();assert not open_users(TARGET)
    immutable(REG,dict(status='registered',source=bind(Path(__file__)),qualification=bind(QUAL),
        gather=bind(GATHER),cache=b,header_hex=raw.hex(),shape=list(shape),dtype=dtype.str,
        dataset=DATASET,role='train_4m',consumer_closure=closure,
        dependencies=[bind(REPO/'experiments/openalex_scale48_20261024/public_source.py'),
            bind(REPO/'experiments/benchmark_20261019/source_store.py')],
        policy='Only this new campaign derived training-input cache. Before unlinking, stream every row again from the verified original source in declared role order, require the original entire NPY SHA256, recheck completed consumers and absence of open readers, and retain the exact header and restoration command. No fit, coordinate, score, graph, prior campaign or source-data artifact is removed.',
        restore_command=PYTHON+' -m '+MODULE+'.retire_completed_vector_cache restore',
        numerical_results_unchanged=True,registered_utc=now()))
    job('retire-completed-jina-fineweb-en-4m-vectors-v1',
        [PYTHON,'-m',MODULE+'.retire_completed_vector_cache','run'],seconds=600,threads=2,memory=4,disk=.002,
        outputs=[OUT],dependencies=[REG,QUAL],priority=90)
    print('Exact Fineweb cache retirement audit queued.',flush=True)


def run():
    validate();r=read(REG);start=time.monotonic();assert not OUT.exists()
    closure=consumers();assert not open_users(TARGET)
    identity=physical_storage.identity(TARGET);assert stat.S_ISREG(identity['mode']) and identity['links']==1
    assert identity['bytes']==r['cache']['bytes'] and sha(TARGET)==r['cache']['sha256']
    source=Source(DATASET);a=np.load(TARGET,mmap_mode='r')
    gathered=read(GATHER)
    assert source.manifest['manifest_id']==gathered['role_manifest_id']
    assert str(source.path)==gathered['role_manifest_path'] and sha(source.path)==gathered['role_manifest_sha256']
    assert source.store.dtype==a.dtype and source.store.shape[1]==a.shape[1]
    rows=source.arrays('train_4m')[0];assert len(rows)==a.shape[0]
    regenerated=stream(source.store,rows,np.dtype(r['dtype']),bytes.fromhex(r['header_hex']),expected=a)
    assert regenerated==r['cache']['sha256']
    a._mmap.close();source.close()
    assert physical_storage.identity(TARGET)==identity and sha(TARGET)==regenerated
    assert not open_users(TARGET);consumers()
    proof=ROOT/'reports/completed-fineweb-vector-cache-regeneration-proof-v1.json'
    immutable(proof,dict(status='passed',registration=bind(REG),original_cache=r['cache'],
        regenerated_full_npy_sha256=regenerated,every_source_row_bitwise_equal=True,
        source_role='train_4m',consumer_closure=closure,open_readers=[],source=bind(Path(__file__)),
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    # This copy is derived and has just been proven exactly reproducible.
    # Numerical outputs and all inherited inputs remain present and untouched.
    TARGET.unlink()
    immutable(OUT,dict(status='complete',registration=bind(REG),proof=bind(proof),
        retired_derived_cache=r['cache'],released_allocation_bytes=identity['allocated_bytes'],
        cache_residency='retired; restore byte-identically before any future consumer requiring this path',
        restoration_command=r['restore_command'],preserved_models_coordinates_scores_graphs_and_sources=True,
        numerical_results_changed=False,elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('Verified and retired derived Fineweb cache:',identity['allocated_bytes']/1024**3,'GiB.',flush=True)


def restore():
    validate();r=read(REG);assert read(OUT)['status']=='complete' and not TARGET.exists()
    resources=read(ROOT/'campaign.json')['resources'];size=r['cache']['bytes']
    assert physical_storage.disk_used(ROOT)+size<resources['new_disk_bytes_cap']
    assert shutil.disk_usage(ROOT).free-size>resources['data_free_floor_gib']*1024**3
    source=Source(DATASET);rows=source.arrays('train_4m')[0]
    temp=TARGET.with_name(TARGET.name+'.restore-v1.tmp');assert not temp.exists()
    with temp.open('xb') as f:
        digest=stream(source.store,rows,np.dtype(r['dtype']),bytes.fromhex(r['header_hex']),f)
        f.flush();os.fsync(f.fileno())
    source.close();assert digest==r['cache']['sha256']==sha(temp) and temp.stat().st_size==size
    os.link(temp,TARGET);temp.unlink()
    immutable(ROOT/'reports/completed-fineweb-vector-cache-restored-v1.json',dict(status='complete',
        registration=bind(REG),restored_cache=r['cache'],completed_utc=now()))
    print('Original Fineweb cache restored byte-identically.',flush=True)


if __name__=='__main__':globals()[sys.argv[1]]()
