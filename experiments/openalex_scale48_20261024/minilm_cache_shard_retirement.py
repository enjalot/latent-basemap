"""Bounded exact regeneration pieces after the unsplit cache audit timed out."""
from .common import *
from . import retire_minilm_mix_vector_cache as original
from .queue_phase_v11 import injected
from .scheduler_phase_v3 import validate as validate_job
from .stage_benchmarks import job
import hashlib
import io
import mmap
import numpy as np
import stat
import sys
import tempfile
import time

QUAL=ROOT/'reports/minilm-mix-sharded-cache-retirement-qualification-v1.json'
REG=ROOT/'registrations/completed-minilm-mix-vector-cache-retirement-v2.json'
BASE=ROOT/'reports/minilm-mix-cache-regeneration-pieces-v1'
PROOF=ROOT/'reports/completed-minilm-mix-vector-cache-regeneration-proof-v2.json'
OUT=ROOT/'reports/completed-minilm-mix-vector-cache-retirement-v2.json'
FAILED=ROOT/'jobs/retire-completed-minilm-mix-4m-vectors-v1/receipt.json'
COUNT=4000000
PIECE=500000


def bounds(part,total=COUNT,size=PIECE):
    assert isinstance(part,int) and 0<=part<(total+size-1)//size
    return part*size,min((part+1)*size,total)


def piece_path(part):return BASE/f'part{part:02d}.json'


def piece_hash(array,batch=1024):
    digest=hashlib.sha256()
    for start in range(0,len(array),batch):
        digest.update(np.ascontiguousarray(array[start:start+batch]).tobytes())
        if hasattr(array,'_mmap'):array._mmap.madvise(mmap.MADV_DONTNEED)
    return digest.hexdigest()


def verify_parts(cache,records,total=COUNT,size=PIECE):
    assert len(records)==(total+size-1)//size and len(cache)==total
    for i,record in enumerate(records):
        start,stop=bounds(i,total,size)
        assert record['status']=='passed' and record['part']==i and record['row_start']==start and record['row_stop']==stop
        assert record['every_source_row_bitwise_equal'] is True
        assert piece_hash(cache[start:stop])==record['regenerated_raw_payload_sha256']


def classify(spec):
    if spec['argv'][2]!=MODULE+'.minilm_cache_shard_retirement':return original.classify(spec)
    assert not spec['is_fit'] and not spec['gpu'] and spec['argv'][:2]==[PYTHON,'-m']
    args=spec['argv'][3:]
    if args==['finalize']:
        assert spec['id']=='minilm-mix-cache-retirement-final-v2'
    else:
        assert len(args)==2 and args[0]=='part'
        part=int(args[1]);bounds(part)
        assert args[1]==str(part) and spec['id']==f'minilm-mix-cache-regeneration-part{part:02d}-v1'
    assert spec['seconds']==600 and spec['threads']==2 and spec['memory_gib']==4 and spec['disk_gib']==.002
    return dict(module=MODULE+'.minilm_cache_shard_retirement',reader_source=bind(__file__),
        scope='Exact bounded regeneration comparison or final full-file/piece proof and sole derived-cache retirement.')


def consumers():return injected(original.consumers,classify=classify)()


def validate():
    original.validate();q=read(QUAL)
    assert q['status']=='passed' and q['source']==bind(__file__)
    for b in q['bindings']:assert bind(b['path'])==b
    if REG.exists():
        r=read(REG);assert r['source']==bind(__file__) and r['qualification']==bind(QUAL)
        assert r['original_registration']==bind(original.REG) and r['failed_unsplit_attempt']==bind(FAILED)


def spec(part=None):
    args=['finalize'] if part is None else ['part',str(part)]
    identifier='minilm-mix-cache-retirement-final-v2' if part is None else f'minilm-mix-cache-regeneration-part{part:02d}-v1'
    output=OUT if part is None else piece_path(part)
    return dict(id=identifier,argv=[PYTHON,'-m',MODULE+'.minilm_cache_shard_retirement',*args],
        seconds=600,threads=2,memory_gib=4,disk_gib=.002,gpu=False,is_fit=False,env={},expected_outputs=[str(output)])


def qualify():
    original.validate();failure=read(FAILED)
    assert failure['status']=='failed' and failure['returncode']==124 and not original.OUT.exists()
    with tempfile.TemporaryDirectory(prefix='minilm-cache-piece-fixture-',dir=ROOT/'data') as temp:
        p=Path(temp)/'cache.npy';rng=np.random.default_rng(260004)
        values=rng.normal(size=(37,9)).astype(np.float32);values[0,:4]=[0.,-0.,np.finfo(np.float32).tiny,np.finfo(np.float32).max]
        rows=rng.permutation(37);np.save(p,values[rows]);cache=np.load(p,mmap_mode='r')
        class Source:
            shape=values.shape
            def read_rows(self,selection,dtype):return values[selection].astype(dtype)
            def release(self):pass
        records=[];pieces=[]
        for i in range(4):
            start,stop=bounds(i,37,10);buffer=io.BytesIO()
            digest=original.stream(Source(),rows[start:stop],cache.dtype,b'',buffer,3,cache[start:stop])
            assert digest==piece_hash(cache[start:stop])
            records.append(dict(status='passed',part=i,row_start=start,row_stop=stop,
                every_source_row_bitwise_equal=True,regenerated_raw_payload_sha256=digest));pieces.append(buffer.getvalue())
        verify_parts(cache,records,37,10)
        header,_,_=original.header(p)
        regenerated=header+b''.join(pieces);assert regenerated==p.read_bytes() and hashlib.sha256(regenerated).hexdigest()==sha(p)
        invalid=[records[:-1],records[::-1],[dict(records[0],row_start=1),*records[1:]],
            [dict(records[0],row_stop=9),*records[1:]],[dict(records[0],regenerated_raw_payload_sha256='0'*64),*records[1:]],
            [dict(records[0],every_source_row_bitwise_equal=False),*records[1:]]]
        for candidate in invalid:
            try:verify_parts(cache,candidate,37,10)
            except AssertionError:pass
            else:raise AssertionError('Invalid piece proof accepted')
        cache._mmap.close();p.unlink();p.write_bytes(regenerated);assert p.read_bytes()==regenerated
    for i in [*range(8),None]:
        s=spec(i);validate_job(s,read(ROOT/'campaign.json'));classify(s)
    for bad in [dict(spec(0),is_fit=True),dict(spec(0),argv=[PYTHON,'-m',MODULE+'.minilm_cache_shard_retirement','part','8']),
        dict(spec(0),id='unknown'),dict(spec(0),memory_gib=8)]:
        try:classify(bad)
        except (AssertionError,ValueError,IndexError):pass
        else:raise AssertionError('Unknown self-consumer accepted')
    closure=consumers();assert not original.open_users(original.TARGET)
    immutable(QUAL,dict(status='passed',source=bind(__file__),bindings=[bind(original.__file__),bind(original.REG),bind(original.QUAL),bind(FAILED),bind(Path(__file__).with_name('queue_phase_v11.py'))],
        synthetic_piece_count=4,irregular_final_piece_and_original_order_verified=True,
        exact_signed_zero_dtype_header_full_reconstructed_file_and_sha256=True,
        invalid_piece_proofs_rejected=6,invalid_self_consumers_rejected=4,virtual_bounded_jobs=9,
        original_stream_byte_comparison_unchanged=True,actual_consumer_closure=closure,
        no_production_rows_reconstructed_or_file_changed=True,completed_utc=now()))
    print('MiniLM cache piece proof qualified: exact concatenation, six invalid proofs, nine bounded jobs.',flush=True)


def stage():
    validate();r=read(original.REG);identity=original.physical_storage.identity(original.TARGET)
    assert stat.S_ISREG(identity['mode']) and identity['links']==1 and identity['bytes']==r['cache']['bytes']
    assert original.header(original.TARGET)[0].hex()==r['header_hex'];closure=consumers()
    immutable(REG,dict(status='registered',source=bind(__file__),qualification=bind(QUAL),original_registration=bind(original.REG),
        failed_unsplit_attempt=bind(FAILED),cache_identity=identity,consumer_closure=closure,parts=8,rows_per_part=PIECE,
        policy='Every source row is compared bytewise in disjoint complete original-order pieces. Finalization rereads all cache piece digests and its full original NPY digest, checks unchanged file identity and consumers, then unlinks only the proven derived copy. No concatenated source SHA is inferred from concatenating digest strings.',
        restore_command=PYTHON+' -m '+MODULE+'.minilm_cache_shard_retirement restore',registered_utc=now()))
    for i in [*range(8),None]:
        s=spec(i);validate_job(s,read(ROOT/'campaign.json'))
        deps=[REG,QUAL] if i is not None else [REG,QUAL,*[piece_path(j) for j in range(8)]]
        job(s['id'],s['argv'],seconds=600,threads=2,memory=4,disk=.002,outputs=s['expected_outputs'],dependencies=deps,priority=89 if i is not None else 88)
    print('Eight bounded MiniLM cache proof pieces and final audit staged.',flush=True)


def part(number):
    part=int(number);start,stop=bounds(part);validate();r=read(REG);base=read(original.REG);started=time.monotonic()
    assert original.physical_storage.identity(original.TARGET)==r['cache_identity']
    source=original.Source(original.DATASET);cache=np.load(original.TARGET,mmap_mode='r')
    gather=read(original.GATHER)
    assert source.manifest['manifest_id']==gather['role_manifest_id'] and bind(source.path)['sha256']==gather['role_manifest_sha256']
    assert source.store.dtype==cache.dtype and source.store.shape[1]==cache.shape[1]
    rows=source.arrays('train_4m')[0];assert len(rows)==len(cache)==COUNT
    digest=original.stream(source.store,rows[start:stop],np.dtype(base['dtype']),b'',expected=cache[start:stop])
    assert digest==piece_hash(cache[start:stop])
    cache._mmap.close();source.close()
    assert original.physical_storage.identity(original.TARGET)==r['cache_identity']
    immutable(piece_path(part),dict(status='passed',registration=bind(REG),source=bind(__file__),part=part,row_start=start,row_stop=stop,
        regenerated_raw_payload_sha256=digest,every_source_row_bitwise_equal=True,cache_identity=r['cache_identity'],
        elapsed_seconds=time.monotonic()-started,completed_utc=now()))
    print('Verified cache piece',part,stop-start,'rows.',flush=True)


def finalize():
    validate();r=read(REG);base=read(original.REG);started=time.monotonic();assert not OUT.exists()
    records=[read(piece_path(i)) for i in range(8)]
    for record in records:assert record['registration']==bind(REG) and record['cache_identity']==r['cache_identity'] and record['source']==bind(__file__)
    assert not original.open_users(original.TARGET);closure=consumers()
    assert original.physical_storage.identity(original.TARGET)==r['cache_identity']
    cache=np.load(original.TARGET,mmap_mode='r');verify_parts(cache,records);cache._mmap.close()
    digest=sha(original.TARGET);assert digest==base['cache']['sha256']
    assert original.header(original.TARGET)[0].hex()==base['header_hex']
    consumers();assert not original.open_users(original.TARGET)
    assert original.physical_storage.identity(original.TARGET)==r['cache_identity']
    immutable(PROOF,dict(status='passed',registration=bind(REG),pieces=[bind(piece_path(i)) for i in range(8)],
        original_cache=base['cache'],verified_full_npy_sha256=digest,every_source_row_bitwise_equal=True,
        every_piece_rechecked_against_unchanged_cache=True,exact_original_header_retained=True,consumer_closure=closure,
        proof='Original-order source piece bytes equal all cache payload bytes. Final complete-cache SHA and header equal the original NPY binding. Thus reconstructing the header and those source pieces reproduces the entire original file.',
        elapsed_seconds=time.monotonic()-started,completed_utc=now()))
    original.TARGET.unlink()
    immutable(OUT,dict(status='complete',registration=bind(REG),proof=bind(PROOF),retired_derived_cache=base['cache'],
        released_allocation_bytes=r['cache_identity']['allocated_bytes'],restoration_command=r['restore_command'],
        preserved_models_coordinates_scores_graphs_and_sources=True,numerical_results_changed=False,
        elapsed_seconds=time.monotonic()-started,completed_utc=now()))
    print('Exact piece proof complete; retired only the derived MiniLM-mix vector cache.',flush=True)


def restore():
    validate();return injected(original.restore,OUT=OUT)()


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
