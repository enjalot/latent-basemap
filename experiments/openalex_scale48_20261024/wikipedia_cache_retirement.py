"""Exact, reversible retirement of the completed Wikipedia training cache."""
from .common import *
from . import retire_minilm_mix_vector_cache as prior
from . import minilm_cache_shard_retirement as pieces
from .public_source import Source
from .queue_phase_v11 import injected
from .scheduler_phase_v3 import validate as validate_job
from .stage_benchmarks import job
import hashlib
import io
import numpy as np
import shutil
import stat
import sys
import tempfile
import time

DATASET='minilm-wikipedia-en'
BASE=ROOT/'benchmarks'/DATASET/'4m'
TARGET=BASE/'materialized/train_vectors.npy'
GATHER=BASE/'materialized/gather_receipt.json'
QUAL=ROOT/'reports/wikipedia-cache-retirement-qualification-v1.json'
REG=ROOT/'registrations/wikipedia-cache-retirement-v1.json'
PARTS=ROOT/'reports/wikipedia-cache-regeneration-pieces-v1'
PROOF=ROOT/'reports/wikipedia-cache-regeneration-proof-v1.json'
OUT=ROOT/'reports/wikipedia-cache-retirement-v1.json'
SELF=MODULE+'.wikipedia_cache_retirement'
COUNT=4000000
PIECE=500000
DEPENDENCIES=list(dict.fromkeys([*prior.READER_DEPENDENCIES,Path(prior.__file__),Path(pieces.__file__),
    Path(__file__).with_name('queue_phase_v11.py'),Path(__file__).with_name('wiki_scores.py'),
    Path(__file__).with_name('wiki_score_review.py'),Path(__file__).with_name('baseline_catalog.py'),
    Path(__file__).with_name('baseline_catalog_identity_v2.py'),Path(__file__).with_name('legacy_identity.py'),
    Path(__file__).with_name('metric_profiles.py')]))


def part_path(i):return PARTS/f'part{i:02d}.json'


def spec(part=None):
    args=['finalize'] if part is None else ['part',str(part)]
    identifier='wikipedia-cache-retirement-final-v1' if part is None else f'wikipedia-cache-regeneration-part{part:02d}-v1'
    return dict(id=identifier,argv=[PYTHON,'-m',SELF,*args],seconds=600,threads=2,memory_gib=4,
        disk_gib=.002,gpu=False,is_fit=False,env={},expected_outputs=[str(OUT if part is None else part_path(part))])


def classify(s):
    argv=s['argv'];assert not s['is_fit'] and len(argv)>=4 and argv[:2]==[PYTHON,'-m']
    assert str(TARGET) not in json.dumps(s)
    module,args=argv[2],argv[3:]
    if module==SELF:
        part=None if args==['finalize'] else int(args[1])
        if part is not None:pieces.bounds(part);assert args==['part',str(part)]
        assert s==spec(part)
    elif module==MODULE+'.wiki_scores':
        if args[0]=='truth-review':assert len(args)==3 and args[1]==DATASET and args[2] in ['dev_queries','train_512k']
        else:
            assert len(args)==4 and args[0]==DATASET and args[1] in ['N2','U2-d','U2-n60']
            assert args[2] in ['dev_queries','train_512k'] and args[3] in ['ref-train-4m','ref-heldout']
    elif module==MODULE+'.wiki_score_review':
        assert len(args)==2 and args[0]==DATASET and args[1] in ['N2','U2-d','U2-n60']
    elif module in [MODULE+'.baseline_catalog',MODULE+'.baseline_catalog_identity_v2']:
        keys=[DATASET+'-524288-'+method for method in ['N2','U2-n60']]
        if module.endswith('.baseline_catalog'):assert len(args)==2 and args[0]=='validate' and args[1] in keys
        else:assert len(args)==1 and args[0] in keys
    else:
        condition=injected(prior.density_condition,DATASET=DATASET)
        path=injected(prior.density_path,density_condition=condition)
        return injected(prior.classify,DATASET=DATASET,TARGET=TARGET,GATHER=GATHER,
            density_condition=condition,density_path=path)(s)
    return dict(module=module,reader_source=bind(REPO/Path(module.replace('.','/')+'.py')),
        scope='Bounded exact cache proof, or original-role Wikipedia coordinates/truth/source scoring. No pending training-cache consumer.')


def consumers():
    evidence=[];gather=read(GATHER)
    for method in ['N2','U2-d','U2-n60']:
        directory=BASE/method;fit=directory/('fit_receipt.json' if method=='N2' else 'receipt.json')
        review=directory/'review.json';f,v=read(fit),read(review)
        assert f['status']=='complete' and v['status']=='passed' and not v['failures']
        assert v['fit_receipt']==bind(fit);evidence.extend([bind(fit),bind(review)])
        if method!='N2':
            assert f['input_artifacts']['train_vectors']==gather['output']
            projection=directory/'projection/receipt.json';p=read(projection)
            assert p['status']=='complete' and p['fit_receipt_sha256']==sha(fit)
            assert p['saved_train_coordinates']['unchanged_after_insertion']
            for key in ['passed','whole_vs_chunked_bit_exact','whole_vs_reversed_order_bit_exact']:
                assert p['insertion_batch_permutation_qualification'][key]
            evidence.append(bind(projection))
    search=BASE/'source-search/search_receipt.json';r=read(search)
    assert r['status']=='complete' and r['reference_rows']==COUNT and r['dimensions']==384 and r['test_gate'] is None
    assert r['role_manifest_id']==gather['role_manifest_id'] and r['role_manifest_sha256']==gather['role_manifest_sha256']
    assert set(r['exact_sample_audit'])=={'dev_queries','projection','ref_heldout'}
    assert all(v['gate']['passed'] for v in r['exact_sample_audit'].values());evidence.append(bind(search))
    remaining=[]
    for p in (ROOT/'queue').glob('*.json'):
        q=read(p);identifier=q['id']
        if (ROOT/'queue-cancelled'/(identifier+'.json')).exists():continue
        receipt=ROOT/'jobs'/identifier/'receipt.json'
        if receipt.exists() and read(receipt)['status']=='complete':continue
        s=read(q['job']['path']);assert str(TARGET) not in json.dumps(s),identifier
        if DATASET not in identifier and DATASET not in json.dumps(s) and s['argv'][2]!=SELF:continue
        remaining.append(dict(queue=bind(p),spec=q['job'],classification=classify(s)))
    return dict(completed=evidence,remaining=remaining,dependencies=[bind(p) for p in DEPENDENCIES],
        all_training_and_projection_cache_consumers_complete=True,original_partial_roles_preserved=True,
        available_public_panels_per_method=4,unavailable_12m_panel_not_substituted=True,
        pending_public_panels_not_claimed_complete=True)


def validate():
    q=read(QUAL);assert q['status']=='passed' and q['source']==bind(__file__)
    for b in q['dependencies']:assert bind(b['path'])==b
    if REG.exists():
        r=read(REG);assert r['source']==bind(__file__) and r['qualification']==bind(QUAL) and r['gather']==bind(GATHER)


def qualify():
    with tempfile.TemporaryDirectory(prefix='wiki-cache-proof-',dir=ROOT/'data') as temp:
        p=Path(temp)/'cache.npy';rng=np.random.default_rng(260306)
        values=rng.normal(size=(37,9)).astype(np.float16);values[0,:4]=[0.,-0.,np.finfo(np.float16).tiny,np.finfo(np.float16).max]
        rows=rng.permutation(37);np.save(p,values[rows]);cache=np.load(p,mmap_mode='r')
        class Fixture:
            shape=values.shape
            def read_rows(self,selection,dtype):return values[selection].astype(dtype)
            def release(self):pass
        records=[];payloads=[]
        for i in range(4):
            start,stop=pieces.bounds(i,37,10);buffer=io.BytesIO()
            digest=prior.stream(Fixture(),rows[start:stop],cache.dtype,b'',buffer,3,cache[start:stop])
            records.append(dict(status='passed',part=i,row_start=start,row_stop=stop,
                every_source_row_bitwise_equal=True,regenerated_raw_payload_sha256=digest));payloads.append(buffer.getvalue())
        pieces.verify_parts(cache,records,37,10)
        raw,_,dtype=prior.header(p);regenerated=raw+b''.join(payloads)
        assert regenerated==p.read_bytes() and hashlib.sha256(regenerated).hexdigest()==sha(p)
        invalid=[records[:-1],records[::-1],[dict(records[0],row_start=1),*records[1:]],
            [dict(records[0],row_stop=9),*records[1:]],[dict(records[0],regenerated_raw_payload_sha256='0'*64),*records[1:]],
            [dict(records[0],every_source_row_bitwise_equal=False),*records[1:]]]
        for candidate in invalid:
            try:pieces.verify_parts(cache,candidate,37,10)
            except AssertionError:pass
            else:raise AssertionError('Invalid piece proof accepted')
        cache._mmap.close();original=p.read_bytes();p.unlink()
        with p.open('xb') as f:prior.stream(Fixture(),rows,dtype,raw,f,batch=7)
        assert p.read_bytes()==original
    for i in [*range(8),None]:validate_job(spec(i),read(ROOT/'campaign.json'));classify(spec(i))
    invalid=[dict(spec(0),is_fit=True),dict(spec(0),id='unknown'),dict(spec(0),memory_gib=8),
        dict(spec(0),argv=[PYTHON,'-m',SELF,'part','8']),
        dict(argv=[PYTHON,'-m',MODULE+'.wiki_scores',DATASET,'N2','test_queries','ref-heldout'],is_fit=False),
        dict(argv=[PYTHON,'-m',MODULE+'.wiki_scores',DATASET,'N2','dev_queries','3x-train-4m'],is_fit=False),
        dict(argv=[PYTHON,'-m',MODULE+'.unknown',DATASET],is_fit=False),
        dict(argv=[PYTHON,'-m',MODULE+'.wiki_scores',str(TARGET)],is_fit=False)]
    for candidate in invalid:
        try:classify(candidate)
        except (AssertionError,ValueError,IndexError):pass
        else:raise AssertionError('Unsafe consumer accepted')
    closure=consumers();assert not prior.open_users(TARGET)
    from .wiki_scores import coordinates
    deny={'active':True};blocked=[]
    def audit(event,args):
        if event=='open' and deny['active'] and isinstance(args[0],(str,bytes,os.PathLike)):
            if Path(os.fsdecode(args[0])).resolve()==TARGET.resolve():
                blocked.append(str(args[0]));raise PermissionError('Retired-cache reader fixture')
    sys.addaudithook(audit)
    try:
        try:TARGET.open('rb')
        except PermissionError:pass
        else:raise AssertionError('Cache denial inactive')
        for method in ['N2','U2-d','U2-n60']:
            maps,_=coordinates(DATASET,method);assert set(maps)=={'train_4m','dev_queries','ref_heldout','proj_4m'}
            for value,_ in maps.values():value._mmap.close()
        source=Source(DATASET)
        for role in ['train_512k','train_2m','train_4m','ref_heldout']:
            a=source.vectors(role,np.arange(16));assert a.shape==(16,384) and np.isfinite(a).all()
        source.close();assert len(blocked)==1
    finally:deny['active']=False
    immutable(QUAL,dict(status='passed',source=bind(__file__),dependencies=[bind(p) for p in DEPENDENCIES],
        synthetic_parts=4,invalid_piece_proofs_rejected=6,invalid_consumers_rejected=len(invalid),virtual_bounded_jobs=9,
        exact_fp16_header_signed_zero_selector_order_and_full_sha_reconstruction=True,
        synthetic_removal_and_restore_verified=True,all_three_actual_coordinate_readers_with_cache_open_denied=True,
        original_source_rows_read_with_cache_open_denied=64,actual_consumer_closure=closure,
        no_production_file_changed=True,completed_utc=now()))
    print('Wikipedia exact cache retirement qualified.',flush=True)


def stage():
    validate();g=read(GATHER);b=g['output'];identity=prior.physical_storage.identity(TARGET)
    assert g['status']=='complete' and g['rows']==COUNT and g['dimensions']==384 and g['dtype']=='<f2'
    assert not TARGET.is_symlink() and TARGET.resolve().is_relative_to(ROOT) and str(TARGET)==b['path']
    assert stat.S_ISREG(identity['mode']) and identity['links']==1 and identity['bytes']==b['bytes'] and sha(TARGET)==b['sha256']
    raw,shape,dtype=prior.header(TARGET);assert shape==(COUNT,384) and dtype==np.float16
    closure=consumers();assert not prior.open_users(TARGET)
    immutable(REG,dict(status='registered',source=bind(__file__),qualification=bind(QUAL),gather=bind(GATHER),
        cache=b,cache_identity=identity,header_hex=raw.hex(),shape=list(shape),dtype=dtype.str,dataset=DATASET,
        consumer_closure=closure,parts=8,rows_per_part=PIECE,
        policy='Compare every source row bytewise against the derived cache in disjoint complete original-order pieces. Recheck all piece payloads, original full NPY digest/header, unchanged physical identity, completed consumers and absence of open readers before unlinking only this derived copy.',
        restore_command=PYTHON+' -m '+SELF+' restore',registered_utc=now()))
    for i in [*range(8),None]:
        s=spec(i);validate_job(s,read(ROOT/'campaign.json'))
        deps=[REG,QUAL] if i is not None else [REG,QUAL,*[part_path(j) for j in range(8)]]
        job(s['id'],s['argv'],seconds=600,threads=2,memory=4,disk=.002,outputs=s['expected_outputs'],dependencies=deps,priority=89 if i is not None else 88)
    print('Eight exact source reconstruction pieces and final audit queued.',flush=True)


def part(number):
    i=int(number);start,stop=pieces.bounds(i);validate();r=read(REG);began=time.monotonic()
    assert prior.physical_storage.identity(TARGET)==r['cache_identity']
    source=Source(DATASET);cache=np.load(TARGET,mmap_mode='r');g=read(GATHER)
    assert source.manifest['manifest_id']==g['role_manifest_id'] and sha(source.path)==g['role_manifest_sha256']
    assert source.store.dtype==cache.dtype and source.store.shape[1]==cache.shape[1]
    rows=source.arrays('train_4m')[0];assert len(rows)==len(cache)==COUNT
    digest=prior.stream(source.store,rows[start:stop],np.dtype(r['dtype']),b'',expected=cache[start:stop])
    assert digest==pieces.piece_hash(cache[start:stop]);cache._mmap.close();source.close()
    assert prior.physical_storage.identity(TARGET)==r['cache_identity']
    immutable(part_path(i),dict(status='passed',registration=bind(REG),source=bind(__file__),part=i,row_start=start,row_stop=stop,
        regenerated_raw_payload_sha256=digest,every_source_row_bitwise_equal=True,cache_identity=r['cache_identity'],
        elapsed_seconds=time.monotonic()-began,completed_utc=now()))
    print('Verified Wikipedia cache piece',i,flush=True)


def finalize():
    validate();r=read(REG);began=time.monotonic();assert not OUT.exists()
    records=[read(part_path(i)) for i in range(8)]
    for record in records:assert record['registration']==bind(REG) and record['cache_identity']==r['cache_identity'] and record['source']==bind(__file__)
    closure=consumers();assert not prior.open_users(TARGET) and prior.physical_storage.identity(TARGET)==r['cache_identity']
    cache=np.load(TARGET,mmap_mode='r');pieces.verify_parts(cache,records);cache._mmap.close()
    digest=sha(TARGET);assert digest==r['cache']['sha256'] and prior.header(TARGET)[0].hex()==r['header_hex']
    consumers();assert not prior.open_users(TARGET) and prior.physical_storage.identity(TARGET)==r['cache_identity']
    immutable(PROOF,dict(status='passed',registration=bind(REG),pieces=[bind(part_path(i)) for i in range(8)],
        original_cache=r['cache'],verified_full_npy_sha256=digest,every_source_row_bitwise_equal=True,
        every_piece_rechecked_against_unchanged_cache=True,exact_original_header_retained=True,consumer_closure=closure,
        proof='All original-order source payload bytes equal the cache. Final cache SHA and header match the original binding, proving exact complete NPY reconstruction without combining digest strings.',
        elapsed_seconds=time.monotonic()-began,completed_utc=now()))
    TARGET.unlink()
    immutable(OUT,dict(status='complete',registration=bind(REG),proof=bind(PROOF),retired_derived_cache=r['cache'],
        released_allocation_bytes=r['cache_identity']['allocated_bytes'],restoration_command=r['restore_command'],
        preserved_models_coordinates_scores_graphs_and_sources=True,numerical_results_changed=False,
        elapsed_seconds=time.monotonic()-began,completed_utc=now()))
    print('Retired only the byte-identically reproducible Wikipedia training cache.',flush=True)


def restore():
    validate();r=read(REG);assert read(OUT)['status']=='complete' and not TARGET.exists()
    resources=read(ROOT/'campaign.json')['resources'];size=r['cache']['bytes']
    assert prior.physical_storage.disk_used(ROOT)+size<resources['new_disk_bytes_cap']
    assert shutil.disk_usage(ROOT).free-size>resources['data_free_floor_gib']*1024**3
    source=Source(DATASET);rows=source.arrays('train_4m')[0];temp=TARGET.with_name(TARGET.name+'.restore-v1.tmp')
    assert not temp.exists()
    with temp.open('xb') as f:
        digest=prior.stream(source.store,rows,np.dtype(r['dtype']),bytes.fromhex(r['header_hex']),f)
        f.flush();os.fsync(f.fileno())
    source.close();assert digest==r['cache']['sha256']==sha(temp) and temp.stat().st_size==size
    os.link(temp,TARGET);temp.unlink()
    immutable(ROOT/'reports/wikipedia-cache-restored-v1.json',dict(status='complete',registration=bind(REG),restored_cache=r['cache'],completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
