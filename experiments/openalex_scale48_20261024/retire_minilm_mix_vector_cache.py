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

DATASET='minilm-mix'
BASE=ROOT/'benchmarks'/DATASET/'4m'
TARGET=BASE/'materialized/train_vectors.npy'
GATHER=BASE/'materialized/gather_receipt.json'
QUAL=ROOT/'reports/minilm-mix-vector-cache-retirement-qualification-v1.json'
REG=ROOT/'registrations/completed-minilm-mix-vector-cache-retirement-v1.json'
OUT=ROOT/'reports/completed-minilm-mix-vector-cache-retirement-v1.json'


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


READER_MODULES=[MODULE+'.benchmark_scores',MODULE+'.benchmark_scaling',MODULE+'.density_source_audit',
    MODULE+'.bounded_support_forecast',MODULE+'.benchmark_score_review',MODULE+'.region_purity_source',
    MODULE+'.truth_memory_admission','experiments.benchmark_20261019.truth_roles',
    *[MODULE+'.'+name for name in ['map_tissue','map_tissue_mass_v2','benchmark_density','density_map',
        'density_pool_check','density_shape','density_source']]]
READER_DEPENDENCIES=[REPO/Path(module.replace('.','/')+'.py') for module in READER_MODULES]+[
    REPO/'experiments/openalex_scale48_20261024/public_source.py',
    REPO/'experiments/benchmark_20261019/source_store.py',
    REPO/'experiments/benchmark_20261019/review_public_truth_execution_v4.py',
    REPO/'experiments/benchmark_20261019/density_curve_score_v4.py',
    REPO/'experiments/benchmark_20261019/truth_gpu.py',
    REPO/'experiments/benchmark_20261019/metrics.py',
    REPO/'experiments/metrics/density_v3.py',REPO/'experiments/metrics/collapse_fog.py',
    REPO/'experiments/openalex_scale48_20261024/queue_phase_v5.py']


def density_condition(key,role):
    catalog=read(ROOT/'registrations/benchmark-density-catalog-v1.json')
    c=next(v for v in catalog['conditions'] if v['key']==key)
    assert c['dataset']==DATASET and c['method'] in ['N2','U2-d','U2-n60']
    assert c['training_rows'] in [524288,2000000,4000000]
    assert role in ['ref_heldout',{524288:'train_512k',2000000:'train_2m',4000000:'train_4m'}[c['training_rows']]]


def density_path(path,base):
    p=Path(path).resolve();relative=p.relative_to(base.resolve())
    assert len(relative.parts)==2 and p.suffix=='.json'
    density_condition(relative.parts[0],p.stem)


def classify(spec):
    argv=spec['argv'];assert not spec['is_fit'] and len(argv)>=4 and argv[1]=='-m'
    module=argv[2];args=argv[3:];assert module in READER_MODULES,module
    assert str(TARGET) not in json.dumps(spec)
    short=module.rsplit('.',1)[-1];methods=['N2','U2-d','U2-n60']
    if short=='benchmark_scores':
        assert len(args)==4 and args[0]==DATASET and args[1] in methods
        assert args[2] in ['dev_queries','train_512k'] and args[3] in ['ref-train-4m','ref-heldout','3x-train-4m']
    elif short in ['benchmark_scaling','bounded_support_forecast']:
        assert len(args)==3 and args[:2]==['check',DATASET] and args[2] in methods
    elif short=='benchmark_score_review':assert len(args)==2 and args[0]==DATASET and args[1] in methods
    elif short=='density_source_audit':
        assert len(args)==1
        p=Path(args[0]);relative=p.resolve().relative_to((ROOT/'data/density'/DATASET).resolve())
        assert len(relative.parts)==2 and p.name=='complete.json'
        assert relative.parts[0] in ['train_512k-prefix524288','train_2m-prefix2000000','train_4m-prefix4000000','ref_heldout-prefix1000000']
        if p.exists():assert read(p)['dataset']==DATASET
    elif short=='region_purity_source':
        assert len(args)==3 and args[:2]==['universe',DATASET] and args[2] in ['train_4m','ref_heldout']
    elif short=='truth_memory_admission':
        assert len(args)==4 and args[:2]==['review',DATASET] and args[2] in ['dev_queries','train_512k']
        assert args[3].startswith('bench4m-'+DATASET+'-truth-'+args[2])
    elif short=='truth_roles':
        assert args[args.index('--manifest')+1]==read(GATHER)['role_manifest_path']
        assert args[args.index('--query-role')+1] in ['dev_queries','train_512k']
        assert Path(args[args.index('--out')+1]).is_relative_to(ROOT/'truth'/DATASET)
    elif short in ['map_tissue','density_shape']:
        assert len(args)==2 and args[0]=='run';density_path(args[1],ROOT/'reports/benchmark-density')
    elif short=='map_tissue_mass_v2':
        assert len(args)==2 and args[0]=='run';density_path(args[1],ROOT/'reports/map-tissue/benchmark-density')
    elif short=='benchmark_density':
        assert len(args)==3 and args[0]=='admit';density_condition(args[1],args[2])
    elif short=='density_map':
        assert len(args)==1;density_path(args[0],ROOT/'registrations/benchmark-density')
    elif short=='density_pool_check':
        assert len(args)==2;density_path(args[0],ROOT/'reports/benchmark-density')
        density_path(args[1],ROOT/'reports/density-anchor-policy/benchmark')
        assert Path(args[0]).parts[-2:]==Path(args[1]).parts[-2:]
    elif short=='density_source':
        assert len(args)==3 and args[0]==DATASET
        assert (args[1],int(args[2])) in [('train_512k',524288),('train_2m',2000000),('train_4m',4000000),('ref_heldout',1000000)]
    return dict(module=module,reader_source=bind(REPO/Path(module.replace('.','/')+'.py')),
        scope='Saved coordinates/scores/receipts, public role selectors, or the independently verified original source; no materialized training-cache reader.')


def consumers():
    """Close every fit/projection; narrowly audit remaining independent readers."""
    evidence=[]
    for method in ['N2','U2-d','U2-n60']:
        directory=BASE/method;fit=directory/('fit_receipt.json' if method=='N2' else 'receipt.json')
        review=directory/'review.json';f,v=read(fit),read(review)
        assert f['status']=='complete' and v['status']=='passed' and not v['failures']
        assert v['fit_receipt']==bind(fit);evidence.extend([bind(fit),bind(review)])
        if method!='N2':
            assert f['input_artifacts']['train_vectors']==read(GATHER)['output']
            projection=directory/'projection/receipt.json';p=read(projection)
            assert p['status']=='complete' and p['fit_receipt_sha256']==sha(fit)
            assert p['saved_train_coordinates']['unchanged_after_insertion']
            assert p['insertion_batch_permutation_qualification']['passed']
            evidence.append(bind(projection))
    # The original search attempt failed, but its reviewed replacement finished
    # on Oct24 and supplied both completed projection pipelines. The queue skips
    # any terminal receipt; a failed historical attempt is not a live consumer.
    failed=ROOT/'jobs/bench4m-minilm-mix-source-search/receipt.json'
    replacement=ROOT/'jobs/bench4m-minilm-mix-source-search-prefetch-v1-memory-v2/receipt.json'
    search=BASE/'source-search/search_receipt.json'
    old,new,actual=read(failed),read(replacement),read(search)
    assert old['status']=='failed' and new['status']=='complete' and new['returncode']==0
    assert str(search) in new['expected_outputs']
    reviewed_unrelated={MODULE.replace('.','/')+'/'+name+'.py' for name in [
        'heldout_identity_components','metric_inventory_v2','plot_matched_density','plot_matched_density_v2',
        'plot_support_frontier','tile_update_readout_v2','truth_memory_admission']}
    assert set(new['source_files_changed_during_job'])==reviewed_unrelated
    before=read(new['source_snapshot_before']['path'])['files'];after=read(new['source_snapshot_after']['path'])['files']
    execution_sources=['experiments/openalex_scale48_20261024/projection_search_prefetch.py',
        'experiments/openalex_scale48_20261024/source_read_cache.py','experiments/benchmark_20261019/native_fit.py',
        'experiments/benchmark_20261019/source_store.py','experiments/benchmark_20261019/schema.py','basemap/run_controller.py']
    for relative in execution_sources:assert before[relative]==after[relative]==sha(REPO/relative)
    assert actual['code_sha256']==sha(REPO/execution_sources[0])
    for key in ['source_read_cache_core','source_read_cache_qualification']:assert bind(actual[key]['path'])==actual[key]
    assert actual['status']=='complete' and actual['reference_rows']==4000000 and actual['dimensions']==384
    assert actual['gpu_lease_controller_id']=='benchmark-'+new['id']
    assert actual['role_manifest_id']==read(GATHER)['role_manifest_id'] and actual['test_gate'] is None
    assert set(actual['exact_sample_audit'])=={'dev_queries','projection','ref_heldout'}
    evidence.extend([bind(failed),bind(replacement),bind(search)])
    remaining=[]
    for p in (ROOT/'queue').glob('*.json'):
        q=read(p);identifier=q['id']
        if (ROOT/'queue-cancelled'/(identifier+'.json')).exists():continue
        receipt=ROOT/'jobs'/identifier/'receipt.json'
        if receipt.exists() and read(receipt)['status']=='complete':continue
        if identifier=='bench4m-minilm-mix-source-search':
            assert bind(receipt)==bind(failed);continue
        spec=read(q['job']['path'])
        assert str(TARGET) not in json.dumps(spec),identifier
        if DATASET not in identifier and DATASET not in json.dumps(spec):continue
        if identifier=='retire-completed-minilm-mix-4m-vectors-v1':continue
        classification=classify(spec)
        remaining.append(dict(queue=bind(p),spec=q['job'],classification=classification))
    return dict(completed=evidence,remaining=remaining,independent_reader_dependencies=[bind(p) for p in READER_DEPENDENCIES],
        all_training_and_projection_cache_consumers_complete=True,
        failed_original_source_search_is_terminal_and_completed_replacement_verified=True,
        replacement_source_review=dict(unrelated_changed_files=sorted(reviewed_unrelated),
            unchanged_execution_sources=[bind(REPO/p) for p in execution_sources],
            reason='Changed files implement metric publication, plots, tile-update readout or truth-job admission. None is imported or called by the standalone source-search producer, its raw-source cache, native contract validator or source-store reader.'),
        pending_public_panels_are_not_claimed_complete=True)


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
        values=rng.normal(size=(37,9)).astype(np.float32);values[0,:4]=[0.,-0.,np.finfo(np.float32).tiny,np.finfo(np.float32).max]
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
        np.testing.assert_array_equal(np.load(restored).view(np.uint32),values[rows].view(np.uint32))
        assert not TARGET.is_symlink() and TARGET.resolve().is_relative_to(ROOT)
    closure=consumers()
    # Deny this cache explicitly while replaying every current coordinate
    # reader and a verified-original-source read. No file is moved or hidden.
    from .benchmark_scores import coordinates
    deny={'active':True};blocked=[]
    def audit(event,args):
        if event=='open' and deny['active'] and isinstance(args[0],(str,bytes,os.PathLike)):
            if Path(os.fsdecode(args[0])).resolve()==TARGET.resolve():
                blocked.append(str(args[0]));raise PermissionError('Retired-cache reader fixture')
    sys.addaudithook(audit)
    try:
        try:TARGET.open('rb')
        except PermissionError:pass
        else:raise AssertionError('Cache-denial fixture did not activate.')
        for method in ['N2','U2-d','U2-n60']:
            maps,binding=coordinates(DATASET,method)
            assert set(maps)=={'train_4m','dev_queries','ref_heldout','proj_8m'}
            for value,_ in maps.values():value._mmap.close()
        source=Source(DATASET)
        for role in ['train_512k','train_2m','train_4m','ref_heldout']:
            values=source.vectors(role,np.arange(16));assert values.shape==(16,384) and np.isfinite(values).all()
        source.close()
        assert len(blocked)==1
    finally:deny['active']=False
    invalid=[dict(argv=[PYTHON,'-m',MODULE+'.unknown_reader',DATASET],is_fit=False),
        dict(argv=[PYTHON,'-m',MODULE+'.benchmark_scores',DATASET,'N2','dev_queries','ref-heldout'],is_fit=True),
        dict(argv=[PYTHON,'-m',MODULE+'.benchmark_scores',DATASET,'N2','test_queries','ref-heldout'],is_fit=False),
        dict(argv=[PYTHON,'-m','experiments.benchmark_20261019.projection_only',DATASET],is_fit=False),
        dict(argv=[PYTHON,'-m',MODULE+'.benchmark_scores',str(TARGET)],is_fit=False)]
    for fixture in invalid:
        try:classify(fixture)
        except (AssertionError,ValueError,IndexError):pass
        else:raise AssertionError('Unsafe pending consumer fixture accepted.')
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),
        remaining_consumer_policy='All3fits/reviews and both complete UMAP projections; terminal original source search has a completed bound replacement. Remaining15 narrowly reviewed modules read original source, coordinates, scores, radii, selectors or receipts.',
        actual_consumer_closure=closure,all_three_actual_coordinate_readers_with_cache_open_denied=True,
        verified_original_source_rows_read_with_cache_open_denied=64,invalid_consumer_fixtures_rejected=len(invalid),
        reader_dependencies=[bind(p) for p in READER_DEPENDENCIES],
        full_npy_bytes_and_sha256_replayed_across_three_batch_sizes=True,
        exact_dtype_selector_order_signed_zero_and_extremal_finite_values=True,
        removal_and_restoration_replayed_on_synthetic_cache=True,source_pages_released_each_batch=True,
        no_production_file_changed=True,completed_utc=now()))
    print('Completed-cache retirement/reconstruction qualification passed.',flush=True)


def stage():
    validate();g=read(GATHER);b=g['output']
    assert g['status']=='complete' and g['rows']==4000000 and g['dimensions']==384 and g['dtype']=='<f4'
    assert TARGET.is_file() and not TARGET.is_symlink() and str(TARGET)==b['path']
    assert bind(TARGET)['sha256']==b['sha256'] and TARGET.stat().st_size==b['bytes']
    raw,shape,dtype=header(TARGET);assert shape==(4000000,384) and dtype==np.float32
    closure=consumers();assert not open_users(TARGET)
    immutable(REG,dict(status='registered',source=bind(Path(__file__)),qualification=bind(QUAL),
        gather=bind(GATHER),cache=b,header_hex=raw.hex(),shape=list(shape),dtype=dtype.str,
        dataset=DATASET,role='train_4m',consumer_closure=closure,
        dependencies=[bind(REPO/'experiments/openalex_scale48_20261024/public_source.py'),
            bind(REPO/'experiments/benchmark_20261019/source_store.py'),*[bind(p) for p in READER_DEPENDENCIES]],
        policy='Only this new campaign derived training-input cache. Before unlinking, stream every row again from the verified original source in declared role order, require the original entire NPY SHA256, recheck all completed fit/projection consumers, narrowly classified remaining source/coordinate readers and absence of open cache readers, and retain the exact header and restoration command. No fit, coordinate, score, graph, prior campaign or source-data artifact is removed.',
        restore_command=PYTHON+' -m '+MODULE+'.retire_minilm_mix_vector_cache restore',
        numerical_results_unchanged=True,registered_utc=now()))
    job('retire-completed-minilm-mix-4m-vectors-v1',
        [PYTHON,'-m',MODULE+'.retire_minilm_mix_vector_cache','run'],seconds=600,threads=2,memory=4,disk=.002,
        outputs=[OUT],dependencies=[REG,QUAL],priority=90)
    print('Exact MiniLM-mix cache retirement audit queued.',flush=True)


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
    proof=ROOT/'reports/completed-minilm-mix-vector-cache-regeneration-proof-v1.json'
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
    print('Verified and retired derived MiniLM-mix cache:',identity['allocated_bytes']/1024**3,'GiB.',flush=True)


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
    immutable(ROOT/'reports/completed-minilm-mix-vector-cache-restored-v1.json',dict(status='complete',
        registration=bind(REG),restored_cache=r['cache'],completed_utc=now()))
    print('Original MiniLM-mix cache restored byte-identically.',flush=True)


if __name__=='__main__':globals()[sys.argv[1]]()
