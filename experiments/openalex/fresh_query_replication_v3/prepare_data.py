"""Select fresh query identities before any new quality measurements."""
from replication_common import *

def run():
    started=time.monotonic();guard(True);assert not S.exists()
    assert sha(INTENT)=='6467ea315029e4865009a13f9b3bcd022a527facc4eb79de8648624f205547a9'
    intent=read(INTENT);selection=ROOT/'qualified-selection'
    receipt=read(selection/'complete.json');assert receipt['status']=='passed'
    assert receipt['qualified_pool_unique_vector_families']==receipt['pool_rows']
    assert receipt['evaluation_pool_overlap_families']==0
    poolpath=selection/'pool_store_rows.u32.npy'
    assert sha(poolpath)==receipt['files'][poolpath.name]['sha256']
    pool=np.load(poolpath,mmap_mode='r');eligible=np.zeros(24260000,dtype=bool)
    eligible[pool[15000000:]]=True;eligible[:260000]=False
    excluded=sorted(set((ROOT/'training').rglob('store_rows.u32.npy'))|set((ROOT/'research').rglob('*store_rows*.npy')))
    bindings={str(INTENT):sha(INTENT),str(poolpath):sha(poolpath),str(selection/'complete.json'):sha(selection/'complete.json')}
    for p in excluded:
        ids=np.load(p,mmap_mode='r');assert ids.ndim==1 and np.issubdtype(ids.dtype,np.integer)
        assert ids.min()>=0 and ids.max()<len(eligible);eligible[ids]=False;bindings[str(p)]=sha(p)
    available=np.flatnonzero(eligible)
    ids=np.sort(np.random.default_rng(2026101846).choice(available,5000,replace=False)).astype(np.uint32)
    assert len(np.unique(ids))==5000 and np.all(ids>=260000)
    for p in excluded:assert not np.intersect1d(ids,np.load(p,mmap_mode='r')).size
    source_path=ROOT/'candidate-pool/source_rows.u32.npy';source=np.load(source_path,mmap_mode='r')
    bindings[str(source_path)]=sha(source_path)
    store_path=ROOT/'candidate-pool/embeddings.f16.npy'
    expected=read(ROOT/'candidate-pool/complete.json')['files'][store_path.name]['sha256']
    assert sha(store_path)==expected;bindings[str(store_path)]=expected
    for p in (ROOT/'candidate-pool/shards').glob('*.json'):
        item=read(p);metadata=ROOT/'candidate-pool'/item['metadata_file']
        assert sha(metadata)==item['metadata_sha256'];bindings[str(metadata)]=item['metadata_sha256']
    import pyarrow as pa
    import pyarrow.dataset as ds
    pa.set_cpu_count(4);pa.set_io_thread_count(2)
    dataset=ds.dataset(ROOT/'candidate-pool/metadata',format='parquet')
    table=dataset.to_table(columns=['store_row','row','field','year','type','title'],filter=ds.field('store_row').isin(ids.tolist()))
    metadata=sorted(table.to_pylist(),key=lambda v:v['store_row'])
    np.testing.assert_array_equal([v['store_row'] for v in metadata],ids)
    np.testing.assert_array_equal([v['row'] for v in metadata],source[ids])
    for row in metadata:row['decade']=f"{row['year']//10*10}s" if row['year'] and row['year']>0 else 'unknown'
    S.mkdir();np.save(S/'query_store_rows.u32.npy',ids);np.save(S/'query_source_rows.u32.npy',source[ids])
    write(S/'query-metadata.json',metadata)
    store=np.load(store_path,mmap_mode='r');np.save(S/'query-vectors.f32.npy',normalize(store[ids]))
    np.save(S/'reference-witness-vectors.f32.npy',normalize(store[:4096]))
    calibration=pool[14000000:14000512];assert not np.intersect1d(calibration,ids).size
    np.save(S/'calibration-vectors.f32.npy',normalize(store[calibration]))
    for p in S.iterdir():bindings[str(p)]=sha(p)
    write(S/'data-preparation.json',{'status':'passed','utc':now(),'intent_sha256':sha(INTENT),
        'query_rows':5000,'selection_seed':2026101846,'eligible_rows_after_all_exclusions':len(available),
        'exclusion_paths':[str(p) for p in excluded],'input_sha256':bindings,
        'all_stored_training_and_research_roles_disjoint':True,'qualified_exact_vector_families_disjoint':True,
        'metadata_source_ids_exact':True,'source_sha256':sha(Path(__file__)),'seconds':time.monotonic()-started,
        'new_map_quality_computed':False,'final_test_queries_used':False})
    print(json.dumps({'study':str(S),'eligible':len(available),'seconds':time.monotonic()-started}))

if __name__=='__main__':run()
