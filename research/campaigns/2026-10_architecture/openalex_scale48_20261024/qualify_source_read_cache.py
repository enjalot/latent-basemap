"""Bitwise original-reader replay on raw, sharded and indexed public sources."""
from .common import *
from .source_read_cache import SourceReadCache
from experiments.benchmark_20261019.projection_search import _read_block, _role_matrix
from experiments.benchmark_20261019.source_store import open_verified_store
import numpy as np
import time


def run():
    records=[]
    # Small fixture covers cache misses, exact block boundaries, partial tails,
    # repeated and backward requests without depending on a scientific outcome.
    rng=np.random.default_rng(82);x=rng.normal(size=(301,17)).astype(np.float32)
    rows=rng.permutation(301)[:259];order=rng.permutation(len(rows))
    cache=SourceReadCache(x,rows,order,prefetch_rows=64)
    requests=[(0,17),(17,64),(64,128),(128,192),(192,256),(256,259),(30,77),(0,17)]
    for a,b in requests:
        np.testing.assert_array_equal(cache.read(a,b),_read_block(x,rows,a,b,order=order))
    fixtures=cache.receipt()
    for dataset in ['minilm-mix','minilm-wikipedia-en','monet-clip','monet-dino-pca768']:
        sp=ROOT/'benchmarks'/dataset/'4m/specs/source_search.ready.json';spec=read(sp)
        source=spec['inputs'].get('source_vector_store_manifest')
        if source is not None:
            store=open_verified_store(source)
        else:
            store=None
        try:
            role=dict(spec['roles']['projection']);role['name']='projection'
            vectors,rows=_role_matrix(spec,role,store)
            total=int(role['rows']);assert total>=32768
            # Source-order batches are the actual runner's I/O order. Test
            # three separated8192-row windows,including the final partial batch.
            full_order=np.argsort(rows,kind='stable') if rows is not None else np.arange(total)
            starts=[0,(total//2)//8192*8192,max(0,(total-1)//8192*8192)]
            original_seconds=cache_seconds=0.;batches=0;witnesses=[]
            for start in starts:
                selection=full_order[start:min(start+8192,total)]
                cache=SourceReadCache(vectors,rows,selection,prefetch_rows=8192)
                for a in range(0,len(selection),128):
                    b=min(a+128,len(selection));begin=time.monotonic()
                    expected=_read_block(vectors,rows,a,b,order=selection)
                    original_seconds+=time.monotonic()-begin;begin=time.monotonic()
                    actual=cache.read(a,b);cache_seconds+=time.monotonic()-begin
                    np.testing.assert_array_equal(actual,expected);batches+=1
                witnesses.append(dict(source_order_offset=start,query_rows=len(selection),**cache.receipt()))
            records.append(dict(dataset=dataset,spec=bind(sp),bitwise_original_normalization=True,
                batches=batches,records=witnesses,original_reader_seconds=original_seconds,
                cached_reader_seconds=cache_seconds,
                timing_note='Interleaved original andcached calls onthe same blocks;shared filesystem cache favorslater reads. This is an input-equivalence witness,not an unbiased throughput benchmark.'))
        finally:
            if store is not None:store.close()
    write(ROOT/'reports/source-read-cache-qualification-v1.json',dict(status='passed',records=records,
        fixture_requests=requests,fixture=fixtures,core=bind(Path(__file__).with_name('source_read_cache.py')),
        original_runner=bind(REPO/'experiments/benchmark_20261019/projection_search.py'),
        source_store=bind(REPO/'experiments/benchmark_20261019/source_store.py'),source=bind(Path(__file__)),
        scientific_recipe_changed=False,protected_roles_opened=False,completed_utc=now()))
    print('SOURCE READ CACHE QUALIFIED',[(r['dataset'],r['batches']) for r in records],flush=True)


if __name__=='__main__':run()
