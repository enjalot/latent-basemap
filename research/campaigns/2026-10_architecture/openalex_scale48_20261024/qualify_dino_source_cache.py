"""Extend the raw-prefetch input witness to full-dimensional DINO."""
from .common import *
from .source_read_cache import SourceReadCache
from experiments.benchmark_20261019.projection_search import _read_block, _role_matrix
from experiments.benchmark_20261019.source_store import open_verified_store
import numpy as np


def run():
    predecessor=ROOT/'reports/source-read-cache-qualification-v1.json';previous=read(predecessor)
    assert previous['status']=='passed'
    assert previous['core']==bind(Path(__file__).with_name('source_read_cache.py'))
    sp=ROOT/'benchmarks/monet-dino-full/4m/specs/source_search.template.json';spec=read(sp)
    store=open_verified_store(spec['inputs']['source_vector_store_manifest'])
    records=[]
    try:
        for name in ['dev_queries','ref_heldout','projection']:
            role={'name':name,**spec['roles'][name]};vectors,rows=_role_matrix(spec,role,store)
            total=int(role['rows']);order=np.argsort(rows,kind='stable')
            starts=sorted(set([0,(total//2)//8192*8192,(total-1)//8192*8192]))
            for start in starts:
                selection=order[start:min(start+8192,total)]
                cache=SourceReadCache(vectors,rows,selection)
                for a in range(0,len(selection),128):
                    b=min(a+128,len(selection))
                    np.testing.assert_array_equal(cache.read(a,b),_read_block(vectors,rows,a,b,order=selection))
                # The same reader starts from the beginning on the second index pass.
                np.testing.assert_array_equal(cache.read(0,min(128,len(selection))),
                    _read_block(vectors,rows,0,min(128,len(selection)),order=selection))
                records.append(dict(role=name,offset=start,rows=len(selection),**cache.receipt()))
    finally:store.close()
    write(ROOT/'reports/dino-source-read-cache-qualification-v1.json',dict(status='passed',
        predecessor=bind(predecessor),specification=bind(sp),records=records,
        core=bind(Path(__file__).with_name('source_read_cache.py')),
        original_runner=bind(REPO/'experiments/benchmark_20261019/projection_search.py'),
        source_store=bind(REPO/'experiments/benchmark_20261019/source_store.py'),
        second_index_backward_replay=True,bitwise_original_normalization=True,
        source=bind(Path(__file__)),completed_utc=now()))


if __name__=='__main__':run()
