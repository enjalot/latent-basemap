"""Complete frozen R4 CPU truth on saved canonical FP32 source arrays."""
from pathlib import Path
import hashlib
import mmap
import os
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits,threadpool_info
from .durable_common import bind,checked,read,write
from . import architecture_truth_v1 as truth_tools

class CanonicalRows:
    def __init__(self,binding,count=None,progress=None):
        self.array=np.load(checked(binding),mmap_mode='r',allow_pickle=False)
        self.shape=(len(self.array) if count is None else count,self.array.shape[1]);self.progress=progress;self.passes=0
        if self.array.dtype!=np.float32 or self.shape[1]!=768 or self.shape[0]>len(self.array):raise ValueError('Exact canonical source required')
    def __len__(self):return self.shape[0]
    def __getitem__(self,key):
        positions=np.asarray(key,np.int64)
        if np.any(positions<0) or np.any(positions>=len(self)):raise IndexError('Outside registered source prefix')
        result=np.array(self.array[positions],dtype=np.float32,order='C',copy=True)
        self.array._mmap.madvise(mmap.MADV_DONTNEED)
        if self.progress is not None and len(positions) and positions[0]==0:
            self.passes+=1;self.progress(self.passes)
        return result
    def close(self):self.array._mmap.close()


def bundle(path,value):
    arrays={k:v for k,v in value.items() if isinstance(v,np.ndarray)}
    with Path(path).open('wb') as f:np.savez(f,**arrays);f.flush();os.fsync(f.fileno())
    return dict(array_archive=bind(path),metadata={k:v for k,v in value.items() if k not in arrays},
        arrays={k:dict(shape=list(v.shape),dtype=str(v.dtype),sha256=hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()) for k,v in arrays.items()})


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True)
    begun=time.monotonic();guard=threadpool_limits(1);q=r=None
    try:
        if any(v['num_threads']!=1 for v in threadpool_info()):raise RuntimeError('Single-thread CPU required')
        scientific=read(checked(spec['scientific']));scoring=read(checked(spec['scoring']))
        cached=read(spec['source_cache_result'])['result'];panel=next(v for v in scoring['panels'] if v['id']==spec['panel'])
        roles={'clean':('dev','reference_clean'),'fitted':('fitted_A','train_A_1000000'),'unseen_fitted':('dev','train_A_1000000')}
        qrole,rrole=roles[spec['panel']];qn=panel['queries'];rn=panel['references']
        q=CanonicalRows(cached['canonical'][qrole],qn)
        def progress(passes):
            write(out/'progress.json',dict(panel=spec['panel'],completed_queries=min((passes-1)*32,qn),total_queries=qn,reference_rows=rn,elapsed_seconds=time.monotonic()-begun))
        r=CanonicalRows(cached['canonical'][rrole],rn,progress)
        qi=np.load(checked(cached['roles'][qrole]['ids']),allow_pickle=False)[:qn]
        ri=np.load(checked(cached['roles'][rrole]['ids']),allow_pickle=False)[:rn]
        qf=np.load(checked(cached['roles'][qrole]['families']),allow_pickle=False)[:qn]
        rf=np.load(checked(cached['roles'][rrole]['families']),allow_pickle=False)[:rn]
        provenance=dict(scientific=spec['scientific'],scoring=spec['scoring'],source_identity=scientific['p1_source_identity'],
            source_cache_result=bind(spec['source_cache_result']),query_role=cached['roles'][qrole],reference_role=cached['roles'][rrole],
            selected_panel=panel,canonical_query=cached['canonical'][qrole],canonical_reference=cached['canonical'][rrole])
        truth=truth_tools.build_truth(q,r,qi,ri,qf,rf,provenance=provenance,query_batch_rows=32,reference_chunk_rows=20000,maximum_tied_entries=1000000)
        record=bundle(out/'retained/truth.npz',truth);write(out/'retained/truth.json',record)
        write(out/'result.json',dict(status='complete',result=dict(panel=spec['panel'],truth=bind(out/'retained/truth.json'),queries=qn,references=rn,
            complete_truth_identity=truth['complete_truth_identity'],timing=truth['timing'],elapsed_seconds=time.monotonic()-begun,
            scope='Frozen development panel against complete1M reference, whole-family/self exclusion, orderedFP64 distances and complete fractional source ties; no model outcomes used.')))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),elapsed_seconds=time.monotonic()-begun));raise
    finally:
        for reader in (q,r):
            if reader is not None:reader.close()

if __name__=='__main__':main(sys.argv[1])
