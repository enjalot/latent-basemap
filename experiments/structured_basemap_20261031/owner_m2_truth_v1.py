"""M2 uniform amended source truth, independent of any head outcome."""
from pathlib import Path
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind,checked,read,write
from .owner_m4_truth_v1 import Rows,build
from .owner_r4_truth_v1 import bundle
from .owner_r4_assets_v1 import save_array


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);started=time.monotonic();guard=threadpool_limits(1);q=r=None
    try:
        source=read(checked(spec['source_result']))['result'];role=spec['query_role']
        if role not in ('query','calibration'):raise ValueError('Frozen dev/calibration role required')
        qr=source['roles'][role];rr=source['roles']['reference']
        def array(b):return np.load(checked(b),allow_pickle=False)
        qi=array(qr['ids']);qf=array(qr['families']);ri=array(rr['ids']);rf=array(rr['families'])
        if len(qi)!=(4096 if role=='query' else 1024) or len(ri)!=1000000:raise ValueError('Complete M2 roles required')
        q=Rows(qr);r=Rows(rr)
        truth=build(q,r,qi,ri,qf,rf,dict(scientific=spec['scientific'],source=spec['source_result'],mode='M2-amended-source-only',query_role=role,reference_role='clean1000000'))
        dest=out/'retained/truth.json';write(dest,bundle(dest.with_suffix('.npz'),truth))
        write(out/'result.json',dict(status='complete',result=dict(truth=bind(dest),scientific=spec['scientific'],source=spec['source_result'],query_role=role,queries=len(qi),references=len(ri),timing=truth['timing'],complete_entries=len(truth['ids']),scope='Complete source labels under reviewed prospective orderedFP64L2 amendment; no fitted-head quality or protected roles.'),elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-started));raise
    finally:
        if q is not None:q.close()
        if r is not None:r.close()


if __name__=='__main__':main(sys.argv[1])
