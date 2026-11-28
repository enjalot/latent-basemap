"""Complete M4 development truth, independent of architecture fitting."""
from pathlib import Path
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind, checked, read, write
from .owner_m4_truth_v1 import Rows, build
from .owner_r4_truth_v1 import bundle
from .owner_r4_assets_v1 import save_array


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True)
    started=time.monotonic();guard=threadpool_limits(1);q=r=None
    try:
        source=read(checked(spec['source_result']))['result'];roles=source['roles'];tier=spec['references']
        if tier not in (65536,262144):raise ValueError('Frozen M4 development tiers required')
        def array(binding):return np.load(checked(binding),allow_pickle=False)
        qi=array(roles['query']['ids']);qf=array(roles['query']['families']);ri=array(roles['reference']['ids'])[:tier];rf=array(roles['reference']['families'])[:tier]
        if len(qi)!=4096:raise ValueError('All4096 frozen development queries required')
        q=Rows(roles['query']);r=Rows(roles['reference'],np.arange(tier))
        truth=build(q,r,qi,ri,qf,rf,dict(scientific=spec['scientific'],source=spec['source_result'],mode='development-source-only',query_role='dev4096',reference_role='reference_clean'+str(tier)))
        dest=out/'retained/truth.json';write(dest,bundle(dest.with_suffix('.npz'),truth))
        arrays={k:save_array(out/'retained'/f'{k}.npy',v) for k,v in dict(query_ids=qi,query_families=qf,reference_ids=ri,reference_families=rf).items()}
        write(out/'result.json',dict(status='complete',result=dict(truth=bind(dest),roles=arrays,source=spec['source_result'],scientific=spec['scientific'],queries=len(qi),references=len(ri),timing=truth['timing'],complete_entries=len(truth['ids']),scope='Exposed development source labels under prospective FP64-L2 amendment; no candidate quality or protected-role access.'),elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-started));raise
    finally:
        if q is not None:q.close()
        if r is not None:r.close()


if __name__=='__main__':main(sys.argv[1])
