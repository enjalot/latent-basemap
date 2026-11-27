"""Check cross-interpreter IPC against already-audited old placement outputs."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, now, write, sha
from depth_wide_math import Inputs, PANELS, UPY
from depth_wide_place import placement_job


def run():
    tick=time.monotonic();a=Inputs();records=[];mp.set_executable(UPY)
    with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn')) as pool:
        pending=[]
        for name in PANELS:
            for dimension in [2,3]:
                key=f'{name}-{dimension}d';part='parent263_local100'
                source=H/'backbone-hierarchy-source-v1'/key/part/'w00';sr=a.receipt(source)
                maps=H/'backbone-hierarchy-maps-v1'/key/part;mr=a.receipt(maps)
                evaluation=H/'backbone-hierarchy-evaluation-v1'/key;er=a.receipt(evaluation)
                fixed=a.array(maps,'w00-raw.f32.npy',mr)
                nn=a.array(source,'nearest.i32.npy',sr,mmap=True);cos=a.array(source,'support-cosine.f64.npy',sr,mmap=True)
                positions=a.array(source,'assigned-positions.i32.npy',sr)
                expected=a.array(evaluation,'per-view-raw.f32.npy',er,mmap=True)
                chosen=np.unique(np.r_[np.arange(4),np.arange(len(nn)-4,len(nn))])
                future=pool.submit(placement_job,fixed,nn[chosen],cos[chosen],nn[:4],cos[:4],expected[positions[:4]])
                pending.append((key,chosen,expected[positions[chosen]].copy(),future))
        for key,chosen,expected,future in pending:
            value,record=future.result();np.testing.assert_array_equal(value,expected)
            records.append(dict(case=key,rows=len(chosen),all_expected_coordinates_bitexact=True,placement=record))
    report=dict(status='passed',utc=now(),seconds=time.monotonic()-tick,cases=records,source_interpreter='/home/enjalot/code/latent-basemap/.venv/bin/python',
                projection_interpreter=UPY,maximum_workers=2,all64_coordinates_bitexact=True,
                independent_old_new_batch_canaries=True,new_fit=False,new_map_quality_scored_or_read=False,
                bindings=a.bindings,implementations={p.name:sha(p) for p in [Path(__file__),Path(__file__).with_name('depth_wide_place.py'),Path(__file__).with_name('depth_wide_math.py')]})
    target=H/'depth-wide-stream-qualification-v1.json';assert not target.exists();write(target,report);target.chmod(0o444)
    print(dict(status='passed',cases=len(records),coordinates=sum(r['rows'] for r in records),path=str(target),sha256=sha(target)),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=2):run()
