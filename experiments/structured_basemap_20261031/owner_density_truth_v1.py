"""Complete current4M truth, exact progressive top15 with saved query shards."""
from pathlib import Path
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind,checked,read,write
from .architecture_truth_v1 import build_truth
from .architecture_rank_v1 import validate_architecture_truth
from .owner_r4_truth_v1 import CanonicalRows,bundle
from .owner_m4_truth_v1 import Rows
from .owner_m2_truth_v2 import identities
from .owner_p1_profiles_v1 import unbundle


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);started=time.monotonic();guard=threadpool_limits(1);r=None
    try:
        source=read(checked(spec['source_result']))['result'];qr=source['query'];rr=source['reference']
        def array(b):return np.load(checked(b),allow_pickle=False).astype(np.int64)
        qi=array(qr['ids']);qf=array(qr['families']);ri=array(rr['ids']);rf=array(rr['families'])
        if len(qi)!=2048 or len(ri)!=4000000 or not source['nested1M_exact']:raise ValueError('Exact registered density population required')
        r=CanonicalRows(rr['canonical_parent'],4000000);pieces=[];bindings=[]
        for first in range(0,2048,256):
            last=first+256;dest=out/'retained'/f'truth-{first}-{last}.json'
            if dest.exists():
                piece=unbundle(bind(dest));validate_architecture_truth(piece,qi[first:last],ri)
            else:
                q=Rows(qr,np.arange(first,last))
                try:piece=build_truth(q,r,qi[first:last],ri,qf[first:last],rf,provenance=dict(scientific=spec['scientific'],source=spec['source_result'],query_slice=[first,last],fixed_roles='dev2048/clean4M; current-reference source targets'),query_batch_rows=32,reference_chunk_rows=20000,maximum_tied_entries=1000000)
                finally:q.close()
                write(dest,bundle(dest.with_suffix('.npz'),piece))
            pieces.append(piece);bindings.append(bind(dest));write(out/'progress.json',dict(completed_queries=last,required=2048,reference_rows=4000000,elapsed_seconds=time.monotonic()-started))
        truth=dict(pieces[-1]);offsets=[0]
        for piece in pieces:offsets.extend((piece['offsets'][1:]+offsets[-1]).tolist())
        truth['offsets']=np.asarray(offsets,np.int64)
        for key in ('ids','weights','source_distances_squared','eligible_counts','cutoff','strict_source_count','boundary_source_count','source_top15_mean_squared_distance'):truth[key]=np.concatenate([p[key] for p in pieces])
        truth.update(provenance=dict(scientific=spec['scientific'],source=spec['source_result'],pieces=bindings),distance_pairs=sum(p['distance_pairs'] for p in pieces),timing=dict(elapsed_seconds=time.monotonic()-started),scope='current_reference')
        truth=identities(truth,qi,ri,qf,rf);dest=out/'retained/truth.json';write(dest,bundle(dest.with_suffix('.npz'),truth))
        write(out/'result.json',dict(status='complete',result=dict(truth=bind(dest),scientific=spec['scientific'],source=spec['source_result'],queries=2048,references=4000000,timing=truth['timing'],complete_entries=len(truth['ids']),scope='All registered current4M source targets with complete fractional boundary ties. Existing1M target table remains separate for competition analysis. No truncation, query shrink or model selection.'),elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-started));raise
    finally:
        if r is not None:r.close()


if __name__=='__main__':main(sys.argv[1])
