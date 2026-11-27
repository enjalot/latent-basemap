"""Supplement R39 with deliberately distinct eligible unions and shared ties."""
from .common import *
from . import local_neighbor_routing as e
from experiments.benchmark_20261019.truth import array_sha256
import numpy as np
import multiprocessing as mp
import tempfile

QUAL=ROOT/'reports/local-neighbor-routing-distinct-score-qualification-v1.json'

def run():
    e.validate();rng=np.random.default_rng(39026);n=4096;nq=3
    refs=rng.normal(size=(n,2));refs[np.arange(0,n,512)]=[0.,0.]
    queries=np.array([[0.,0.],[.1,.2],[-.3,.4]])
    ri=(rng.permutation(n)+100).astype(np.int64);qi=np.array([90001,ri[80],90002])
    owner=np.repeat(np.arange(8),512)
    masks={a:np.zeros((nq,8),bool) for a in e.ARMS}
    for i,a in enumerate(e.ARMS):
        for row in range(nq):masks[a][row,[0,1+(i+row)%7]]=True
    positions=np.tile(np.r_[np.arange(14),1024,1536],nq);weights=np.tile(np.r_[np.ones(14),.5,.5],nq)
    offsets=np.arange(0,len(positions)+1,16,dtype=np.int64)
    with tempfile.TemporaryDirectory(prefix='r39-distinct-scorer-',dir=ROOT/'data') as tmp:
        p=Path(tmp);b=e.save_arrays(p,dict(references=refs,queries=queries,ids=np.r_[ri,qi],
            order=np.arange(n),starts=np.arange(0,n+1,512)))
        mask_bindings=e.save_arrays(p/'masks',masks)
        config=dict(reference_count=n,inputs=dict(reference_coordinates=b['references'],query_coordinates=b['queries'],ids=b['ids']),
            index=dict(reference_owner_order=b['order'],reference_owner_offsets=b['starts']),
            arms={a:dict(loaded_leaves=v) for a,v in mask_bindings.items()})
        e.worker_init(config,positions,offsets,weights)
        forward=e.score_rows(np.arange(nq));reverse=e.score_rows(np.arange(nq)[::-1])[::-1]
        with mp.get_context('spawn').Pool(2,initializer=e.worker_init,initargs=(config,positions,offsets,weights)) as pool:
            parallel=list(pool.map(e.score_rows,[[r] for r in range(nq)]))
        for row,values,cache in forward:
            assert cache==7
            start,stop=offsets[row:row+2]
            truth=dict(offsets=np.array([0,stop-start]),ids=ri[positions[start:stop]],weights=weights[start:stop],
                query_ids_sha256=array_sha256(qi[row:row+1]),reference_ids_set_sha256=array_sha256(np.sort(ri)))
            for arm,actual in values.items():
                expected=e.metrics.score_exact(queries[row:row+1],refs,qi[row:row+1],ri,truth,
                    eligible_ref_mask=masks[arm][row,owner],budgets=e.metrics.PRIMARY_BUDGETS,scaled_fractions=e.metrics.SCALED_FRACTIONS)
                for key,value in actual.items():
                    np.testing.assert_array_equal(value,expected[key] if key in ['rank_strictly_closer','rank_tie_count'] else expected[key][0])
                    np.testing.assert_array_equal(value,reverse[row][1][arm][key]);np.testing.assert_array_equal(value,parallel[row][0][1][arm][key])
        assert len({tuple(v['recall']) for v in forward[0][1].values()})>1
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),main_qualification=bind(e.QUAL),
        producer=bind(e.__file__),core=bind(e.core.__file__),distinct_unions_per_query=7,queries=nq,
        independent_full_mask_oracles=21,forward_reverse_spawn_identical=True,
        self_exclusion_fractional_truth_shared_coordinate_ties_verified=True,
        all_six_budgets_and_all_worker_arrays_checked=True,no_real_outputs_or_jobs_created=True,completed_utc=now()))
    print('R39 supplemental21exact masked cases passed with7distinct unions per query.',flush=True)

if __name__=='__main__':run()
