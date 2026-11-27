"""Scorer qualification plus full-shape synthetic analysis measurements."""
from .durable_common import *
from . import cost_score_v2 as cost_score
from . import analysis_primitives
from experiments.universality_capacity_20261028.profiles import mean_intervals
import numpy as np
import sys,time,gc,resource

REG=ROOT/'registrations/phase-a-cost-score-repair-v1.json'


def run(ds):
    r=read(REG)
    for b in r['sources']:checked(b)
    cost_score.run(ds)
    rng=np.random.default_rng(271028);n=6656;features=18
    values=rng.normal(size=(6,n,features));weights=np.asarray(list(read(ROOT/'registrations/phase-a-science-v1.json')['contrasts'].values()))
    assert weights.shape==(12,6)
    started=time.monotonic();delta=np.einsum('kc,cqf->qkf',weights,values).reshape(n,-1);stack_seconds=time.monotonic()-started
    windows=[]
    for _ in range(2):
        started=time.monotonic();ci=mean_intervals(delta,np.arange(n),replicates=2000)
        assert len(ci['mean'])==216 and np.isfinite(ci['ci95_percentile']).all()
        windows.append(time.monotonic()-started)
    del values,delta,ci;gc.collect()
    ids=np.arange(16384,dtype=np.int64);af=rng.normal(size=(16384,2));ac=rng.normal(size=(16384,2))
    transform=np.array([[.6,-.8],[.8,.6]]);bf=3.7*af@transform+np.array([9.,-3.]);bc=3.7*ac@transform+np.array([9.,-3.])
    started=time.monotonic();fit,check,overlap=analysis_primitives.geometry(af,bf,ac,bc,ids);geometry_seconds=time.monotonic()-started
    assert check['normalized_rms']<1e-12 and np.all(overlap==1)
    # Full-size panel collision cost; alignment of a constant map is undefined,
    # so only its exact neighbor/tie operation is exercised and labeled here.
    coincident=np.zeros((16384,2));started=time.monotonic();nn=analysis_primitives.neighbors(coincident,ids);tie_seconds=time.monotonic()-started
    assert np.array_equal(nn[100],np.arange(15)) and np.array_equal(nn[0],np.arange(1,16))
    report=dict(status='complete',registration=bind(REG),dataset=ds,scorer_receipt=bind(ROOT/'phase-a/cost-scores'/(ds+'-repair-v1')/'cost.json'),
        synthetic_only=True,bootstrap=dict(cells=6,queries=6656,unique_families=6656,contrasts=12,features_per_contrast=18,replicates=2000,
            delta_stack_seconds=stack_seconds,two_complete_windows_seconds=windows),
        geometry=dict(alignment_fit_rows=16384,alignment_check_rows=16384,full_pair_seconds=geometry_seconds,
            heldout_affine_residual=check['normalized_rms'],all_neighbors_preserved=True),
        collision=dict(rows=16384,full_tie_neighbor_pass_seconds=tie_seconds,stable_id_boundary_passed=True,
            limitation='Constant-coordinate similarity normalization is undefined; cost-only exact panel-neighbor stress, not a fabricated aligned-distance value.'),
        host_process_maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,completed_utc=now())
    immutable(ROOT/'phase-a/cost-scores'/(ds+'-repair-v1')/'analysis-cost.json',report)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
