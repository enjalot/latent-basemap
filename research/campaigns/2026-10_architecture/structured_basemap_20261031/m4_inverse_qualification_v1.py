"""UNEXECUTED M4 single-view inverse fixtures; no admission/CLI."""
from __future__ import annotations

import numpy as np

from .architecture_truth_v1 import build_truth
from .architecture_profiles_v1 import point_window_rank,score_from_rank
from .m4_inverse_v1 import single_view_inverse


def require(value,label):
    if not bool(value):raise AssertionError(label)


def fixture(n,*,exclude_last=False,source_tied=True,mixed_map=False):
    query=np.zeros((1,2),np.float32);source=np.zeros((n,2),np.float32)
    source[:,0]=1 if source_tied else np.arange(1,n+1,dtype=np.float32)
    qi=np.asarray([-1],np.int64);ri=np.arange(n,dtype=np.int64);qf=qi.copy();rf=ri.copy()
    truth=build_truth(query,source,qi,ri,qf,rf,provenance={'fixture':'M4-complete-support-v1'},
        query_batch_rows=1,reference_chunk_rows=17,maximum_tied_entries=1000)
    qm=np.zeros((1,3),np.float32);rm=np.zeros((n,3),np.float32)
    if mixed_map:rm[:,0]=np.where(np.arange(n)<5,1,np.where(np.arange(n)<15,2,3))
    qc=np.zeros(1,np.int64);rc=np.zeros(n,np.int64)
    if exclude_last:rc[-1]=1
    rank=point_window_rank(qm,rm,qi,ri,truth,query_families=qf,reference_families=rf,query_charts=qc,reference_charts=rc)
    profile=score_from_rank(qi,ri,truth,rank,query_families=qf,reference_families=rf,
        query_charts=qc,reference_charts=rc,budget_rounding_rule='ceil')
    return profile,truth


def reject(function):
    try:function()
    except (ValueError,TypeError):return
    raise AssertionError('Malformed or wrong-view inverse was accepted')


def run_fixture_suite():
    observations=[]
    for n in range(17,128):
        profile,truth=fixture(n);result=single_view_inverse(profile,truth,view_kind='fixed_named_view')
        require(result['inverse_budgets'][0,-1]==n,'All map ties must be completely included at complete-source-support target')
        full=result['full_view_recovered_mass'][0]
        require(bool(result['literal_fp64_mass15_unreachable'][0])==(full<15),'Literal floating threshold was silently repaired')
        literal=float(result['literal_fp64_mass15_inverse'][0])
        observations.append(dict(rows=n,mass=float(full),literal_inverse=None if np.isposinf(literal) else literal,
            literal_unreachable=bool(np.isposinf(literal)),semantic_inverse=n))
    require(any(v['mass']<15 for v in observations) and any(v['mass']>15 for v in observations),
        'Non-dyadic fixture did not expose both signs of full-mass FP64 reduction error')
    profile,truth=fixture(17,exclude_last=True)
    excluded=single_view_inverse(profile,truth,view_kind='point_selected_single_view')
    require(np.isposinf(excluded['inverse_budgets'][0,-1]) and excluded['missing_positive_support_items'][0]==1,'Excluded source support was made reachable')
    # Only15 source items carry mass, but all32 map coordinates tie. These
    # dyadic probabilities give exact, distinct literal lower thresholds.
    profile,truth=fixture(32,source_tied=False);result=single_view_inverse(profile,truth,view_kind='fixed_named_view')
    require(result['inverse_budgets'][0,-1]==32,'Partial map-boundary inclusion counted as full positive support')
    require(np.array_equal(result['inverse_budgets'][0,:4],np.asarray([3.,7.,11.,22.])),'Unchanged mass1/3/5/10 thresholds differ')
    mixed_profile,mixed_truth=fixture(32,source_tied=False,mixed_map=True)
    mixed=single_view_inverse(mixed_profile,mixed_truth,view_kind='fixed_named_view')
    squared=[float(1 if i<5 else 2 if i<15 else 3)**2 for i in range(32)]
    oracle=max(sum(distance<=squared[i] for distance in squared) for i in range(15))
    require(oracle==15 and mixed['inverse_budgets'][0,-1]==oracle,
        'Completion must use nonzero strictly-closer count plus all boundary ties, not max(ties) or whole eligible count')
    reject(lambda:single_view_inverse(profile,truth,view_kind='equal_total_slot_union'))
    reject(lambda:single_view_inverse(profile,truth,view_kind='changing_view_per_budget_oracle'))
    broken=dict(profile);broken['truth_weights']=profile['truth_weights'].copy();broken['truth_weights'][0]=0
    reject(lambda:single_view_inverse(broken,truth,view_kind='fixed_named_view'))
    broken=dict(profile);broken['truth_ids']=profile['truth_ids'][:-1]
    reject(lambda:single_view_inverse(broken,truth,view_kind='fixed_named_view'))
    return dict(status='passed',non_dyadic_cases=observations,excluded_support_unreachable=True,
        map_boundary_completion=True,mixed_nonzero_strict_completion=True,unchanged_lower_thresholds=True,wrong_view_and_changed_truth_rejected=True,
        scope='Synthetic diagnostic arithmetic only; actual M4 complete-boundary truth, fixed-view ranks, jointly attainable ratio populations, uncertainty and admission remain unqualified.')
