"""Bounded semantic witnesses for M3 cohort and profile integration."""
from pathlib import Path
import sys
import time
import traceback
from .durable_common import read, write


def run(np):
    from .owner_m3_cohorts_v1 import inverse_cdf, fit_tree, route
    from .owner_m3_profiles_v1 import description, full_subset
    from .architecture_truth_v1 import build_truth, complete_truth_identity
    from .architecture_rank_v1 import validate_architecture_truth
    from .architecture_profiles_v1 import point_window_rank, score_from_rank
    from experiments.benchmark_20261019.truth import array_sha256
    cuts = inverse_cdf(np.asarray([0.,0.,0.,1.,2.]), [.2,.4,.6,.8], np)
    if cuts.tolist() != [0.,0.,0.,1.] or np.searchsorted(cuts,[0.,1.,2.],side='right').tolist() != [3,4,4]:
        raise AssertionError('Empirical quintile ties must enter upper bins, preserving empty bins')
    tree = fit_tree(np.repeat(np.arange(4,dtype=np.float32)[:,None],3,axis=1),np)
    if tree['nodes']['0']['axis'] != 0 or tree['nodes']['0']['cut'] != 1.:
        raise AssertionError('Empirical median differs from interpolated median; lowest-axis IQR tie required')
    collapsed = fit_tree(np.zeros((32,3),np.float32),np)
    labels = route(collapsed,np.asarray([[0.,0.,0.],[-1.,0.,0.]],np.float32),np)
    if labels.tolist() != [30,-1] or len(collapsed['nodes']) != 15:
        raise AssertionError('Empty branches must persist without fabricated cuts')
    summary = description(np.asarray([1.,np.inf]),np)
    if summary['mean'] != '+infinity' or summary['quantiles'][-1] != '+infinity' or summary['finite_conditional']['N'] != 1:
        raise AssertionError('Unreachable inverse values were omitted')
    undefined = description(np.asarray([1.,np.nan]),np)
    if undefined['status'] != 'undefined' or undefined['undefined'] != 1:
        raise AssertionError('Undefined population values must remain explicit')
    ri=np.arange(64,dtype=np.int64)+100;rf=np.arange(64,dtype=np.int64)
    qi=np.asarray([100,999,998],np.int64);qf=np.asarray([0,999,998],np.int64)
    ref=np.zeros((64,768),np.float32);ref[:,0]=np.arange(64)//4
    query=np.zeros((3,768),np.float32);query[:,0]=[0,4,8]
    truth=build_truth(query,ref,qi,ri,qf,rf,provenance={'scope':'synthetic integration fixture'},query_batch_rows=2,reference_chunk_rows=17,maximum_tied_entries=4096)
    positions=np.asarray([2,0],np.int64);sub=full_subset(truth,positions,qi[positions],qf[positions],np)
    validate_architecture_truth(sub,qi[positions],ri,15)
    if (sub['complete_truth_identity'] != complete_truth_identity(sub)
            or sub['query_families_sha256'] != array_sha256(qf[positions])):
        raise AssertionError('Subset lost complete truth or family identity')
    for i,j in enumerate(positions):
        lo,hi=sub['offsets'][i:i+2];a,b=truth['offsets'][j:j+2]
        for key in ['ids','weights','source_distances_squared']:
            if not np.array_equal(sub[key][lo:hi],truth[key][a:b]):
                raise AssertionError('Subset truncated or reordered complete source ties')
    qm=np.zeros((2,3),np.float32);rm=np.zeros((64,3),np.float32)
    rank=point_window_rank(qm,rm,qi[positions],ri,sub,query_families=qf[positions],reference_families=rf)
    profile=score_from_rank(qi[positions],ri,sub,rank,query_families=qf[positions],reference_families=rf,budget_rounding_rule='half_up')
    expected=15/profile['eligible_reference_count']
    if not np.allclose(profile['recall'][:,0],expected,atol=1e-12,rtol=1e-12):
        raise AssertionError('Collapsed full-tie recall differs from analytic15/legalpopulation')
    t=time.monotonic()
    sequence=np.arange(1000000,dtype=np.float64)
    whole=np.column_stack([np.sin(sequence*v) for v in (.013,.017,.019)]).astype(np.float32)
    native_tree=fit_tree(whole[:8192],np)
    counts=[]
    for _ in range(2):
        region=route(native_tree,whole,np)
        counts.append([int(np.count_nonzero(region==i)) for i in range(15,31)])
    cohort_seconds=time.monotonic()-t
    if any(sum(v)!=1000000 for v in counts):
        raise AssertionError('Original-size synthetic region occupancy incomplete')
    t=time.monotonic()
    values=np.column_stack([((np.arange(4096)*(j+1))%1024)/1024 for j in range(45)])
    for cohort in range(27):
        mask=np.ones(4096,bool) if cohort==0 else np.arange(4096)%5==cohort%5
        for column in values.T:description(column[mask],np)
    summary_seconds=time.monotonic()-t
    return dict(status='passed',quintile_upper_ties=True,empirical_median_and_axis_tie=True,
        empty_branches_explicit=True,infinite_and_undefined_tails_retained=True,
        complete_source_subset_and_family_identity=True,collapsed_fractional_recall=True,
        original_size_synthetic_cost=dict(cohort8192_and_two_full1M_regions_seconds=cohort_seconds,
            all27cohort45column_summaries4096_seconds=summary_seconds,rows=1000000,calibration=8192),
        scope='Synthetic CPU integration checks only; no candidate outcomes or shortened scientific roster.')


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True)
    start=time.monotonic()
    try:
        from .owner_p4_worker_v1 import environment
        np,torch,guard=environment(spec)
        result=run(np)
        write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-start));raise


if __name__=='__main__':main(sys.argv[1])
