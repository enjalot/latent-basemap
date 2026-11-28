"""Synthetic ray/beam oracles before any R37 actual coordinates are read."""
from .common import *
from . import source_directed_ray_core as core
from .spatial_branch_search_core import full_scores
import numpy as np

INTENT=ROOT/'registrations/round37-source-directed-ray-search-intent-v1.json'
QUAL=ROOT/'reports/source-directed-ray-core-qualification-v1.json'


def same(a,b):
    assert a.keys()==b.keys()
    for k in a:
        if isinstance(a[k],np.ndarray):np.testing.assert_array_equal(a[k],b[k])
        else:assert a[k]==b[k],k


def run():
    assert read(INTENT)['new_ray_coordinates_opened'] is False
    rng=np.random.default_rng(37025);witnesses=segments=0;records=[]
    for n,scale,offset,duplicates in [(15,1.,0.,False),(35,1.,0.,False),(80,1.,0.,True),
            (300,1.,0.,False),(80,1e-6,0.,False),(80,2.,1e6,False)]:
        lo=offset+scale*np.array([.13,.21]);hi=lo+scale*np.array([.7,1.3])
        points=lo+rng.uniform(.001,.999,(n,2))*(hi-lo)
        if duplicates:points[:20]=points[20]
        positive=points[rng.choice(n,15,replace=False)];baseline=lo+.43*(hi-lo)
        for j in range(15):
            destination=positive[j];candidates,count=core.segment_candidates(points,positive,baseline,destination)
            assert count==1 and len(candidates)<=33
            np.testing.assert_array_equal(candidates[-1],destination)
            assert ((candidates>=lo)&(candidates<=hi)).all()
            t=np.linspace(0,1,257);grid=baseline+t[:,None]*(destination-baseline)
            values=full_scores(points,grid,positive);proposed=full_scores(points,np.vstack([baseline,candidates]),positive)
            assert proposed.max()+1e-14>=values.max()
            distances=((grid[:,None]-points)**2).sum(2);to_site=((grid-destination)**2).sum(1)
            strict=(distances<to_site[:,None]).sum(1);assert (np.diff(strict)<=0).all()
            witnesses+=len(grid);segments+=1
        outputs={a:core.optimize(points,positive,baseline,lo,hi,a) for a in core.ARMS}
        for a in reversed(core.ARMS):same(outputs[a],core.optimize(points,positive,baseline,lo,hi,a))
        for a,v in outputs.items():
            assert v['proxy']>=v['initial_proxy'] and v['stages_performed']<=2 and v['line_calls']<=core.MAX_LINES[a]
            assert v['maximum_beam_width']<=4 and v['proposals']<=33*core.MAX_LINES[a]+30
            assert v['owner_point_line_work']==15*n*v['line_calls']
        records.append(dict(reference_rows=n,scale=scale,offset=offset,duplicates=duplicates,
            arms={a:{k:v[k] for k in ['initial_proxy','proxy','line_calls','proposals','maximum_beam_width','neutral_beam_states']} for a,v in outputs.items()}))
    coords=np.array([[0,0],[.1,0],[1,1],[1,0],[0,0],[.5,.5]],np.float64);values=np.array([.5,.5,.5,.5,.5,.4])
    np.testing.assert_array_equal(core.unique_rows(coords),[0,1,2,3,5])
    np.testing.assert_array_equal(core.select_beam(coords,values,np.zeros(2),np.ones(2)),[0,2,3,1])
    values[3]=.6;np.testing.assert_array_equal(core.select_beam(coords,values,np.zeros(2),np.ones(2)),[3,0,2,1])
    np.testing.assert_array_equal(core.select_beam(coords,values,np.zeros(2),np.ones(2),10),[3,0,2,1,5])
    # A complete tie plateau allows internal beam motion but cannot alter the
    # final request coordinate without a strict objective improvement.
    points=np.full((80,2),.5);positive=points[:15];lo=np.zeros(2);hi=np.ones(2);baseline=np.array([.23,.79])
    plateaus=[]
    for a in core.ARMS:
        v=core.optimize(points,positive,baseline,lo,hi,a);np.testing.assert_array_equal(v['coordinates'],baseline)
        assert v['proxy']==15/80 and v['proxy_gain']==0
        plateaus.append(dict(arm=a,neutral_beam_states=v['neutral_beam_states']))
        v=core.optimize(points[:15],positive,baseline,lo,hi,a)
        assert v['proxy']==1 and v['line_calls']==v['proposals']==v['stages_performed']==0
    p,c=core.segment_candidates(points,positive,positive[0],positive[0]);assert c==0
    np.testing.assert_array_equal(p,positive[:1])
    for baseline,direction,expected in [(np.array([0.,0.]),np.array([1.,1.]),[0.,1.]),
            (np.array([.3,.7]),np.array([1.,0.]),[-.3,.7]),(np.array([1.,1.]),np.array([1.,-1.]),[0.,0.])]:
        np.testing.assert_allclose(core.line_interval(baseline,direction,lo,hi),expected,atol=0,rtol=1e-15)
    invalid=[lambda:core.optimize(points[:14],positive,baseline,lo,hi,'site_beam4'),
        lambda:core.optimize(points,positive[:14],baseline,lo,hi,'site_beam4'),
        lambda:core.optimize(points,positive,[-1.,.2],lo,hi,'site_beam4'),
        lambda:core.optimize(points,positive,baseline,lo,lo,'site_beam4'),
        lambda:core.optimize(points,positive,baseline,lo,hi,'unlimited'),
        lambda:core.select_beam(coords,values,lo,hi,0)]
    for fn in invalid:
        try:fn()
        except (AssertionError,ValueError,IndexError):pass
        else:raise AssertionError('Invalid ray fixture accepted.')
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),core=bind(core.__file__),intent=bind(INTENT),
        bound_sources=[bind(REPO/'experiments/openalex_scale48_20261024/query_lines_core.py'),
            bind(REPO/'experiments/openalex_scale48_20261024/spatial_branch_search_core.py'),
            bind(REPO/'experiments/openalex_windows_20261024/query_geometry_core.py')],
        directed_segments=segments,dense_segment_witnesses=witnesses,site_strict_rank_monotonicity_verified=True,
        dense_grid_best_not_better_than_retained_event_candidates=True,exact_endpoints_and_zero_segments=True,
        deterministic_unique_diverse_beam_order_oracles=True,scaled_translated_duplicate_and_small_population_cases=records,
        reverse_request_full_score_containment_and_work_bounds=True,tie_plateau_final_baseline_retained=plateaus,
        exact_proxy_one_zero_work=True,owner_line_boundaries_verified=True,invalid_inputs_rejected=len(invalid),
        no_actual_new_ray_coordinate_or_evaluation_truth_opened=True,completed_utc=now()))
    print('R37 core qualified:',segments,'segments;',witnesses,'dense witnesses and all beam/search replays.',flush=True)


if __name__=='__main__':run()
