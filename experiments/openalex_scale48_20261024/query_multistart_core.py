"""Restart the unchanged rank-region optimizer around dispersed source anchors."""
import itertools
import numpy as np
from .query_lines_core import improve
from experiments.openalex_windows_20261024.query_geometry_core import full_scores


def farthest_first(positive,limit=4):
    points=np.asarray(positive,np.float64)
    assert points.shape==(15,2) and np.isfinite(points).all() and 1<=limit<=15
    selected=[0]
    nearest=np.square(points-points[0]).sum(axis=1)
    while len(selected)<limit:
        index=int(np.argmax(nearest))
        if nearest[index]==0:break
        selected.append(index)
        nearest=np.minimum(nearest,np.square(points-points[index]).sum(axis=1))
    assert len(set(selected))==len(selected)
    return np.asarray(selected,np.int32)


def optimize(points,positive,baseline,radius,lower,upper):
    points=np.asarray(points,np.float64);positive=np.asarray(positive,np.float64)
    baseline=np.asarray(baseline,np.float64);lower=np.asarray(lower,np.float64);upper=np.asarray(upper,np.float64)
    assert np.isfinite(points).all() and np.isfinite(positive).all() and radius>=0
    assert ((points>=lower)&(points<upper)).all()
    assert ((positive>=lower)&(positive<upper)).all() and ((baseline>=lower)&(baseline<upper)).all()
    seeds=farthest_first(positive,4);closed_upper=np.nextafter(upper,lower)
    best=baseline.copy();best_score=float(full_scores(points,best[None],positive)[0])
    before=best_score;stages=[];scores=[];counts=[];winners=[];winner=-1;total=0
    for index in range(4):
        if index<len(seeds):
            center=positive[seeds[index]].copy()
            proposed,values,count=improve(points,positive,center,center,float(radius),lower,closed_upper)
            total+=count
            # Strict improvement retains the baseline/earlier start on ties.
            if values[-1]>best_score:best=proposed[-1].copy();best_score=float(values[-1]);winner=index
        if index in [1,3]:
            stages.append(best.copy());scores.append(best_score);counts.append(total);winners.append(winner)
    stages=np.asarray(stages);scores=np.asarray(scores)
    verified=full_scores(points,np.vstack([baseline,stages]),positive)
    np.testing.assert_array_equal(verified,np.r_[before,scores])
    assert (np.diff(verified)>=0).all() and ((stages>=lower)&(stages<upper)).all()
    return stages,scores,np.asarray(counts,np.int64),seeds,np.asarray(winners,np.int32)


def qualify():
    from .common import ROOT,Path,bind,read,immutable,now
    rng=np.random.default_rng(19025);selection=[]
    for _ in range(8):
        positive=rng.uniform(.1,.9,(15,2));selected=farthest_first(positive)
        oracle=[0]
        while len(oracle)<4:
            distances=[min(float(np.square(p-positive[j]).sum()) for j in oracle) for p in positive]
            oracle.append(int(np.argmax(distances)))
        np.testing.assert_array_equal(selected,oracle)
        np.testing.assert_array_equal(farthest_first(positive*4+2),selected)
        nearest=np.sqrt(np.square(positive[:,None]-positive[selected][None,:]).sum(2)).min(1).max()
        optimum=min(np.sqrt(np.square(positive[:,None]-positive[list(c)][None,:]).sum(2)).min(1).max()
                    for c in itertools.combinations(range(15),4))
        assert nearest<=2*optimum+1e-14
        selection.append(dict(greedy_cover_radius=float(nearest),optimal_discrete_cover_radius=float(optimum)))
    duplicate=np.repeat([[.25,.25]],15,axis=0)
    np.testing.assert_array_equal(farthest_first(duplicate),[0])
    fixture=[]
    for seed in [7,19,42]:
        rr=np.random.default_rng(seed);points=rr.uniform(.05,.95,(96,2))
        positive=points[rr.choice(len(points),15,replace=False)]
        baseline=positive[0].copy();radius=.04;lower=np.zeros(2);upper=np.ones(2)
        before=points.copy();first=optimize(points,positive,baseline,radius,lower,upper)
        second=optimize(points,positive,baseline,radius,lower,upper)
        for a,b in zip(first,second):np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(points,before)
        fixture.append((points,positive,baseline,radius,lower,upper,first))
    for case in fixture[::-1]:
        replay=optimize(*case[:6])
        for a,b in zip(replay,case[6]):np.testing.assert_array_equal(a,b)
    # The first-positive trust ball cannot reach a remote majority of positives.
    a=rng.normal([.2,.2],.005,(24,2));b=rng.normal([.8,.8],.005,(24,2))
    points=np.r_[a,b];positive=np.r_[a[:4],b[:11]];baseline=positive[0]
    lower=np.zeros(2);upper=np.ones(2);radius=.02
    local,local_scores,_=improve(points,positive,baseline,baseline,radius,lower,np.nextafter(upper,lower))
    result=optimize(points,positive,local[-1],radius,lower,upper)
    assert result[1][-1]>local_scores[-1] and np.linalg.norm(result[0][-1]-baseline)>.5
    # All duplicate anchors still give two stable checkpoints without inventing
    # extra seeds, and rank-cutoff ties use the inherited exact scoring core.
    points=np.r_[duplicate,rng.uniform(.4,.9,(49,2))]
    zero=optimize(points,duplicate,duplicate[0],0.,lower,upper)
    np.testing.assert_array_equal(zero[0],np.repeat(duplicate[:1],2,axis=0))
    prior=ROOT/'reports/query-lines-qualification-v1.json'
    assert read(prior)['status']=='passed'
    immutable(ROOT/'reports/query-multistart-qualification-v1.json',dict(status='passed',core=bind(Path(__file__)),
        line_core=bind(Path(__file__).with_name('query_lines_core.py')),
        score_core=bind(Path('/home/enjalot/code/latent-basemap/experiments/openalex_windows_20261024/query_geometry_core.py')),
        inherited_qualification=bind(prior),farthest_first_exhaustive_small_cover_checks=selection,
        fixed_positive_order_breaks_seed_ties=True,duplicate_and_zero_radius_cases_passed=True,
        single_request_and_reversed_request_replays=True,reference_coordinates_unchanged=True,
        exact_score_monotonicity_and_half_open_containment=True,
        separated_islands_fixture=dict(first_ball_score=float(local_scores[-1]),multistart_score=float(result[1][-1]),
            movement_outside_original_trust_ball_but_inside_owner=True),
        no_guarantee_for_rank_recovery_from_cover_radius=True,qualification_only_no_research_data_read=True,completed_utc=now()))
    print('Dispersed-anchor query restarts qualified')


if __name__=='__main__':qualify()
