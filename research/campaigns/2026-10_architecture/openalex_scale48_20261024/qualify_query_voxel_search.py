"""Dense synthetic witnesses for dimensional independent-query search."""
from .common import *
from . import query_voxel_search_core as core
from . import query_multistart_core_v2 as prior
from experiments.openalex_windows_20261024 import query_geometry_core as geometry
from scipy.spatial import cKDTree
import numpy as np
import itertools

QUAL = ROOT/'reports/query-voxel-search-qualification-v1.json'


def scalar(points, positions, positive):
    result = []
    for q in np.asarray(positions,np.float64):
        distances = []
        for point in np.asarray(points,np.float64):
            parts = [(q[j]-point[j])**2 for j in range(len(q))]
            value = parts[0]
            for v in parts[1:]: value += v
            distances.append(value)
        cutoff = sorted(distances)[14]
        strict = sum(v<cutoff for v in distances); tied = sum(v==cutoff for v in distances)
        credit = 0.
        for point in np.asarray(positive,np.float64):
            parts = [(q[j]-point[j])**2 for j in range(len(q))]
            value = parts[0]
            for v in parts[1:]: value += v
            credit += 1 if value<cutoff else (15-strict)/tied if value==cutoff else 0
        result.append(credit/15)
    return np.asarray(result)


def run():
    rng = np.random.default_rng(26025); dense = []; replay = []; searches = []
    for dimension in [2,3]:
        random = rng.uniform(.05,.95,(96,dimension))
        shell = np.tile(np.r_[np.eye(dimension),-np.eye(dimension)],(20,1))
        for label, points, positions in [
            ('random',random,rng.uniform(.1,.9,(13,dimension))),
            ('float32',random.astype(np.float32),rng.uniform(.1,.9,(13,dimension)).astype(np.float32)),
            ('duplicates',np.r_[np.repeat(random[:1],47,axis=0),random],random[:8]),
            ('symmetric_shell',shell,np.r_[np.zeros((1,dimension)),np.eye(dimension)*.125]),
            ('collapsed',np.full((96,dimension),.25),np.full((3,dimension),.25))]:
            positive = points[:15]
            a = core.scores(cKDTree(points),points,positions,positive)
            b = core.full_scores(points,positions,positive); c = scalar(points,positions,positive)
            np.testing.assert_array_equal(a,b)
            np.testing.assert_allclose(b,c,rtol=0,atol=3e-16)
            dense.append(dict(dimension=dimension,case=label,queries=len(positions),fast_equals_dense=True,scalar_tolerance=3e-16))
        for seed in [7,19,42]:
            rr = np.random.default_rng(seed); points = rr.uniform(.05,.95,(96,dimension))
            positive = points[rr.choice(len(points),15,replace=False)]
            lower = np.zeros(dimension); upper = np.ones(dimension); baseline = positive[0].copy()
            args = (points,positive,baseline,.08,lower,upper)
            before = points.copy(); first = core.optimize(*args); second = core.optimize(*args)
            for left,right in zip(first,second): np.testing.assert_array_equal(left,right)
            np.testing.assert_array_equal(points,before)
            np.testing.assert_array_equal(core.full_scores(points,first[0],positive),first[1])
            assert (np.diff(np.r_[core.full_scores(points,baseline[None],positive),first[1]])>=0).all()
            searches.append((args,first))
            if dimension == 2:
                old = prior.optimize(*args)
                for left,right in zip(first,old): np.testing.assert_array_equal(left,right)
                np.testing.assert_array_equal(core.distance(points,first[0]),geometry.distance(points,first[0]))
                np.testing.assert_array_equal(core.full_scores(points,first[0],positive),geometry.full_scores(points,first[0],positive))
                replay.append(dict(seed=seed,all_coordinates_scores_counts_seeds_winners_bitwise=True))
            # Verify exact affine-rank interval candidates in a full owner.
            direction = np.ones(dimension)/np.sqrt(dimension)
            lo,hi = core.limits(baseline,direction,baseline,.08,lower,upper)
            positions,prediction = core.lines.line_candidates(points,positive,baseline,direction,lo,hi)
            np.testing.assert_allclose(core.full_scores(points,positions,positive),prediction,rtol=0,atol=2e-15)
        # Boundary and zero-radius behavior uses legal inclusive representable
        # endpoints that remain inside a physical half-open tile.
        physical_upper = np.ones(dimension)
        upper = np.nextafter(np.ones(dimension,np.float32),np.zeros(dimension,np.float32)).astype(np.float64)
        points = rng.uniform(.05,.95,(96,dimension)); points[0] = upper; points[1] = 0
        positive = points[:15]; baseline = points[0]
        for radius in [0.,.05]:
            result = core.optimize(points,positive,baseline,radius,np.zeros(dimension),upper)
            assert ((result[0]>=0)&(result[0]<=upper)&(result[0]<physical_upper)).all()
        duplicate = np.full((15,dimension),.25)
        np.testing.assert_array_equal(core.farthest_first(duplicate),[0])
        result = core.optimize(np.r_[duplicate,np.full((40,dimension),.75)],duplicate,duplicate[0],0.,np.zeros(dimension),np.ones(dimension))
        np.testing.assert_array_equal(result[0],np.repeat(duplicate[:1],2,axis=0))
        # A small exact cover oracle checks farthest-first selection in 3D too.
        positive = rng.uniform(.05,.95,(15,dimension)); chosen = core.farthest_first(positive)
        oracle = [0]
        while len(oracle)<4:
            oracle.append(int(np.argmax([min(float(np.square(p-positive[j]).sum()) for j in oracle) for p in positive])))
        np.testing.assert_array_equal(chosen,oracle)
        radius = np.sqrt(np.square(positive[:,None]-positive[chosen][None]).sum(2)).min(1).max()
        best = min(np.sqrt(np.square(positive[:,None]-positive[list(c)][None]).sum(2)).min(1).max()
                   for c in itertools.combinations(range(15),4))
        assert radius <= 2*best+1e-14
    for args,first in searches[::-1]:
        for left,right in zip(core.optimize(*args),first): np.testing.assert_array_equal(left,right)
    for sweep in [0,1]:
        directions = core.directions(sweep)
        np.testing.assert_allclose(np.square(directions).sum(1),1.,atol=3e-16,rtol=0)
        assert len(np.unique(directions,axis=0)) == 8 and (directions[:,2]>0).all()
        assert np.linalg.matrix_rank(directions) == 3
        for direction in directions:
            center = np.array([.5,.5,.5]); lower = np.array([.2,.3,.4]); upper = np.array([.8,.9,.7])
            lo,hi = core.limits(center,direction,center,.5,lower,upper)
            values = center+np.linspace(lo,hi,101)[:,None]*direction
            assert ((values>=lower-1e-15)&(values<=upper+1e-15)).all()
            assert (np.linalg.norm(values-center,axis=1)<=.5+1e-15).all()
    assert read(prior.QUAL)['status'] == 'passed'
    immutable(QUAL,dict(status='passed',core=bind(core.__file__),qualifier=bind(Path(__file__)),
        bound_sources=[bind(core.lines.__file__),bind(core.starts.__file__),bind(prior.__file__),bind(geometry.__file__)],
        inherited_qualification=bind(prior.QUAL),dense_fixtures=dense,two_dimensional_original_replays=replay,
        exact_line_interval_predictions_replayed=True,three_dimensional_farthest_first_exact_cover_oracle=True,
        duplicate_zero_radius_and_legal_endpoint_cases=True,reference_arrays_unchanged=True,
        forward_reverse_and_single_request_bitwise_replays=True,full_proxy_monotonicity=True,
        directions_per_sweep=8,sweeps=2,three_dimensional_directions='Fixed golden-angle hemisphere sequence; half-step azimuth offset on second sweep. Bidirectional exact line search; no sampling convergence claim.',
        qualification_only_no_research_data_read=True,completed_utc=now()))
    print('Voxel query core qualified:',len(dense),'dense fixtures;',len(replay),'exact 2D multistart replays.',flush=True)


if __name__ == '__main__': run()
