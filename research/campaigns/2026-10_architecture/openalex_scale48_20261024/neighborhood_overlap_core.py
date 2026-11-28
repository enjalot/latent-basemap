"""Matched-K neighborhood recovery with explicit independent cutoff ties."""
import numpy as np
from scipy.spatial import cKDTree
from experiments.benchmark_20261019.metrics import _map_distance

KS=(15,64,256,1024,4096)
STATISTICS=('recovery','chance_adjusted_recovery','source_tie_ceiling')


def membership(distances,k):
    d=np.asarray(distances,np.float64); assert d.ndim==1 and np.isfinite(d).all() and (d>=0).all()
    assert 0<k<=len(d)
    cutoff=float(np.partition(d,k-1)[k-1]); inside=d<cutoff; tied=d==cutoff
    fraction=(k-int(inside.sum()))/int(tied.sum())
    weights=inside.astype(np.float64)+fraction*tied
    np.testing.assert_allclose(weights.sum(),k,rtol=0,atol=1e-9)
    return weights,dict(cutoff=cutoff,strict=int(inside.sum()),ties=int(tied.sum()),fraction=fraction)


def recover(source_positions,source_distances,map_positions,map_distances,ks,n):
    source_positions=np.asarray(source_positions,np.int64); map_positions=np.asarray(map_positions,np.int64)
    for positions,distances in [(source_positions,source_distances),(map_positions,map_distances)]:
        assert positions.shape==np.asarray(distances).shape and len(np.unique(positions))==len(positions)
        assert (positions>=0).all() and (positions<n).all()
    common,si,mi=np.intersect1d(source_positions,map_positions,assume_unique=True,return_indices=True)
    result=[];details=[]
    for k in ks:
        assert k<n
        sw,sd=membership(source_distances,k); mw,md=membership(map_distances,k)
        value=float(np.dot(sw[si],mw[mi])/k); chance=k/n
        ceiling=float(np.dot(sw,sw)/k)
        assert -1e-12<=value<=ceiling+1e-12 and ceiling<=1+1e-12
        result.append([value,(value-chance)/(1-chance),ceiling])
        details.append(dict(k=int(k),source=sd,mapped=md,matched_candidate_count=len(common),chance=chance))
    return np.asarray(result),details


def map_candidates(query,coordinates,k,tree=None):
    tree=cKDTree(coordinates) if tree is None else tree
    approximate,_=tree.query(query,k=min(k,len(coordinates)),workers=1)
    radius=np.nextafter(float(np.max(approximate)),np.inf)*(1+1e-12)+1e-14
    positions=np.sort(np.asarray(tree.query_ball_point(query,radius),np.int64))
    assert len(positions)>=k
    distances=_map_distance(query,coordinates[positions])
    cutoff=np.partition(distances,k-1)[k-1]; mask=distances<=cutoff
    return positions[mask],distances[mask]


def qualify():
    from .common import ROOT,Path,bind,immutable,now
    import itertools
    def subsets(d,k):
        cut=sorted(d)[k-1]; inside={i for i,x in enumerate(d) if x<cut}; tied=[i for i,x in enumerate(d) if x==cut]
        return [inside|set(part) for part in itertools.combinations(tied,k-len(inside))]
    cases=[([0,1,2,3,4,5],[0,1,2,3,4,5]),([0,0,0,1,2,3],[2,0,0,0,1,3]),
           ([0]*6,[0,1,2,3,4,5]),([0,1,2,3,4,5],[0]*6),([0]*6,[0]*6)]
    witnesses=[]
    for source,mapped in cases:
        values,_=recover(np.arange(6),source,np.arange(6),mapped,[1,2,3,4,5],6)
        for j,k in enumerate([1,2,3,4,5]):
            actual=np.mean([len(a&b)/k for a in subsets(source,k) for b in subsets(mapped,k)])
            np.testing.assert_allclose(values[j,0],actual,rtol=0,atol=2e-15)
            weights,_=membership(source,k)
            ceiling=max(sum(weights[list(part)])/k for part in itertools.combinations(range(6),k))
            np.testing.assert_allclose(values[j,2],ceiling,rtol=0,atol=2e-15)
        if len(set(source))==1 or len(set(mapped))==1:
            np.testing.assert_allclose(values[:,1],0,rtol=0,atol=1e-15)
        witnesses.append(dict(source=source,mapped=mapped,all_independent_tie_resolutions_replayed=True,source_ceiling_exhaustive=True))
    # Full permutation averaging reproduces the disjoint-query random baseline k/N.
    total=np.zeros(5)
    for permutation in itertools.permutations(range(6)):
        values,_=recover(np.arange(6),np.arange(6),np.arange(6),permutation,[1,2,3,4,5],6)
        total+=values[:,0]
    np.testing.assert_allclose(total/720,np.arange(1,6)/6,rtol=0,atol=1e-14)
    rng=np.random.default_rng(100); replay=[]
    for dim in [2,3]:
        points=rng.normal(size=(97,dim));points[:40]=0;tree=cKDTree(points)
        for query in [np.zeros(dim),rng.normal(size=dim)]:
            positions,distances=map_candidates(query,points,32,tree)
            full=_map_distance(query,points); cut=np.partition(full,31)[31]
            np.testing.assert_array_equal(positions,np.flatnonzero(full<=cut))
            np.testing.assert_array_equal(distances,full[positions])
            perm=rng.permutation(len(positions)); a,_=recover(positions,distances,positions,distances,[15,32],len(points))
            b,_=recover(positions[perm],distances[perm],positions[::-1],distances[::-1],[15,32],len(points))
            np.testing.assert_allclose(a,b,rtol=0,atol=1e-15);replay.append(dict(dimension=dim,candidates=len(positions)))
    # A two-error-width envelope around an approximate kth value contains all
    # exact top-k members, including ties. It is a candidate filter only.
    for case in range(50):
        exact=np.round(rng.uniform(0,2,101),3);tol=1e-8
        approximate=exact+rng.uniform(-tol,tol,len(exact));k=17
        provisional=np.partition(approximate,k-1)[k-1]
        selected=approximate<=provisional+2*tol
        true_cut=np.partition(exact,k-1)[k-1]
        assert selected[exact<=true_cut].all()
        np.testing.assert_array_equal(np.partition(exact[selected],k-1)[k-1],true_cut)
    immutable(ROOT/'reports/neighborhood-overlap-core-qualification-v1.json',dict(status='passed',core=bind(Path(__file__)),
        map_distance_core=bind(Path(__file__).parents[1]/'benchmark_20261019/metrics.py'),
        exhaustive_tie_cases=witnesses,random_permutation_baseline_cases=720,map_candidates_full_distance_oracles=replay,
        two_error_width_source_envelope_cases=50,no_research_data_opened=True,
        interpretation='Independent tie draws define expected intersection. The source tie ceiling can be below one even for perfectly retained source distances. Chance correction uses K/N for disjoint query/reference populations.',completed_utc=now()))
    print('Matched-K overlap core qualified')


if __name__=='__main__':qualify()
