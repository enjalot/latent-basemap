"""Source-conditioned fitted/inferred role composition with fractional ties."""
import numpy as np
from scipy.spatial import cKDTree
from experiments.benchmark_20261019.metrics import _map_distance


def cutoff_share(distances, fitted, request=15):
    d=np.asarray(distances,np.float64);labels=np.asarray(fitted,bool)
    assert d.ndim==1 and labels.shape==d.shape and np.isfinite(d).all() and (d>=0).all()
    assert 0<request<=len(d)
    cutoff=np.partition(d,request-1)[request-1];inside=d<cutoff;tied=d==cutoff
    fraction=(request-int(inside.sum()))/int(tied.sum())
    share=(int(labels[inside].sum())+fraction*int(labels[tied].sum()))/request
    return float(share),dict(cutoff=float(cutoff),strict=int(inside.sum()),tied=int(tied.sum()),fraction=float(fraction))


def map_share(query,coordinates,fitted,tree=None,request=15):
    xy=np.asarray(coordinates,np.float64);q=np.asarray(query,np.float64)
    assert xy.ndim==2 and q.shape==(xy.shape[1],) and np.isfinite(q).all()
    tree=cKDTree(xy) if tree is None else tree
    distances,_=tree.query(q,k=request,workers=1)
    radius=np.nextafter(float(np.max(distances)),np.inf)
    radius+=1e-12*max(1.,radius,float(np.max(np.abs(q))),float(np.max(np.abs(tree.mins))),float(np.max(np.abs(tree.maxes))))
    candidates=np.asarray(tree.query_ball_point(q,radius,workers=1),np.int64)
    assert len(candidates)>=request
    value,detail=cutoff_share(_map_distance(q,xy[candidates]),np.asarray(fitted)[candidates],request)
    return value,dict(detail,candidates=len(candidates))


def measurements(source,map_values):
    a,b=np.asarray(source,np.float64),np.asarray(map_values,np.float64)
    assert a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    assert ((a>=0)&(a<=1)).all() and ((b>=0)&(b<=1)).all()
    diversity=lambda x:1/(x*x+(1-x)*(1-x))
    return np.column_stack((a,b,b-a,np.abs(b-a),diversity(a),diversity(b),diversity(b)-diversity(a)))


def qualify():
    from .common import ROOT,Path,bind,immutable,now
    collapsed=np.zeros((60,2));labels=np.r_[np.ones(20,bool),np.zeros(40,bool)]
    share,detail=map_share(np.zeros(2),collapsed,labels)
    assert share==1/3 and detail['strict']==0 and detail['tied']==60 and detail['fraction']==.25
    # Five strict fitted points and a ten-of-twenty mixed cutoff group.
    d=np.r_[np.zeros(5),np.ones(20),np.full(5,4.)]
    fitted=np.r_[np.ones(5,bool),np.ones(8,bool),np.zeros(12,bool),np.ones(5,bool)]
    value,detail=cutoff_share(d,fitted);assert value==.6 and detail['fraction']==.5
    rng=np.random.default_rng(9027);fixtures=[]
    for dimension in [2,3]:
        x=rng.normal(size=(257,dimension));x[3:44]=x[0];x[200:203]*=1e6
        labels=rng.integers(0,2,len(x)).astype(bool);tree=cKDTree(x)
        for query in [x[0],np.zeros(dimension),rng.normal(size=dimension),x[201]+1e-9]:
            estimate,_=map_share(query,x,labels,tree)
            oracle,_=cutoff_share(_map_distance(query,x),labels)
            assert estimate==oracle
            permutation=rng.permutation(len(x));shuffled,_=map_share(query,x[permutation],labels[permutation])
            assert estimate==shuffled
        fixtures.append(dict(dimension=dimension,queries=4,exhaustive_and_permuted_replays=True))
    m=measurements(np.array([0,.5,1]),np.array([1,.5,0]))
    np.testing.assert_array_equal(m[:,2],[1,0,-1]);np.testing.assert_array_equal(m[:,3],[1,0,1]);np.testing.assert_array_equal(m[:,4],[1,2,1])
    np.testing.assert_array_equal(m[:,6],[0,0,0])
    out=ROOT/'reports/role-mixing-core-qualification-v1.json'
    immutable(out,dict(status='passed',collapsed_map_fractional_role_composition=True,partial_cutoff_tie_oracle=True,
        reference_permutation_invariant=True,extreme_coordinate_fixtures=fixtures,
        signed_bias_and_absolute_error_distinct=True,diversity_can_match_despite_opposite_bias=True,
        core=bind(Path(__file__)),ordered_distance_core=bind(Path(__file__).parents[1]/'benchmark_20261019/metrics.py'),completed_utc=now()))
    print('Role-mixing core qualified')


if __name__=='__main__':qualify()
