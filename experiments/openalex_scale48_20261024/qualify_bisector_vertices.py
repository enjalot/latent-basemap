"""Independent arrangement and world-metric checks before R38 actual data."""
from .common import *
from . import bisector_vertex_core as core
from itertools import combinations,product
import numpy as np

INTENT=ROOT/'registrations/round38-bisector-vertex-search-intent-v1.json'
QUAL=ROOT/'reports/bisector-vertex-core-qualification-v1.json'


def oracle(lines,lo,hi):
    all_lines=np.vstack([lines,[[1,0,lo[0]],[1,0,hi[0]],[0,1,lo[1]],[0,1,hi[1]]]])
    normal=all_lines[:,:2];rhs=all_lines[:,2];vertices=[];probes=[]
    for i,j in combinations(range(len(all_lines)),2):
        determinant=normal[i,0]*normal[j,1]-normal[i,1]*normal[j,0]
        if abs(determinant)<=64*core.EPS:continue
        vertex=np.linalg.solve(normal[[i,j]],rhs[[i,j]])
        if not ((vertex>=lo)&(vertex<=hi)).all():continue
        vertices.append(vertex)
        for s,t in [(1,1),(1,-1),(-1,1),(-1,-1)]:
            direction=s*normal[i]+t*normal[j];direction/=np.linalg.norm(direction);events=[]
            for k in range(len(all_lines)):
                if k in [i,j]:continue
                denominator=float(normal[k]@direction)
                if denominator==0:continue
                event=float((rhs[k]-normal[k]@vertex)/denominator)
                if np.isfinite(event) and event>128*core.EPS*(1+np.linalg.norm(vertex)):events.append(event)
            if events:
                p=vertex+.5*min(events)*direction
                if ((p>=lo)&(p<=hi)).all():probes.append(p)
    return np.vstack([np.zeros((1,2)),list(product(*zip(lo,hi))),vertices,probes])


def same(a,b):
    assert a.keys()==b.keys()
    for k in a:
        if isinstance(a[k],np.ndarray):np.testing.assert_array_equal(a[k],b[k])
        else:assert a[k]==b[k],k


def run():
    assert not read(INTENT)['new_vertex_coordinates_opened']
    lo=np.array([-1.,-.75]);hi=np.array([.8,.9]);lines=np.array([[1,0,-.4],[1,0,.2],[0,1,-.3],[0,1,.5]],np.float64)
    actual,counters=core.arrangement(lines,lo,hi);expected=oracle(lines,lo,hi)
    np.testing.assert_allclose(actual,expected,rtol=0,atol=2e-15)
    assert counters['parallel_pairs']>0 and counters['valid_vertices']>4 and counters['contained_probes']>0
    duplicate=np.vstack([lines,lines[0],np.array([1.,1e-16,.3])])
    proposed,stats=core.arrangement(duplicate,lo,hi);assert np.isfinite(proposed).all() and ((proposed>=lo)&(proposed<=hi)).all()
    assert stats['parallel_pairs']>counters['parallel_pairs']
    rng=np.random.default_rng(38025);records=[];identities=0
    for n,scale,offset,duplicates in [(15,1.,0.,False),(35,1.,0.,False),(80,1.,0.,True),
            (300,1.,0.,False),(80,1e-6,0.,False),(80,2.,1e6,False)]:
        lo=offset+scale*np.array([.13,.21]);hi=lo+scale*np.array([.27,1.3]);width=hi-lo
        points=lo+rng.uniform(.001,.999,(n,2))*width
        if duplicates:points[:20]=points[20]
        positive=points[rng.choice(n,15,replace=False)];baseline=lo+.43*width
        pool=core.bisectors(points,positive,baseline,width);lines=pool['lines']
        assert len(pool['pool_rows'])<=128 and np.all(np.diff(abs(lines[:,2]))>=0)
        assert len(np.unique(lines,axis=0))==len(lines)
        if len(lines):np.testing.assert_allclose(np.linalg.norm(lines[:,:2],axis=1),1.,rtol=0,atol=3e-16)
        distance=((points-baseline)**2).sum(1);expected=np.lexsort((np.arange(n),distance))[:min(128,n)]
        expected=expected[~np.any(np.all(points[expected,None,:]==positive[None,:,:],axis=2),axis=1)]
        np.testing.assert_array_equal(pool['pool_rows'],expected)
        for line,(pindex,nindex) in zip(lines[:64],pool['pairs'][:64]):
            p=positive[pindex];negative=points[nindex];coefficient=2*(negative-p)*width;length=np.linalg.norm(coefficient)
            sign=1 if np.dot(coefficient,line[:2])>=0 else -1
            z=rng.uniform(-.3,.3,(7,2));world=baseline+z*width
            direct=((world-negative)**2).sum(1)-((world-p)**2).sum(1)
            predicted=sign*length*(line[2]-z@line[:2])
            tolerance=64*core.EPS*(1+abs(baseline).max())*max(1.,np.linalg.norm(width)**2)
            np.testing.assert_allclose(direct,predicted,rtol=2e-12,atol=tolerance);identities+=len(z)
        values={a:core.optimize(points,positive,baseline,lo,hi,a) for a in core.ARMS}
        assert values['vertex64']['proxy']>=values['vertex32']['proxy']
        for arm in reversed(core.ARMS):same(values[arm],core.optimize(points,positive,baseline,lo,hi,arm))
        for arm,v in values.items():
            assert v['proxy']>=v['initial_proxy'] and v['competitor_pool_rows']<=128 and v['normal_line_calls']<=32
            assert v['proposals']<=(14545 if arm=='vertex64' else 3155)
        records.append(dict(reference_rows=n,scale=scale,offset=offset,duplicates=duplicates,
            arms={a:{k:v[k] for k in ['initial_proxy','proxy','proposals','selected_bisectors','normal_line_calls']} for a,v in values.items()}))
    points=np.full((80,2),.5);positive=points[:15];lo=np.zeros(2);hi=np.ones(2);baseline=np.array([.23,.79])
    assert not len(core.bisectors(points,positive,baseline,hi-lo)['lines'])
    for a in core.ARMS:
        v=core.optimize(points,positive,baseline,lo,hi,a);np.testing.assert_array_equal(v['coordinates'],baseline)
        assert v['proxy']==15/80 and v['selected_bisectors']==0
        v=core.optimize(points[:15],positive,baseline,lo,hi,a)
        assert v['early_exact_proxy_one'] and v['proposals']==v['normal_line_calls']==0
    invalid=[lambda:core.optimize(points[:14],positive,baseline,lo,hi,'vertex32'),
        lambda:core.optimize(points,positive[:14],baseline,lo,hi,'vertex32'),
        lambda:core.optimize(points,positive,[-1.,.2],lo,hi,'vertex32'),
        lambda:core.optimize(points,positive,baseline,lo,lo,'vertex32'),
        lambda:core.optimize(points,positive,baseline,lo,hi,'unlimited')]
    for fn in invalid:
        try:fn()
        except (AssertionError,ValueError,IndexError):pass
        else:raise AssertionError('Invalid vertex fixture accepted.')
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),core=bind(core.__file__),intent=bind(INTENT),
        bound_sources=[bind(REPO/'experiments/openalex_scale48_20261024'/f) for f in
            ['spatial_branch_search_core.py','source_directed_ray_core.py','query_lines_core.py']]+
            [bind(REPO/'experiments/openalex_windows_20261024/query_geometry_core.py')],
        independent_scalar_arrangement_and_sector_probe_oracle=True,parallel_duplicate_and_owner_wall_cases=True,
        world_euclidean_bisector_identities_in_anisotropic_charts=identities,stable_nearest_pool_and_duplicate_order=True,
        scaled_translated_duplicate_and_small_population_cases=records,vertex64_contains_vertex32_proposals_monotone=True,
        full_score_and_reverse_request_replays=True,containment_and_finite_work_limits=True,
        empty_pool_and_complete_tie_plateau_baseline_retained=True,exact_proxy_one_zero_work=True,
        invalid_inputs_rejected=len(invalid),no_actual_new_vertex_coordinates_or_truth_opened=True,completed_utc=now()))
    print('R38 vertex core qualified;',identities,'world-metric identities and independent sector oracle.',flush=True)


if __name__=='__main__':run()
