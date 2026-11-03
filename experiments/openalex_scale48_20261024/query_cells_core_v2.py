"""Bounded planar rank-cell proposals on frozen reference coordinates.

This samples faces of at most24 positive/reference bisectors inside an inscribed
32-gon and the existing tile. It is a proposal heuristic, not a complete order-k
Voronoi construction or a global optimum certificate. Exact scores accept moves.
"""
import numpy as np
from scipy.spatial import cKDTree
from experiments.openalex_windows_20261024.query_geometry_core import scores, full_scores


def area(polygon):
    if len(polygon)<3: return 0.
    return .5*float(np.sum(polygon[:,0]*np.roll(polygon[:,1],-1)-polygon[:,1]*np.roll(polygon[:,0],-1)))


def clip(polygon, normal, intercept):
    if len(polygon)<3: return np.empty((0,2))
    value = polygon@normal+intercept
    if (value<=0).all(): return polygon.copy()
    if (value>0).all(): return np.empty((0,2))
    points = []
    for i in range(len(polygon)):
        j = (i+1)%len(polygon); inside, other = value[i]<=0, value[j]<=0
        if inside: points.append(polygon[i])
        if inside != other:
            fraction = value[i]/(value[i]-value[j])
            assert 0<=fraction<=1
            points.append(polygon[i]+fraction*(polygon[j]-polygon[i]))
    unique = []
    for point in points:
        if not unique or not np.array_equal(point,unique[-1]): unique.append(point)
    if len(unique)>1 and np.array_equal(unique[0],unique[-1]): unique.pop()
    return np.asarray(unique,np.float64).reshape(-1,2)


def face_proposals(normals, intercepts, lower, upper, sides=32):
    lower,upper = np.asarray(lower,np.float64),np.asarray(upper,np.float64)
    angles = 2*np.pi*np.arange(sides)/sides
    polygon = np.column_stack((np.cos(angles),np.sin(angles)))*(1-1e-10)
    for axis in range(2):
        normal = np.eye(2)[axis]
        polygon = clip(polygon,normal,-upper[axis])
        polygon = clip(polygon,-normal,lower[axis])
    original_area = area(polygon)
    if original_area<=1e-14: return np.empty((0,2)),dict(initial_area=original_area,final_area=0.,faces=0)
    faces = [polygon]
    for normal,intercept in zip(normals,intercepts):
        result = []
        for poly in faces:
            values = poly@normal+intercept
            if values.min()<0 and values.max()>0:
                result.extend([clip(poly,normal,intercept),clip(poly,-normal,-intercept)])
            else: result.append(poly)
        faces = [poly for poly in result if area(poly)>1e-14]
    final_area = sum(area(poly) for poly in faces)
    assert abs(final_area-original_area)<=1e-10
    assert len(faces)<=1+len(normals)*(len(normals)+1)//2
    centers = np.asarray([poly.mean(0) for poly in faces])
    assert np.isfinite(centers).all() and (np.linalg.norm(centers,axis=1)<=1+1e-12).all()
    assert ((centers>=lower-1e-12)&(centers<=upper+1e-12)).all()
    return centers,dict(initial_area=original_area,final_area=final_area,faces=len(faces))


def active_bisectors(points, positive, initial, limit=24):
    norm = np.sum(points*points,axis=1); normals = []; intercepts = []; keys = []; relevant = 0
    for i,p in enumerate(positive):
        normal = 2*(points-p); intercept = float(np.sum(p*p))-norm; length = np.linalg.norm(normal,axis=1)
        # Strict-rank lower/upper bounds over the unit disk. Constant duplicate
        # ties are left to the exact acceptance scorer.
        guaranteed = int((intercept-length>0).sum()); possible = int((intercept+length>0).sum())
        permanent = int(((length==0)&(intercept==0)).sum())
        assert permanent>=1
        if guaranteed>=15 or possible+permanent<=15: continue
        relevant += 1
        crossing = np.flatnonzero((length>0)&(abs(intercept)<=length))
        for j in crossing:
            a, b = normal[j]/length[j], float(intercept[j]/length[j])
            if a[0]<0 or (a[0]==0 and a[1]<0): a,b=-a,-b
            normals.append(a); intercepts.append(b); keys.append((abs(float(a@initial+b)),i,int(j)))
    count = len(normals)
    if not count: return np.empty((0,2)),np.empty(0),dict(crossing_bisectors=0,unique_bisectors=0,selected_bisectors=0,relevant_positives=relevant)
    normals = np.asarray(normals); intercepts = np.asarray(intercepts)
    _, first = np.unique(np.column_stack((normals,intercepts)),axis=0,return_index=True)
    ordered = sorted(first,key=lambda j:keys[j]); selected = ordered[:limit]
    return normals[selected],intercepts[selected],dict(crossing_bisectors=count,unique_bisectors=len(first),selected_bisectors=len(selected),relevant_positives=relevant)


def improve(points,positive,initial,center,radius,lower,upper,validate_all=False):
    points = np.asarray(points,np.float64); positive = np.asarray(positive,np.float64)
    initial = np.asarray(initial,np.float64); center = np.asarray(center,np.float64)
    lower,upper = np.asarray(lower,np.float64),np.asarray(upper,np.float64)
    assert points.ndim==2 and points.shape[1]==2 and positive.shape==(15,2) and len(points)>=15
    assert np.isfinite(points).all() and np.isfinite(positive).all() and radius>=0
    assert (initial>=lower).all() and (initial<=upper).all()
    assert np.linalg.norm(initial-center)<=radius+1e-9
    if radius==0:
        before = float(full_scores(points,initial[None],positive)[0])
        return initial.copy(),before,before,dict(candidates=1,selected_bisectors=0,faces=0,zero_radius=True)
    local = (points-center)/radius; p = (positive-center)/radius; start = (initial-center)/radius
    normals,intercepts,detail = active_bisectors(local,p,start)
    candidates,faces = face_proposals(normals,intercepts,(lower-center)/radius,(upper-center)/radius)
    candidate = center+radius*candidates
    if len(candidate): candidate = np.clip(candidate,lower,np.nextafter(upper,lower))
    candidate = np.vstack([initial,candidate])
    assert np.isfinite(candidate).all() and ((candidate>=lower)&(candidate<=upper)).all()
    assert (np.linalg.norm(candidate-center,axis=1)<=radius+1e-9).all()
    tree = cKDTree(points); values = scores(tree,points,candidate,positive)
    if validate_all: np.testing.assert_array_equal(values,full_scores(points,candidate,positive))
    distance = np.sum((candidate-initial)**2,axis=1)
    selected = int(np.lexsort((np.arange(len(values)),distance,-values))[0])
    before,value = float(values[0]),float(values[selected]); assert value>=before
    if value==before: selected=0
    result = candidate[selected].copy()
    np.testing.assert_array_equal(full_scores(points,np.vstack([initial,result]),positive),[before,value])
    return result,value,before,dict(detail,**faces,candidates=len(candidate),selected_candidate=selected,
        fraction_of_disk_covered=faces['initial_area']/np.pi)


def qualify():
    from .common import ROOT,Path,bind,immutable,now
    rng = np.random.default_rng(111025); tests = []
    # Analytic convex clipping and parallel/coincident/tangent line fixtures.
    square = np.array([[-1.,-1.],[1.,-1.],[1.,1.],[-1.,1.]])
    half = clip(square,np.array([1.,0.]),0.); assert area(half)==2.
    assert area(clip(square,np.array([1.,0.]),-1.))==4.
    assert area(clip(square,np.array([1.,0.]),2.))==0.
    for normals,intercepts in [(np.array([[1.,0.],[1.,0.],[1.,0.],[0.,1.]]),np.array([0.,0.,-.5,0.])),
                              (np.eye(2),np.array([-1.,-1.]))]:
        centers,detail = face_proposals(normals,intercepts,[-2.,-2.],[2.,2.])
        assert abs(detail['final_area']-detail['initial_area'])<1e-12
    for case in range(18):
        points = rng.normal(size=(64+case,2)); initial = rng.normal(size=2)*.05; center = np.zeros(2)
        if case%3==0: points[:35]=points[0]
        if case%5==0: points[:,1]=0
        positive = points[rng.choice(len(points),15,replace=False)]
        radius = 1.; lower=np.array([-.7,-.9]); upper=np.array([.8,.6])
        result,value,before,detail = improve(points,positive,initial,center,radius,lower,upper,validate_all=True)
        again = improve(points,positive,initial.copy(),center.copy(),radius,lower.copy(),upper.copy(),validate_all=True)
        np.testing.assert_array_equal(result,again[0]); assert value==again[1] and detail==again[3]
        assert value>=before and detail['candidates']<=302
        # Active affine equations agree independently with squared distances.
        for q in rng.normal(size=(5,2)):
            for p in positive[:2]:
                direct = np.sum((p-q)**2)-np.sum((points-q)**2,axis=1)
                affine = np.sum(p*p)-np.sum(points*points,axis=1)+2*(points-p)@q
                np.testing.assert_allclose(direct,affine,rtol=0,atol=2e-14)
        tests.append(dict(case=case,duplicate_fixture=case%3==0,collinear_fixture=case%5==0,
            before=before,after=value,candidates=detail['candidates'],faces=detail['faces'],all_candidate_scores_replayed=True))
    collapsed=np.zeros((60,2)); result,value,before,detail=improve(collapsed,collapsed[:15],np.zeros(2),np.zeros(2),1.,[-1,-1],[1,1],True)
    assert value==before==.25;np.testing.assert_array_equal(result,[0,0])
    zero=improve(collapsed,collapsed[:15],np.zeros(2),np.zeros(2),0.,[-1,-1],[1,1],True)
    assert zero[1]==zero[2]==.25 and zero[3]['zero_radius']
    immutable(ROOT/'reports/query-cells-qualification-v2.json',dict(status='passed',core=bind(Path(__file__)),
        scorer=bind(Path(__file__).parents[1]/'openalex_windows_20261024/query_geometry_core.py'),
        fixtures=tests,analytic_polygon_clips_passed=True,coincident_parallel_tangent_lines_passed=True,
        collapsed_fractional_ties_and_zero_radius_passed=True,request_replay_bitwise=True,
        scope='Bounded feasible proposal generation, conserved arrangement area, exact all-candidate scorer replay, duplicate ties and monotone acceptance. No exhaustive planar optimum claim.',
        no_research_data_opened=True,completed_utc=now()))
    print('Planar rank-cell proposal core qualified on18 random/duplicate/collinear fixtures')


if __name__=='__main__': qualify()
