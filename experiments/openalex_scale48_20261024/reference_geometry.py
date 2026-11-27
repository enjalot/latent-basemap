"""Independent hard-neighbor query extension; reference coordinates never change."""
from .common import *
from .reference_queries import context
from experiments.openalex_windows_20261024.query_geometry_core import proposals,scores,full_scores
from experiments.openalex_windows_20261024.scale_geometry import Rectangles
import numpy as np
from scipy.spatial import cKDTree
import time
import sys


def run(name):
    start=time.monotonic();rp,reg,fp,fit,p,world,anchors=context(name)
    qualification_path=WINDOW/'reports/round62-geometry-qualification-v1.json';qualification=read(qualification_path)
    assert qualification['status']=='passed' and qualification['core']==bind(REPO/'experiments/openalex_windows_20261024/query_geometry_core.py')
    prep_path=ROOT/'data/reference-only-queries'/name/'complete.json';prep=read(prep_path);assert prep['fit']==bind(fp)
    for b in prep['arrays'].values():assert bind(b['path'])==b
    arrays={k:np.load(v['path']) for k,v in prep['arrays'].items()}
    def placed(method):
        receipt=read(ROOT/'placements'/name/method/'dev_queries.00000000-4096.json')
        assert receipt['fit']==bind(fp) and receipt['bitwise_independent_requests'];b=receipt['coordinates'];assert bind(b['path'])==b
        return np.load(b['path']),b
    initial,initial_binding=placed('micro_source10');optimized,optimized_binding=placed('queryfermi_source10')
    n=fit['reference_count'];owner=np.load(p['owner']['path']);qowner=owner[n:];owner=owner[:n]
    order=np.argsort(owner,kind='stable');counts=np.bincount(owner);begin=np.r_[0,np.cumsum(counts)[:-1]]
    result=np.empty_like(optimized);before=np.empty(4096);after=np.empty(4096);chosen=np.empty(4096,np.int32);witness=[0,2048,4095]
    def evaluate(row,points,tree,full=False):
        positive=np.asarray(world[anchors[row]]);positions=proposals(positive,initial[row],optimized[row],arrays['lower'][row],arrays['upper'][row],arrays['scale'][row])
        values=scores(tree,points,positions,positive)
        if full:np.testing.assert_array_equal(values,full_scores(points,positions,positive))
        pick=int(np.argmax(values));check=full_scores(points,positions[[0,pick]],positive)
        np.testing.assert_array_equal(check,values[[0,pick]]);assert check[1]>=check[0]
        return positions[pick],check,pick
    for cell in np.unique(qowner):
        rows=order[begin[cell]:begin[cell]+counts[cell]];points=np.asarray(world[rows]);tree=cKDTree(points)
        for row in np.flatnonzero(qowner==cell):
            result[row],v,chosen[row]=evaluate(row,points,tree,row in witness);before[row],after[row]=v
    for row in witness[::-1]:
        cell=qowner[row];rows=order[begin[cell]:begin[cell]+counts[cell]];points=np.asarray(world[rows]);v,score,pick=evaluate(row,points,cKDTree(points))
        np.testing.assert_array_equal(v,result[row]);assert pick==chosen[row]
    assert (np.linalg.norm(result-initial,axis=1)<=arrays['scale']+1e-10).all()
    audit=Rectangles(p).audit(initial,result);assert audit['finite'] and audit['ownership_violations']==audit['outside_original_bounds']==0
    method='querygeometry_source15_r1';assert method in reg['query_methods'];out=ROOT/'placements'/name/method;out.mkdir(parents=True);path=out/'dev_queries.00000000-4096.npy';np.save(path,result)
    for key,value in [('source_before',before),('source_after',after),('selected_candidate',chosen)]:np.save(out/f'{key}.npy',value)
    write(path.with_suffix('.json'),dict(status='complete',fit=bind(fp),coordinates=bind(path),method=method,query_interactions=False,all_evaluated_queries_fitted=False,
        bitwise_independent_requests=True,independent_request_witnesses=witness,all_candidates_dense_score_witnesses=witness,selected_and_baseline_dense_replay_all_queries=True,
        shared_model_parameters_fitted=False,reference_coordinates_unchanged=True,containment=audit,initial=initial_binding,optimized=optimized_binding,
        candidate_count=577,source_proxy_before=float(before.mean()),source_proxy_after=float(after.mean()),improved_queries=int((after>before).sum()),
        selected_candidate_histogram=np.bincount(chosen,minlength=577).tolist(),source_statistics={k:bind(out/f'{k}.npy') for k in ['source_before','source_after','selected_candidate']},
        preparation=bind(prep_path),qualification=bind(qualification_path),source=bind(Path(__file__)),core=bind(REPO/'experiments/openalex_windows_20261024/query_geometry_core.py'),
        registration=bind(rp),elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('QUERY GEOMETRY COMPLETE',float(before.mean()),float(after.mean()),int((after>before).sum()),time.monotonic()-start,flush=True)

if __name__=='__main__':run(*sys.argv[1:])
