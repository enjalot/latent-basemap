"""The unchanged 2D race, with registered dimensional line directions in 3D."""
from experiments.openalex_scale48_20261024 import query_racing_core as old
from experiments.openalex_scale48_20261024 import query_voxel_search_core as nd
from scipy.spatial import cKDTree
import ast
import hashlib
import inspect
import numpy as np
import types


def sweep(points,positive,initial,center,radius,lower,upper,phase,tree=None):
    assert points.shape[1]==3 and phase in [0,1]
    tree=cKDTree(points) if tree is None else tree
    current=np.asarray(initial,np.float64).copy()
    value=float(nd.scores(tree,points,current[None],positive)[0]);before=value;total=0
    for direction in nd.directions(phase):
        lo,hi=nd.limits(current,direction,center,radius,lower,upper)
        if hi-lo<=1e-12*max(radius,1e-12):continue
        proposed,_=old.line_candidates(points,positive,current,direction,lo,hi)
        proposed=np.clip(proposed,lower,upper)
        exact=nd.scores(tree,points,proposed,positive);total+=len(proposed)
        pick=int(np.argmax(exact))
        if exact[pick]>value:current=proposed[pick].copy();value=float(exact[pick])
    verified=nd.full_scores(points,np.vstack([initial,current]),positive)
    np.testing.assert_array_equal(verified,[before,value]);assert value>=before
    assert ((current>=lower)&(current<=upper)).all()
    assert np.linalg.norm(current-center)<=radius+1e-9
    return current,value,total


def build():
    original=inspect.getsource(old.optimize)
    before="positive.shape==(15,2) and points.ndim==2 and points.shape[1]==2"
    assert original.count(before)==1
    changed=original.replace(before,"positive.shape==(15,3) and points.ndim==2 and points.shape[1]==3")
    choose=types.FunctionType(old.choose.__code__,dict(old.__dict__,full_scores=nd.full_scores))
    env=dict(old.__dict__,sweep=sweep,farthest_first=nd.farthest_first,
        full_scores=nd.full_scores,choose=choose)
    exec(compile(ast.parse(changed),__file__,'exec'),env)
    return env['optimize'],dict(original_function_sha256=hashlib.sha256(original.encode()).hexdigest(),
        adapted_function_sha256=hashlib.sha256(changed.encode()).hexdigest(),
        changes='3D shape admission and bound3D sweep, full_scores, farthest_first, choose globals. Survivor selection, proposals, restart count, winner/tie policy and race orchestration are unchanged.')


THREE_DIMENSIONAL,ADAPTATION=build()


def optimize(points,positive,baseline,radius,lower,upper,arm='halving8to4'):
    dimension=np.asarray(points).shape[1];assert dimension in [2,3]
    routine=old.optimize if dimension==2 else THREE_DIMENSIONAL
    return routine(points,positive,baseline,radius,lower,upper,arm)
