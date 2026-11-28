"""Dimension-aware exact query proxies and bounded Fibonacci line directions.

Two-dimensional line searches retain the original core. Three-dimensional
searches use eight deterministic hemisphere directions per sweep. Each line
is bidirectional, clipped to the same trust ball and immutable owner box.
"""
import numpy as np
from scipy.spatial import cKDTree
from . import query_lines_core as lines
from . import query_multistart_core as starts
from . import query_multistart_core_v2 as corrected
from .queue_phase_v11 import injected


def distance(points, positions):
    points = np.asarray(points, np.float64); positions = np.asarray(positions, np.float64)
    assert points.ndim == positions.ndim == 2 and points.shape[1] == positions.shape[1] in [2,3]
    delta = positions[:,None,0]-points[None,:,0]; result = delta*delta
    for axis in range(1, points.shape[1]):
        delta = positions[:,None,axis]-points[None,:,axis]; result += delta*delta
    return result


def full_scores(points, positions, positive, k=15):
    d = distance(points, positions); cutoff = np.partition(d,k-1,axis=1)[:,k-1]
    strict = (d<cutoff[:,None]).sum(axis=1); ties = (d==cutoff[:,None]).sum(axis=1)
    pd = distance(positive, positions)
    return ((pd<cutoff[:,None]).sum(axis=1)+(pd==cutoff[:,None]).sum(axis=1)*(k-strict)/ties)/k


def scores(tree, points, positions, positive, k=15):
    points = np.asarray(points,np.float64); positions = np.asarray(positions,np.float64)
    positive = np.asarray(positive,np.float64)
    width = min(max(32,2*k),len(points)); _,ix = tree.query(positions,k=width,workers=1)
    x = points[ix]; delta = positions[:,None,0]-x[:,:,0]; d = delta*delta
    for axis in range(1, points.shape[1]):
        delta = positions[:,None,axis]-x[:,:,axis]; d += delta*delta
    cutoff = np.partition(d,k-1,axis=1)[:,k-1]
    strict = (d<cutoff[:,None]).sum(axis=1); ties = (d==cutoff[:,None]).sum(axis=1)
    extended = np.flatnonzero((d<=cutoff[:,None]).all(axis=1))
    for row in extended:
        rad = np.nextafter(np.sqrt(cutoff[row]),np.inf)*(1+1e-12)+1e-14
        neighbors = tree.query_ball_point(positions[row],rad)
        exact = distance(points[np.asarray(neighbors,dtype=np.int64)],positions[row:row+1])[0]
        strict[row] = (exact<cutoff[row]).sum(); ties[row] = (exact==cutoff[row]).sum()
    assert (strict<k).all() and (strict+ties>=k).all()
    pd = distance(positive, positions)
    credit = (pd<cutoff[:,None]).sum(axis=1)+(pd==cutoff[:,None]).sum(axis=1)*(k-strict)/ties
    return credit/k


def directions(sweep, count=8):
    assert sweep in [0,1] and count == 8
    i = np.arange(count,dtype=np.float64)
    z = (i+.5)/count
    angle = np.pi*(3-np.sqrt(5))*(i+.5*sweep)
    radius = np.sqrt(1-z*z)
    result = np.c_[radius*np.cos(angle),radius*np.sin(angle),z]
    # Unit-length normalization makes the original trust-ball formula valid.
    result /= np.linalg.norm(result,axis=1)[:,None]
    return result


def limits(origin, direction, center, radius, lower, upper):
    off = origin-center; b = float(off@direction)
    disc = b*b+radius*radius-float(off@off)
    assert disc >= -1e-9*max(radius*radius,1.)
    root = np.sqrt(max(disc,0)); lo,hi = -b-root,-b+root
    for axis in range(len(origin)):
        if direction[axis] != 0:
            a = (lower[axis]-origin[axis])/direction[axis]
            b = (upper[axis]-origin[axis])/direction[axis]
            lo = max(lo,min(a,b)); hi = min(hi,max(a,b))
        else: assert lower[axis] <= origin[axis] <= upper[axis]
    return lo,hi


def improve(points, positive, initial, center, radius, lower, upper, sweeps=2, directions=8):
    dimension = np.asarray(points).shape[1]; assert dimension in [2,3]
    assert sweeps in [1,2] and directions == 8
    if dimension == 2:
        return lines.improve(points,positive,initial,center,radius,lower,upper,sweeps,directions)
    tree = cKDTree(points); current = np.asarray(initial,np.float64).copy()
    value = float(scores(tree,points,current[None],positive)[0]); initial_value = value
    stages = []; values = []; total = 0
    for sweep in range(sweeps):
        for direction in globals()['directions'](sweep,directions):
            lo,hi = limits(current,direction,center,radius,lower,upper)
            if hi-lo <= 1e-12*max(radius,1e-12): continue
            proposed,_ = lines.line_candidates(points,positive,current,direction,lo,hi)
            proposed = np.clip(proposed,lower,upper)
            exact = scores(tree,points,proposed,positive); total += len(proposed)
            pick = int(np.argmax(exact))
            if exact[pick] > value:
                current = proposed[pick].copy(); value = float(exact[pick])
        stages.append(current.copy()); values.append(value)
    verified = full_scores(points,np.vstack([initial,*stages]),positive)
    np.testing.assert_array_equal(verified,np.r_[initial_value,values])
    assert (np.diff(verified)>=0).all()
    assert np.all((np.asarray(stages)>=lower)&(np.asarray(stages)<=upper))
    assert (np.linalg.norm(np.asarray(stages)-center,axis=1)<=radius+1e-9).all()
    return np.asarray(stages),np.asarray(values),total


def farthest_first(positive, limit=4):
    points = np.asarray(positive,np.float64)
    assert points.shape[0] == 15 and points.shape[1] in [2,3]
    assert np.isfinite(points).all() and 1 <= limit <= 15
    selected = [0]; nearest = np.square(points-points[0]).sum(axis=1)
    while len(selected)<limit:
        index = int(np.argmax(nearest))
        if nearest[index] == 0: break
        selected.append(index)
        nearest = np.minimum(nearest,np.square(points-points[index]).sum(axis=1))
    assert len(set(selected)) == len(selected)
    return np.asarray(selected,np.int32)


OPTIMIZE = injected(corrected.OPTIMIZE, improve=improve, full_scores=full_scores, farthest_first=farthest_first)


def optimize(*args):
    return OPTIMIZE(*args)
