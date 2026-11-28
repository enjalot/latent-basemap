"""Source-directed rank-region segments with a small diverse search beam."""
import numpy as np
from scipy.spatial import cKDTree
from .spatial_branch_search_core import checked
from .query_lines_core import line_candidates
from experiments.openalex_windows_20261024.query_geometry_core import scores,full_scores

ARMS=['site_greedy2','site_beam4','fixed16x2']
MAX_LINES=dict(site_greedy2=30,site_beam4=75,fixed16x2=32)


def unique_rows(values):
    values=np.asarray(values,np.float64)
    assert values.ndim==2 and values.shape[1]==2 and np.isfinite(values).all()
    _,first=np.unique(values,axis=0,return_index=True)
    return np.sort(first)


def select_beam(coordinates,values,lower,upper,width=4):
    coordinates=np.asarray(coordinates,np.float64);values=np.asarray(values,np.float64)
    assert values.shape==(len(coordinates),) and len(values)>0 and np.isfinite(values).all() and width>=1
    keep=unique_rows(coordinates);selected=[];available=np.ones(len(keep),bool)
    unit=(coordinates[keep]-lower)/(upper-lower);minimum=np.full(len(keep),np.inf)
    for _ in range(min(width,len(keep))):
        candidates=np.flatnonzero(available);level=values[keep[candidates]].max()
        candidates=candidates[values[keep[candidates]]==level]
        pick=int(candidates[np.argmax(minimum[candidates])]);selected.append(int(keep[pick]));available[pick]=False
        minimum=np.minimum(minimum,((unit-unit[pick])**2).sum(1))
    return np.asarray(selected,np.int64)


def segment_candidates(points,positive,origin,destination):
    direction=destination-origin
    if np.array_equal(direction,np.zeros(2)):return destination[None].copy(),0
    proposed,_=line_candidates(points,positive,origin,direction,0.,1.,k=15,limit=32)
    return np.vstack([proposed,destination]),1


def line_interval(origin,direction,lower,upper):
    lo=-np.inf;hi=np.inf
    for axis in range(2):
        if direction[axis]!=0:
            a=(lower[axis]-origin[axis])/direction[axis];b=(upper[axis]-origin[axis])/direction[axis]
            lo=max(lo,min(a,b));hi=min(hi,max(a,b))
        else:assert lower[axis]<=origin[axis]<=upper[axis]
    assert np.isfinite([lo,hi]).all() and lo<=0<=hi
    return lo,hi


def optimize(points,positive,baseline,lower,upper,arm):
    points,positive,lower,upper=checked(points,positive,lower,upper);assert arm in ARMS
    baseline=np.asarray(baseline,np.float64)
    assert baseline.shape==(2,) and np.isfinite(baseline).all() and ((baseline>=lower)&(baseline<=upper)).all()
    tree=cKDTree(points);current=baseline.copy();before=value=float(full_scores(points,current[None],positive)[0])
    lines=proposals=stages=neutral_states=0;maximum_width=1;stage_values=[];beam=current[None].copy()
    def evaluate(proposed):
        nonlocal proposals
        proposed=np.clip(proposed,lower,upper);assert np.isfinite(proposed).all()
        exact=scores(tree,points,proposed,positive);proposals+=len(proposed)
        return proposed,exact
    def accept(proposed,exact):
        nonlocal current,value
        pick=int(np.argmax(exact))
        if exact[pick]>value:current=proposed[pick].copy();value=float(exact[pick])
    for phase in range(2):
        if value==1.:break
        if arm=='site_greedy2':
            for destination in positive:
                proposed,count=segment_candidates(points,positive,current,destination);lines+=count
                proposed,exact=evaluate(proposed);accept(proposed,exact)
                if value==1.:break
        elif arm=='fixed16x2':
            for i in range(16):
                angle=np.pi*(i+.5*phase)/16;direction=np.array([np.cos(angle),np.sin(angle)])
                lo,hi=line_interval(current,direction,lower,upper)
                if hi<=lo:continue
                proposed,_=line_candidates(points,positive,current,direction,lo,hi,k=15,limit=32);lines+=1
                proposed,exact=evaluate(proposed);accept(proposed,exact)
                if value==1.:break
        else:
            pooled=[current[None].copy()];values=[np.array([value])]
            for state in beam:
                for destination in positive:
                    proposed,count=segment_candidates(points,positive,state,destination);lines+=count
                    proposed,exact=evaluate(proposed);pooled.append(proposed);values.append(exact)
                    accept(proposed,exact)
                    if value==1.:break
                if value==1.:break
            coordinates=np.concatenate(pooled);exact=np.concatenate(values)
            indices=select_beam(coordinates,exact,lower,upper,width=4);beam=coordinates[indices]
            maximum_width=max(maximum_width,len(beam))
            neutral_states+=int(np.count_nonzero((exact[indices]==value)&np.any(beam!=current,axis=1)))
        stages+=1;stage_values.append(value)
    verified=full_scores(points,np.vstack([baseline,current]),positive)
    np.testing.assert_array_equal(verified,[before,value]);assert value>=before and lines<=MAX_LINES[arm]
    assert ((current>=lower)&(current<=upper)).all() and np.all(np.diff(np.r_[before,stage_values])>=0)
    if value==before:np.testing.assert_array_equal(current,baseline)
    return dict(coordinates=current,proxy=value,initial_proxy=before,proxy_gain=value-before,line_calls=lines,
        proposals=proposals,maximum_beam_width=maximum_width,neutral_beam_states=neutral_states,
        stages_performed=stages,stage_proxies=stage_values,owner_point_line_work=int(lines*15*len(points)),
        movement=float(np.linalg.norm(current-baseline)),normalized_owner_movement=float(np.linalg.norm((current-baseline)/(upper-lower))),
        early_exact_proxy_one=value==1.,reference_rows=len(points))
