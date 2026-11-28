"""M2 calibration-frozen source/support/margin cohorts, without head outcomes."""
from pathlib import Path
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind,checked,read,write
from .owner_r4_assets_v1 import save_array
from .owner_p1_profiles_v1 import unbundle
from .architecture_truth_v1 import ordered_distances


def select(paths,active,level):
    selected=np.zeros(len(paths),np.int64);depth=np.zeros(len(paths),np.int64)
    for d in range(level):
        good=active[paths[:,d]];selected[good]=paths[good,d];depth[good]=d+1
    return selected,depth


def route_tree(values,axes,cuts,depth):
    node=np.ones(len(values),np.int64)
    for _ in range(depth):node=node*2+(values[np.arange(len(values)),axes[node]].astype(np.float64)>=cuts[node])
    return node


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);started=time.monotonic();guard=threadpool_limits(1)
    try:
        science=read(checked(spec['scientific']));books=read(spec['books_result'])['result'];source=read(spec['source_result'])['result'];cal=unbundle(read(spec['calibration_truth'])['result']['truth'])
        def array(b):return np.load(checked(b),allow_pickle=False)
        support=array(books['normalized']['train']['h']);support_distance={};nearest={}
        for role in ('calibration','query'):
            values=array(books['normalized'][role]['h']);minimum=np.full(len(values),np.inf);positions=np.full(len(values),-1,np.int64)
            for first in range(0,len(values),32):
                last=min(first+32,len(values));best=np.full(last-first,np.inf);where=np.full(last-first,-1,np.int64)
                for lower in range(0,len(support),65536):
                    upper=min(lower+65536,len(support));d=ordered_distances(values[first:last],support[lower:upper]);index=d.argmin(axis=1);new=d[np.arange(len(index)),index];replace=new<best;best[replace]=new[replace];where[replace]=lower+index[replace]
                minimum[first:last]=np.sqrt(best);positions[first:last]=where
            support_distance[role]=minimum;nearest[role]=positions
            write(out/'progress.json',dict(completed_support_roles=list(support_distance),elapsed_seconds=time.monotonic()-started))
        support_thresholds=np.quantile(support_distance['calibration'],[.25,.5,.75],method='linear');source_thresholds=np.quantile(np.sqrt(cal['cutoff']),[.25,.5,.75],method='linear')
        frozen=dict(support_thresholds=support_thresholds.tolist(),support_calibration_range=[float(support_distance['calibration'].min()),float(support_distance['calibration'].max())],source_radius_thresholds=source_thresholds.tolist(),unit='Euclidean radius from sqrt of orderedFP64 squared-L2; calibration1024 linear quartiles, equality enters upper bin; exact zeros retained.')
        selections={};margin_rules={};margins={}
        for router in ('RQ','URT'):
            active=array(books['registries'][router]['active']);selections[router]={};margins[router]={}
            for level in (1,2,3):
                selections[router][str(level)]={};margins[router][str(level)]={}
                for role in ('train','reference','calibration','query'):
                    paths=array(books['routes'][router][role]['paths']);selected,depth=select(paths,active,level);raw=array(books['routes'][router][role]['margins']);prefix=np.minimum.accumulate(raw,axis=1);margin=np.full(len(paths),np.inf);valid=depth>0;margin[valid]=prefix[np.flatnonzero(valid),depth[valid]-1]
                    selections[router][str(level)][role]=dict(prefix=save_array(out/'retained'/f'{router}-L{level}-{role}-selected.npy',selected),depth=save_array(out/'retained'/f'{router}-L{level}-{role}-depth.npy',depth))
                    margins[router][str(level)][role]=save_array(out/'retained'/f'{router}-L{level}-{role}-margin.npy',margin)
                    if role=='train':
                        panel=margin[:65536];finite=panel[np.isfinite(panel)];ordered=np.sort(panel);position=.1*(len(ordered)-1);lo=int(np.floor(position));hi=int(np.ceil(position));threshold='positive_infinity' if np.isposinf(ordered[hi]) else float(ordered[lo]+(position-lo)*(ordered[hi]-ordered[lo]))
                        margin_rules[f'{router}-L{level}']=dict(threshold=threshold,finite=len(finite),infinite=int(np.isposinf(panel).sum()),panel='First65536 ascending stableID A1M; min bisector margin along selected active prefix. Root/no-bisector +inf retained in full65536 training tenthpercentile and flagged separately; extended linear interpolation, strict below boundary.')
        h0={}
        with np.load(checked(science['H0']['arrays']),allow_pickle=False) as tree:axes=tree['axes'];cuts=tree['cuts']
        if cuts.dtype!=np.float64:raise ValueError('Original FP64 H0 thresholds required')
        for depth in (4,8):
            h0[str(depth)]={}
            for role in ('train','reference','calibration','query'):
                y=array(books['normalized'][role]['root']);labels=route_tree(y,axes,cuts,depth);h0[str(depth)][role]=save_array(out/'retained'/f'H0d{depth}-{role}.npy',labels)
        components=np.load(checked(science['source_components']),mmap_mode='r',allow_pickle=False);counts=np.bincount(np.asarray(components,np.int64));components._mmap.close()
        families=array(source['roles']['query']['families']);multiplicity=counts[families]
        arrays=dict(support_distance={k:save_array(out/'retained'/f'{k}-support-radius.npy',v) for k,v in support_distance.items()},nearest_training_position={k:save_array(out/'retained'/f'{k}-nearest-support-position.npy',v) for k,v in nearest.items()},source_family_multiplicity=save_array(out/'retained/query-source-family-multiplicity.npy',multiplicity))
        write(out/'result.json',dict(status='complete',result=dict(scientific=spec['scientific'],books=bind(spec['books_result']),calibration_truth=bind(spec['calibration_truth']),thresholds=frozen,margin_rules=margin_rules,margins=margins,selections=selections,H0=h0,arrays=arrays,scope='Source/parent/routing only; calibration thresholds frozen before candidate retrieval quality. H0 uses original cuts on canonical singleton roots, without refitting. Historical-parent numerical membership differences remain separately reportable.'),elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-started));raise


if __name__=='__main__':main(sys.argv[1])
