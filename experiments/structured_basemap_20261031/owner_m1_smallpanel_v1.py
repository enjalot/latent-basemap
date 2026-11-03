"""M1 descriptive within-panel ranks; never substitutes for full-reference quality."""
from pathlib import Path
import sys,time,traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind,checked,read,write
from .owner_m1_cohorts_v1 import array
from .architecture_truth_v1 import ordered_distances
from .owner_r4_truth_v1 import bundle


def ranks(distance,ids):
    n=len(ids);order=np.empty((n,n-1),np.int32);rank=np.zeros((n,n),np.int32);ties=np.zeros(n,np.int64)
    for q in range(n):
        positions=np.r_[np.arange(q),np.arange(q+1,n)];row=positions[np.lexsort((ids[positions],distance[q,positions]))];order[q]=row;rank[q,row]=np.arange(1,n);ties[q]=int(np.count_nonzero(np.diff(np.sort(distance[q,positions]))==0))
    return order,rank,ties

def metrics(source,map_distance,ids):
    n=len(ids)
    if n<=1:return {str(k):dict(rows=n,k=k,source_tied_adjacent_pairs=0,map_tied_adjacent_pairs=0,trust_continuity_supported=False,rnx_supported=False,Q_NX=None,R_NX=None,trustworthiness=None,continuity=None) for k in (5,15)}
    so,sr,st=ranks(source,ids);mo,mr,mt=ranks(map_distance,ids);result={}
    for k in (5,15):
        record=dict(rows=n,k=k,source_tied_adjacent_pairs=int(st.sum()),map_tied_adjacent_pairs=int(mt.sum()),trust_continuity_supported=n>2*k+1,rnx_supported=n>k+1)
        if n<=k:record.update(Q_NX=None,R_NX=None,trustworthiness=None,continuity=None);result[str(k)]=record;continue
        overlap=np.array([len(np.intersect1d(so[q,:k],mo[q,:k]))/k for q in range(n)]);qnx=float(overlap.mean());record.update(Q_NX=qnx,R_NX=((n-1)*qnx-k)/(n-1-k) if n>k+1 else None)
        if n>2*k+1:
            penalties_t=[];penalties_c=[]
            for q in range(n):
                bad=np.setdiff1d(mo[q,:k],so[q,:k]);missing=np.setdiff1d(so[q,:k],mo[q,:k]);penalties_t.append(int(np.sum(sr[q,bad]-k)));penalties_c.append(int(np.sum(mr[q,missing]-k)))
            denominator=n*k*(2*n-3*k-1);record.update(trustworthiness=1-2*sum(penalties_t)/denominator,continuity=1-2*sum(penalties_c)/denominator)
        else:record.update(trustworthiness=None,continuity=None)
        result[str(k)]=record
    return result

def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);start=time.monotonic();guard=threadpool_limits(1)
    try:
        source=read(spec['evaluation_source_result'])['result'];projection=read(spec['evaluation_projection_result'])['result'];heads=read(spec['head_result'])['result'];ids=array(source['roles']['dev']['ids'])[:1024];families=array(source['roles']['dev']['families'])[:1024]
        if len(np.unique(families))!=1024:raise ValueError('Original1024distinctfamily panel required')
        x=array(source['roles']['dev']['canonical_parent'])[:1024];source_distance=ordered_distances(x,x);roles=projection['roles']['dev'];charts=array(roles['charts'])[:1024];records={}
        for update in (80776,161551):
            for arm in ('E32-scale','E32-radial','E16xH16'):
                data=roles['half_projection' if update==80776 else 'projection'];y=array(data[arm]['root'])[:1024];distance=ordered_distances(y,y);records[f'root-{arm}-u{update}']=dict(all=metrics(source_distance,distance,ids),scope='Original1024 dev within-panel, selfexcluded; fullsource/distanceID tieordering onlyfor these integer-rank diagnostics.')
        for head in ('E_scale','E_radial','H_log','H_tangent'):
            y=array(heads['displayed']['dev'][head]['display'])[:1024];by_chart={}
            for chart in range(16):
                pos=np.flatnonzero(charts==chart);distance=ordered_distances(y[pos],y[pos]);by_chart[str(chart)]=metrics(source_distance[np.ix_(pos,pos)],distance,ids[pos])
            records['chart-'+head]=dict(charts=by_chart,scope='Within each commonEchart only; no crosschart distances. Unsupported n<=2k+1 cells retained, not interpreted as bad geometry.')
        p=out/'retained/source-panel.json';write(p,bundle(p.with_suffix('.npz'),dict(ids=ids,source_distance_squared=source_distance,charts=charts)));write(out/'result.json',dict(status='complete',result=dict(records=records,source_panel=bind(p),scientific=spec['scientific'],scope='Sixglobalcheckpoint andfourfinalhead descriptiveRNX/trustworthiness/continuity; original1024families only. No fullreference/promotion claim.'),elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-start));raise
if __name__=='__main__':main(sys.argv[1])
