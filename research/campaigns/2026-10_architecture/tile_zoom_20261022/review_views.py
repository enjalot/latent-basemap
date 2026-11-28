"""Full-population scalar replay of restricted-view eligibility and recall."""
import sys
import numpy as np
from .common import *
from .project import coordinates,parent_path
from .score import panel_coordinates,load_ids
from .tiles import numpy_owner
from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel

def run(key,dataset,panel,level):
    z=int(level);vp=ROOT/'views'/key/f'z{z}'/panel/'summary.json';view=read(vp)
    assert view['status']=='complete';fit=read(view['fit']['path']);parent=read(view['parent']['path'])
    assert bind(view['fit']['path'])==view['fit'] and bind(view['parent']['path'])==view['parent']
    selection=np.load(view['panels']['own_tile']['arrays']['query_selection']['path'])
    q=coordinates(fit,'dev_queries',z)[selection];refs,ri=panel_coordinates(fit,dataset,panel,z)
    bq=coordinates(parent,'dev_queries')[selection];br,_=panel_coordinates(parent,dataset,panel,0)
    qo=numpy_owner(bq,view['grid'],z);ro=numpy_owner(br,view['grid'],z)
    metadata,truth=_load_truth_panel(ROOT/'truth'/dataset/panel)
    order=np.argsort(ri,kind='stable');sortedids=ri[order];witnesses=[]
    chosen=np.linspace(0,len(selection)-1,4,dtype=int)
    for label,p in view['panels'].items():
        a={name:np.load(rec['path'],allow_pickle=False) for name,rec in p['arrays'].items()}
        for rec in p['arrays'].values():assert bind(rec['path'])==rec
        np.testing.assert_allclose(a['recall']+a['eligible_truth_missed']+a['excluded_truth'][:,None],1,atol=1e-12,rtol=0)
        for j in chosen:
            eligible=np.all(np.abs(ro-qo[j])<=p['radius'],axis=1)
            assert eligible.sum()==a['eligible_reference_count'][j]
            ix=selection[j];lo,hi=truth['offsets'][ix:ix+2];positions=order[np.searchsorted(sortedids,truth['ids'][lo:hi])]
            weights=truth['weights'][lo:hi];keep=eligible[positions]
            np.testing.assert_allclose(weights[keep].sum()/15,a['coverage'][j],atol=1e-12,rtol=0)
            distance=np.zeros(len(ri),np.float64)
            for axis in range(q.shape[1]):distance+=(np.asarray(refs[:,axis],np.float64)-float(q[j,axis]))**2
            selected_distance=distance[eligible];recall=np.zeros(6)
            for pos,w in zip(positions[keep],weights[keep]):
                strict=int((selected_distance<distance[pos]).sum());tie=int((selected_distance==distance[pos]).sum());assert tie>0
                recall+=w*np.minimum(1,np.maximum(0,(a['actual_budget'][j]-strict)/tie))/15
            np.testing.assert_allclose(recall,a['recall'][j],atol=1e-12,rtol=0)
            witnesses.append(dict(view=label,query=int(ix),eligible_count=int(eligible.sum()),full_population_scalar_passed=True))
    out=vp.with_name('review.json');assert not out.exists()
    write(out,dict(status='passed',view=bind(vp),witnesses=witnesses,all_array_hashes_checked=True,
        all_query_coverage_loss_decompositions_replayed=True,completed_utc=now()))
    print('view scalar review passed',key,panel,z)

if __name__=='__main__':run(*sys.argv[1:])
