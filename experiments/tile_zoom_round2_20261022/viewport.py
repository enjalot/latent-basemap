"""Own-leaf and touching-leaf retrieval with unchanged full-population truth."""
from .common import *
from .project import coordinates,parent_path
from .score import load_ids,panel_coordinates,select_truth
from .geometry import Geometry
from .tiles import grid_from_training
from experiments.benchmark_20261019 import metrics,map_rank_tree
from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
import numpy as np
import sys
import time


def geometry(fit,parent,level,geometry_key=None):
    grid=fit.get('grid') or grid_from_training(coordinates(parent,'train_2m'))
    if level==6:
        f=read(ROOT/'fits'/geometry_key/'fit_receipt.json') if geometry_key else fit
        gp=f['geometry'];assert bind(gp['path'])==gp;g=read(gp['path'])
        return Geometry(grid,6,g['tree']),gp
    return Geometry(grid,level),None


def bounds_integer(owners):
    scale=2**(6-owners[:,0]);lo=owners[:,1:]*scale[:,None]
    return lo,lo+scale[:,None]


def run(key,dataset,panel,level,geometry_key=None):
    start=time.monotonic();level=int(level);fp=ROOT/'fits'/key/'fit_receipt.json';fit=read(fp)
    score_level=0 if 'coordinates' in fit['inference_roles']['dev_queries'] else level
    sp=ROOT/'scores'/key/f'z{score_level}'/panel/'summary.json';original=read(sp)
    selected=np.load(original['query_selection']['path']);n=fit['binding']['train_rows'];d=fit['binding']['dimension']
    pp=parent_path(dataset,n,d);parent=read(pp);geo,gp=geometry(fit,parent,level,geometry_key)
    q=coordinates(fit,'dev_queries',score_level)[selected];qi=load_ids(dataset,'dev_queries')[selected]
    refs,ri=panel_coordinates(fit,dataset,panel,score_level)
    baseq=coordinates(parent,'dev_queries')[selected];baser,_=panel_coordinates(parent,dataset,panel,0)
    qo,_,_=geo.route(baseq);ro,_,_=geo.route(baser);rlo,rhi=bounds_integer(ro)
    cells=np.unique(qo,axis=0);metadata,arrays=_load_truth_panel((ROOT/'truth'/dataset/panel).resolve());panels={}
    for label in ('own_tile','neighbor_tiles'):
        rec=np.zeros((len(q),6));coverage=np.zeros(len(q));eligible=np.zeros(len(q),np.int64);actual=np.zeros((len(q),6),np.int64)
        for cell in cells:
            group=np.flatnonzero(np.all(qo==cell,axis=1))
            if label=='own_tile':mask=np.all(ro==cell,axis=1)
            else:
                clo,chi=bounds_integer(cell[None]);mask=np.all((rlo<=chi)&(rhi>=clo),axis=1)
            truth=select_truth(metadata,arrays,selected[group],qi[group])
            ranks=map_rank_tree.exact_map_rank_tree(q[group],refs,qi[group],ri,truth,eligible_ref_mask=mask)
            value=metrics.score_exact(q[group],refs,qi[group],ri,truth,budgets=metrics.PRIMARY_BUDGETS,
                scaled_fractions=metrics.SCALED_FRACTIONS,rank_result=ranks,eligible_ref_mask=mask)
            rec[group]=value['recall'];coverage[group]=value['coverage'];eligible[group]=value['eligible_reference_count'];actual[group]=value['actual_budget']
        out=ROOT/'views'/key/f'z{level}'/panel/label;assert not out.exists();out.mkdir(parents=True)
        records={}
        for name,value in dict(recall=rec,coverage=coverage,eligible_reference_count=eligible,actual_budget=actual,
            excluded_truth=1-coverage,eligible_truth_missed=coverage[:,None]-rec,query_selection=selected).items():
            p=out/f'{name}.npy';np.save(p,value,allow_pickle=False);records[name]=bind(p)
        panels[label]=dict(arrays=records,mean_recall=rec.mean(0).tolist(),mean_coverage=float(coverage.mean()),
            coverage_quantiles=np.quantile(coverage,[0,.05,.5,.95,1]).tolist(),mean_eligible_count=float(eligible.mean()),
            mean_excluded_truth=float((1-coverage).mean()),mean_eligible_truth_missed=(coverage[:,None]-rec).mean(0).tolist(),
            conditional_recall_mass_weighted=(rec.sum(0)/coverage.sum()).tolist() if coverage.sum() else None)
    write(ROOT/'views'/key/f'z{level}'/panel/'summary.json',dict(status='complete',fit=bind(fp),parent=bind(pp),
        geometry=gp,grid=geo.grid,level=level,score_level=score_level,global_score=bind(sp),panels=panels,
        neighboring_leaf_policy='all occupied leaves whose closed bounding boxes touch the query owner, including corners',
        neighborhood_integer_lattice_depth=6,owner_from='frozen overview',source_truth_unchanged=True,
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('Viewport complete',key,panel,level,flush=True)


def review(key,dataset,panel,level):
    level=int(level);vp=ROOT/'views'/key/f'z{level}'/panel/'summary.json';view=read(vp)
    fit=read(view['fit']['path']);parent=read(view['parent']['path']);z=view['score_level'];grid=view['grid']
    selected=np.load(view['panels']['own_tile']['arrays']['query_selection']['path'])
    q=coordinates(fit,'dev_queries',z)[selected];refs,ri=panel_coordinates(fit,dataset,panel,z)
    baseq=coordinates(parent,'dev_queries')[selected];baser,_=panel_coordinates(parent,dataset,panel,0)
    # Independent traversal and physical cell bounds, separate from integer lattice eligibility.
    splits=set()
    if view['geometry']:
        tree=read(view['geometry']['path'])['tree'];splits={(x['level'],*x['cell']) for x in tree['splits']}
    def routing(base):
        n=len(base);levels=np.full(n,3 if view['geometry'] else level,np.int64);cells=np.zeros((n,base.shape[1]),np.int64)
        for depth in range(int(levels.min()),7):
            take=np.flatnonzero(levels==depth)
            if not len(take):continue
            width=grid['root_width']/2**depth;offset=np.asarray(grid['origin'])/width
            cell=np.floor(base[take].astype(np.float64)/width).astype(np.int64)-offset.astype(np.int64);cells[take]=cell
            if depth<6 and splits:
                advance=np.array([(depth,*c) in splits for c in cell]);levels[take[advance]]=depth+1
        width=grid['root_width']/np.exp2(levels.astype(np.float64));lo=np.asarray(grid['origin'])+cells*width[:,None]
        return np.column_stack((levels,cells)),lo,lo+width[:,None]
    qo,qlo,qhi=routing(baseq);ro,rlo,rhi=routing(baser)
    metadata,truth=_load_truth_panel((ROOT/'truth'/dataset/panel).resolve());order=np.argsort(ri,kind='stable');sortedids=ri[order];witnesses=[]
    for label,p in view['panels'].items():
        for r in p['arrays'].values():assert bind(r['path'])==r
        a={k:np.load(r['path']) for k,r in p['arrays'].items()}
        np.testing.assert_allclose(a['recall']+a['eligible_truth_missed']+a['excluded_truth'][:,None],1,atol=1e-12,rtol=0)
        for row in np.linspace(0,len(q)-1,4,dtype=int):
            mask=np.all(ro==qo[row],axis=1) if label=='own_tile' else np.all((rlo<=qhi[row])&(rhi>=qlo[row]),axis=1)
            assert int(mask.sum())==a['eligible_reference_count'][row]
            first,stop=truth['offsets'][selected[row]:selected[row]+2];positions=order[np.searchsorted(sortedids,truth['ids'][first:stop])]
            weights=truth['weights'][first:stop];keep=mask[positions]
            np.testing.assert_allclose(weights[keep].sum()/15,a['coverage'][row],atol=1e-12,rtol=0)
            distance=np.zeros(len(ri),np.float64)
            for axis in range(q.shape[1]):distance+=(refs[:,axis].astype(np.float64)-float(q[row,axis]))**2
            eligible_distance=distance[mask];recall=np.zeros(6)
            for pos,w in zip(positions[keep],weights[keep]):
                strict=int((eligible_distance<distance[pos]).sum());ties=int((eligible_distance==distance[pos]).sum());assert ties>0
                recall+=w*np.minimum(1,np.maximum(0,(a['actual_budget'][row]-strict)/ties))/15
            np.testing.assert_allclose(recall,a['recall'][row],atol=1e-12,rtol=0)
            witnesses.append(dict(policy=label,row=int(row),full_population_scalar_passed=True))
    write(vp.with_name('review.json'),dict(status='passed',view=bind(vp),witnesses=witnesses,
        independent_adaptive_traversal_and_physical_bounds=True,completed_utc=now()))
    print('Viewport review passed',key,panel,level,flush=True)

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
