"""Numerical impact and descriptive hierarchy boundary/occupancy diagnostics."""
from .common import *
from .compare import comparison,bound_array,score
from .project import coordinates,parent_path,parent_key
from .sources import catalog
from .geometry import Geometry
from experiments.benchmark_20261019.review_development_reports import bootstrap
import numpy as np
import sys


def numerics():
    rows=[];changes=[]
    for ds in ('openalex-denseon','monet-dino-pca768'):
        new=f'{ds}-262144-N2-r2_learned_t256-s42';old=f'{ds}-262144-N2-teacher_tile_only-s42'
        rows.append(comparison(ds,262144,'heldout-262144',new,3,old,3))
        changes.append(dict(dataset=ds,coordinate_difference=read(ROOT/'fits'/new/'fit_receipt.json')['legacy_coordinate_difference']))
    write(ROOT/'reports/insertion-numerics-impact-v1.json',dict(status='complete',comparisons=rows,coordinate_changes=changes,
        interpretation='Paired quality impact of corrected reductions; historical scores and arrays unchanged.',completed_utc=now()))


def hierarchy(ds):
    rows=[]
    parent=read(parent_path(ds,262144));base=coordinates(parent,'train_2m');bq=coordinates(parent,'dev_queries')
    _,_,pa,selection=score(parent_key(ds,262144),0,'heldout-262144')
    groups=bound_array(catalog()[ds]['query_roles']['dev_queries']['groups'])[selection]
    for v,z in [('uniform3',3),('uniform4',4),('uniform5',5),('adaptive',6)]:
        key=f'{ds}-262144-N2-r2_{v}-s42';f=read(ROOT/'fits'/key/'fit_receipt.json');g=read(f['geometry']['path'])
        geo=Geometry(g['grid'],z,g['tree']);to,_,_=geo.route(base);qo,lo,up=geo.route(bq)
        width=g['grid']['root_width']/np.exp2(qo[:,0].astype(np.float64));u=(bq.astype(np.float64)-lo)/width[:,None]
        boundary=np.minimum(u,1-u).min(1)<.05
        cells,counts=np.unique(to,axis=0,return_counts=True);lookup={tuple(c):int(n) for c,n in zip(cells,counts)}
        occupancy=np.array([lookup.get(tuple(c),0) for c in qo]);_,_,a,other=score(key,z,'heldout-262144');np.testing.assert_array_equal(selection,other)
        vp=ROOT/'views'/key/f'z{z}'/'heldout-262144/summary.json';views=read(vp)
        own=np.load(views['panels']['own_tile']['arrays']['coverage']['path']);neighbor=np.load(views['panels']['neighbor_tiles']['arrays']['coverage']['path'])
        cohorts=[]
        choices=[('actual_boundary_5pct','boundary',boundary),('actual_boundary_5pct','interior',~boundary)]
        choices.extend(('leaf_depth',str(depth),qo[:,0]==depth) for depth in np.unique(qo[:,0]))
        choices.extend([('training_occupancy','empty',occupancy==0),('training_occupancy','1-31',(occupancy>0)&(occupancy<32)),('training_occupancy','32-127',(occupancy>=32)&(occupancy<128)),('training_occupancy','128-511',(occupancy>=128)&(occupancy<512)),('training_occupancy','512+',occupancy>=512)])
        for field,label,mask in choices:
            if not mask.any():continue
            fam=len(np.unique(groups[mask]));budgets={}
            for j,b in enumerate(a['budget_labels'][:3]):
                diff=a['recall'][mask,j]-pa['recall'][mask,j]
                budgets[str(b)]=dict(candidate=float(a['recall'][mask,j].mean()),parent=float(pa['recall'][mask,j].mean()),difference=float(diff.mean()),
                    ci95=list(map(float,bootstrap(diff,groups[mask]))) if fam>=30 else None)
            cohorts.append(dict(field=field,label=label,queries=int(mask.sum()),families=fam,supported=fam>=30,budgets=budgets,
                own_leaf_coverage=float(own[mask].mean()),neighbor_leaf_coverage=float(neighbor[mask].mean())))
        rows.append(dict(model=key,cohorts=cohorts,view=bind(vp),actual_owners_from_training_only_tree=True,
            interpretation='Descriptive adaptive-boundary and occupancy results; registered retention uses common level3 cohorts for adaptive layouts.'))
    write(ROOT/'reports'/f'hierarchy-diagnostics-{ds}-v1.json',dict(status='complete',dataset=ds,rows=rows,completed_utc=now()))

if __name__=='__main__':
    if sys.argv[1]=='numerics':numerics()
    else:hierarchy(sys.argv[2])
