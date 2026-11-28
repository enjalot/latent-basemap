"""Paired family intervals and predeclared retention checks on development data."""
from __future__ import annotations
import sys
import numpy as np
from .common import *
from .sources import catalog
from .project import coordinates,parent_path,parent_key
from experiments.benchmark_20261019.review_development_reports import bootstrap

def bound_array(record):
    assert bind(record['path'])==record
    return np.load(record['path'],allow_pickle=False)

def score(key,level,panel):
    p=ROOT/'scores'/key/f'z{level}'/panel/'summary.json';s=read(p)
    assert s['status']=='complete' and s['scalar_ranks_and_top15_passed']
    a={name:bound_array(rec) for name,rec in s['arrays'].items()}
    selected=bound_array(s['query_selection'])
    return p,s,a,selected

def cohorts(dataset,n,level,selection,dimension=2):
    from .tiles import grid_from_training,numpy_owner
    c=catalog()[dataset];out={}
    for field,rec in c['cohorts'].items():
        if field=='year_raw':continue
        out[field]=bound_array(rec['labels'])[selection].astype(str)
    fit=read(parent_path(dataset,n,dimension));train=coordinates(fit,'train_2m');q=coordinates(fit,'dev_queries')[selection]
    grid=fit.get('grid') or grid_from_training(train)
    l=level or 3;owner=numpy_owner(q,grid,l);width=grid['root_width']/(2**l)
    lo=np.asarray(grid['origin'])+owner*width
    u=(q-lo)/width;margin=np.min(np.minimum(u,1-u),axis=1)
    out['boundary_5pct']=np.where(margin<.05,'boundary','interior')
    cells,counts=np.unique(numpy_owner(train,grid,l),axis=0,return_counts=True)
    mapping={tuple(cell):count for cell,count in zip(cells,counts)}
    occupancy=np.array([mapping.get(tuple(cell),0) for cell in owner])
    out['training_owner_occupancy']=np.select([occupancy==0,occupancy<32,occupancy<128,occupancy<512],
        ['empty','1-31','32-127','128-511'],default='512+')
    return out

def comparison(dataset,n,panel,a_key,a_level,b_key,b_level,with_cohorts=True):
    ap,sa,a,selected=score(a_key,a_level,panel);bp,sb,b,other=score(b_key,b_level,panel)
    np.testing.assert_array_equal(selected,other)
    assert sa['identity']['truth']==sb['identity']['truth']
    np.testing.assert_array_equal(a['budget_labels'],b['budget_labels'])
    groups=bound_array(catalog()[dataset]['query_roles']['dev_queries']['groups'])[selected]
    delta=a['recall']-b['recall'];labels=a['budget_labels'].tolist();budgets={}
    for j,label in enumerate(labels):
        ci=bootstrap(delta[:,j],groups)
        budgets[str(label)]=dict(candidate=float(a['recall'][:,j].mean()),control=float(b['recall'][:,j].mean()),
            difference=float(delta[:,j].mean()),ci95=list(map(float,ci)))
    j250=next(i for i,label in enumerate(labels) if str(label)=='B250')
    zero=(a['recall'][:,j250]==0).astype(float)-(b['recall'][:,j250]==0).astype(float)
    zci=bootstrap(zero,groups)
    cs=[]
    if with_cohorts:
        dimension=read(sa['identity']['fit']['path'])['binding']['dimension']
        for field,values in cohorts(dataset,n,a_level,selected,dimension).items():
            for name in np.unique(values):
                mask=values==name;families=len(np.unique(groups[mask]));valid=families>=30
                row=dict(field=field,label=str(name),queries=int(mask.sum()),families=families,supported=valid)
                row['b250_difference']=float(delta[mask,j250].mean())
                if valid:row['ci95']=list(map(float,bootstrap(delta[mask,j250],groups[mask])))
                cs.append(row)
    guard=dict(b2000_lower_at_least_minus_3pp=budgets['B2000']['ci95'][0]>=-.03,
        supported_cohort_b250_lower_at_least_minus_3pp=all(row['ci95'][0]>=-.03 for row in cs if row['supported']),
        zero_b250_upper_at_most_2pp=float(zci[1])<=.02,
        flat_replacement_b2000_lower_at_least_minus_1pp=budgets['B2000']['ci95'][0]>=-.01)
    return dict(candidate=bind(ap),control=bind(bp),dataset=dataset,training_rows=n,panel=panel,
        candidate_key=a_key,control_key=b_key,candidate_level=a_level,control_level=b_level,
        query_count=len(groups),family_count=len(np.unique(groups)),budgets=budgets,
        zero_b250=dict(candidate=float((a['recall'][:,j250]==0).mean()),control=float((b['recall'][:,j250]==0).mean()),
            difference=float(zero.mean()),ci95=list(map(float,zci))),cohorts=cs,retention=guard,
        bootstrap=dict(replicates=2000,seed=20261019,unit='query identity family'),
        inference='conditional development intervals; not seed replication or fresh confirmation')

def small_report():
    n=65536;panel='heldout-65536';rows=[];extra=[]
    for dataset in ('openalex-denseon','monet-dino-pca768'):
        parent=parent_key(dataset,n)
        for arm in ('unconstrained','tile_only','ghost','static_fine','unconditioned','flat'):
            key=f'{dataset}-{n}-N2-{arm}-s42'
            levels=[0] if arm=='flat' else [3] if arm=='static_fine' else [2,3]
            for level in levels:
                row=comparison(dataset,n,panel,key,level,parent,0)
                b15=row['budgets']['B15'];b250=row['budgets']['B250'];b2k=row['budgets']['B2000']
                row['small_screen_vs_parent']=bool(((b15['difference']>=.005 and b15['ci95'][0]>0) or
                    (b250['difference']>=.01 and b250['ci95'][0]>0)) and b2k['difference']>=-.03)
                rows.append(row)
        for control,levels in [('tile_only',[2,3]),('unconstrained',[2,3]),('unconditioned',[2,3]),('static_fine',[3]),('flat',[2,3])]:
            for level in levels:
                extra.append(comparison(dataset,n,panel,f'{dataset}-{n}-N2-ghost-s42',level,
                    f'{dataset}-{n}-N2-{control}-s42',0 if control=='flat' else level))
    write(ROOT/'reports/small65k-mechanism-readout-v1.json',dict(status='complete',parent_comparisons=rows,
        mechanism_comparisons=extra,completed_utc=now(),role='exposed development',screen_families=1024,
        selected_by_frozen_family_hash=True,large_pair_required_regardless_of_small_quality=True))
    for row in rows:
        print(row['dataset'],row['candidate_key'],row['candidate_level'],
            [round(row['budgets'][b]['difference']*100,3) for b in ('B15','B250','B2000')],row['small_screen_vs_parent'])

if __name__=='__main__':
    if sys.argv[1:]==['small']:small_report()
    else:raise SystemExit('usage: compare small')
