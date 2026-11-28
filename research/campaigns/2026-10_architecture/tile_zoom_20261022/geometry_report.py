"""Descriptive occupancy, displacement and cross-owner source recovery."""
import sys
import numpy as np
from .common import *
from .project import parent_path,parent_key,coordinates
from .score import panel_coordinates
from .tiles import numpy_owner

def population_at(owners,query_owners):
    cells,count=np.unique(owners,axis=0,return_counts=True);lookup=dict(zip(map(tuple,cells),count))
    return np.array([lookup.get(tuple(c),0) for c in query_owners]),count

def run(dataset,dimension=2):
    dimension=int(dimension);n=2000000;parent=read(parent_path(dataset,n,dimension));grid=parent['grid']
    baseq=coordinates(parent,'dev_queries');train=coordinates(parent,'train_2m')
    results=[]
    for panel in ('projection-8000000','mixed-10000000'):
        baser,ri=panel_coordinates(parent,dataset,panel,0);order=np.argsort(ri,kind='stable');sortedids=ri[order]
        for z in (2,3):
            qo=numpy_owner(baseq,grid,z);ro=numpy_owner(baser,grid,z);to=numpy_owner(train,grid,z)
            training_occupancy,train_counts=population_at(to,qo)
            reference_occupancy,reference_counts=population_at(ro,qo)
            valid_counts=train_counts[train_counts>1]
            expected_local_weight=float(np.sum(valid_counts*((valid_counts-1)/(n-1))**.75)/valid_counts.sum())
            objective_weights={}
            for arm,global_count in [('tile_only',0),('ghost',3686)]:
                local_count=14746-global_count;local_sum=local_count*expected_local_weight
                total=1638+global_count+local_sum
                objective_weights[arm]=dict(expected_local_negative_pair_weight=expected_local_weight,
                    positive_weight_sum=1638,global_negative_weight_sum=global_count,expected_local_negative_weight_sum=local_sum,
                    positive_fraction_of_expected_total_weight=1638/total,
                    global_negative_fraction_of_expected_negative_weight=global_count/(global_count+local_sum),
                    interpretation='ratio of expected sampled weight sums; not an exact mean of per-batch normalized weights')
            width=grid['root_width']/2**z;lo=np.asarray(grid['origin'])+qo*width
            margin=np.minimum((baseq-lo)/width,1-(baseq-lo)/width).min(1)
            # New bands are descriptive only. Registered acceptance cohorts
            # remain the fixed occupancy bins in comparison_job.py.
            cuts=np.quantile(train_counts,[.25,.5,.75])
            bands=np.searchsorted(cuts,training_occupancy,side='right')
            models=[]
            for arm in ('parent','tile_only','ghost'):
                key=parent_key(dataset,n,dimension) if arm=='parent' else f'{dataset}-{n}-N{dimension}-{arm}-s42'
                level=0 if arm=='parent' else z
                sp=ROOT/'scores'/key/f'z{level}'/panel/'summary.json';s=read(sp)
                arrays={k:np.load(v['path'],allow_pickle=False) for k,v in s['arrays'].items()}
                for rec in s['arrays'].values():assert bind(rec['path'])==rec
                selected=np.load(s['query_selection']['path']);np.testing.assert_array_equal(selected,np.arange(4096))
                offsets=arrays['truth_offsets'];which=np.repeat(np.arange(4096),np.diff(offsets));ids=arrays['truth_ids']
                positions=order[np.searchsorted(sortedids,ids)];np.testing.assert_array_equal(ri[positions],ids)
                same=np.all(ro[positions]==qo[which],axis=1);weights=arrays['truth_weights']
                by_context={}
                for tag,mask in [('same_owner',same),('cross_owner',~same)]:
                    mass=float(weights[mask].sum());credits=[]
                    for j in range(6):
                        fraction=np.clip((arrays['actual_budget'][which,j]-arrays['rank_strictly_closer'])/arrays['rank_tie_count'],0,1)
                        got=float((weights[mask]*fraction[mask]).sum())
                        credits.append(dict(unconditional_truth_mass_recovered=got/(4096*15),conditional_recall=got/mass if mass else None))
                    by_context[tag]=dict(source_truth_mass_fraction=mass/(4096*15),budgets=credits)
                fit=read(s['identity']['fit']['path']);q=coordinates(fit,'dev_queries',level)
                move=np.linalg.norm(q.astype(np.float64)-baseq,axis=1)/width
                group_rows=[]
                for band in np.unique(bands):
                    mask=bands==band;group_rows.append(dict(training_cell_occupancy_quartile=int(band+1),queries=int(mask.sum()),
                        mean_recall=arrays['recall'][mask].mean(0).tolist(),mean_reference_occupancy=float(reference_occupancy[mask].mean())))
                models.append(dict(arm=arm,key=key,score=bind(sp),context_recovery=by_context,
                    displacement_in_cell_width_quantiles=np.quantile(move,[0,.5,.95,.99,1]).tolist(),
                    descriptive_occupancy_groups=group_rows))
            results.append(dict(panel=panel,level=z,grid=grid,occupied_training_cells=len(train_counts),
                training_cell_count_quantiles=np.quantile(train_counts,[0,.25,.5,.75,.95,1]).tolist(),
                occupied_reference_cells=len(reference_counts),reference_cell_count_quantiles=np.quantile(reference_counts,[0,.25,.5,.75,.95,1]).tolist(),
                query_weighted_reference_occupancy_quantiles=np.quantile(reference_occupancy,[0,.25,.5,.75,.95,1]).tolist(),
                boundary_5pct_queries=int((margin<.05).sum()),descriptive_occupancy_quartiles=cuts.tolist(),
                interaction_weight_accounting=objective_weights,models=models))
    out=ROOT/'reports'/f'{dataset}-2000000-N{dimension}-geometry-v1.json'
    assert not out.exists();write(out,dict(status='complete',dataset=dataset,dimensions=dimension,results=results,
        occupancy_quartiles='descriptive training-only occupied-cell quartiles, added after neural outcomes; not acceptance tests',completed_utc=now()))
    print('large geometry report complete',dataset,dimension)

if __name__=='__main__':run(*sys.argv[1:])
