"""Distinguish within-factorial benefits from the ordinary tile-only recipe."""
from .common import *
from .compare import comparison
from .project import coordinates,parent_path
from .geometry import Geometry
from .tiles import grid_from_training
import numpy as np


def run():
    rows=[];accounting=[]
    for ds in ('openalex-denseon','monet-dino-pca768'):
        control=f'{ds}-262144-N2-r2_uniform3-s42'
        for v in ('boundary_local_local','boundary_local_mixed','boundary_global_local','boundary_global_mixed'):
            c=comparison(ds,262144,'heldout-262144',f'{ds}-262144-N2-r2_{v}-s42',3,control,3);rows.append(c)
        fit=read(ROOT/'fits'/control/'training.json');base=coordinates(read(parent_path(ds,262144)),'train_2m')
        own,_,_=Geometry(grid_from_training(base),3).route(base);_,inv=np.unique(own,axis=0,return_inverse=True)
        counts=np.bincount(inv);valid=counts[inv]>1
        mean_local=float(np.mean(((counts[inv][valid]-1)/(len(base)-1))**.75))
        ng=round(14746*.25);nl=14746-ng;share=ng/(ng+nl*mean_local)
        local_fraction=fit['sampler']['retained_edges']/fit['sampler']['source_edges']
        accounting.append(dict(dataset=ds,mean_unnormalized_local_negative_weight=mean_local,
            ordinary_expected_negative_weight_total=14746*mean_local,normalized_negative_weight_total=14746,
            mixed_global_pair_fraction=ng/14746,mixed_global_weight_share_ratio_of_expectations=share,
            local_positive_edges_fraction_of_full_graph=local_fraction,
            expected_local_positive_pairs_in_fullgraph_sampler=1638*local_fraction,
            local_positive_pairs_in_local_sampler=1638,
            interpretation='Fixed totals isolate support effects within the factorial. Fullgraph positive sampling dilutes localedge exposure atfixedpaircount;25%globalnegativepairs carry a larger shareofnegativeweight.'))
    write(ROOT/'reports/boundary-strength-bridge-v1.json',dict(status='complete',comparisons=rows,sampling_accounting=accounting,
        reason='Interpretation follow-up on existing completed outputs; no additionalfit or source selection.',
        original_recipe_control='Same4096updates,seed42,level3,localpositive/localnegative sampling withoutfactorialweightnormalization',
        completed_utc=now()))
    print('Boundary strength bridge complete',flush=True)

if __name__=='__main__':run()
