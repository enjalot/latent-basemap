"""Minimal replay of the selected source-only routing dependency chain."""
import numpy as np
from experiments.openalex_scale48_20261024 import bulk_window_core as bulk
from experiments.openalex_scale48_20261024 import anchor_quadrant_routing_core as quadrant
from experiments.openalex_scale48_20261024 import mixed_resolution_routing_core as mixed
from experiments.openalex_scale48_20261024 import priced_fine_routing_core as fine_core
from experiments.openalex_scale48_20261024 import reconstruction_routing_core as prediction
from experiments.openalex_scale48_20261024 import source_stopping_core as stopping
from experiments.openalex_scale48_20261024 import worst_fold_windows_core as calibration


def prepare(fine,coarse):
    return dict(fine=fine_core.prepare(fine),coarse=mixed.prepare(coarse))


def one(fine,coarse,prepared,anchors,training_owner,query_owner,weights,weight_diagnostics):
    owner=fine['cell_owner'];pop=fine['populations'];ao=training_owner[anchors]
    p,h,_=fine_core.source_context(fine,anchors,training_owner,owner,pop)
    cp,ch,_=fine_core.source_context(coarse,anchors,training_owner,coarse['cell_owner'],coarse['populations'])
    original_pop=np.bincount(owner,weights=pop).astype(np.int64)
    marked,_=bulk.mark(ao,query_owner,original_pop,12)
    coarse_base=np.flatnonzero(np.isin(coarse['cell_owner'],marked)).astype(np.int32)
    fine_base=np.flatnonzero(np.isin(owner,marked)).astype(np.int32)
    coarse_scores=.5*cp+.5*ch
    quadrants,_=quadrant.allocate_quadrants(coarse_scores,coarse['populations'],coarse['cell_owner'],query_owner,coarse_base)
    mixed_cells,_=mixed.allocate(prepared['coarse'],coarse_scores,coarse['populations'],coarse['cell_owner'],
        query_owner,coarse_base,quadrants,256,'mixed')
    mixed_fine=np.flatnonzero(np.isin(fine['cell_parent'],mixed_cells)).astype(np.int32)
    priced,_=fine_core.allocate(prepared['fine'],.25*p+.75*h,pop,owner,query_owner,fine_base,mixed_fine)
    hist=prediction.anchor_histograms(fine,anchors,training_owner,owner,pop)
    distributions,_=prediction.distributions(fine,hist,fine['anchor_degrees'][anchors],ao,p,h,query_owner,
        weight_state=(weights,weight_diagnostics))
    scores=distributions['distance_kernel']
    kernel,_=fine_core.allocate(prepared['fine'],scores,pop,owner,query_owner,fine_base,priced)
    selections=dict(bulk12_replay=fine_base,mixed050_replay=mixed_fine,priced_fine075_replay=priced,distance_kernel=kernel)
    controls={a:stopping.outcome(fine,np.sort(v),bulk.exact_cover(fine['tree'],v),scores,ao,query_owner,int(pop.sum())/512)
              for a,v in selections.items()}
    chosen,work=stopping.allocate_all(fine,prepared['fine'],scores,query_owner,controls)
    result={a:stopping.outcome(fine,selected,cover,scores,ao,query_owner,int(pop.sum())/512)
            for a,(selected,cover) in chosen.items()}
    return {**controls,**result},work
