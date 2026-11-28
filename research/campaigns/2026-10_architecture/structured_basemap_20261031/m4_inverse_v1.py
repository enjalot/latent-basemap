"""UNADMITTED M4 prospective complete-positive-support inverse diagnostic.

This explicitly versioned M4 convention does not change generic FP64 recall,
coverage, utility or primary promotion margins. It requires a prospectively
reviewed semantic registration before any numerical use. Optional multi-view
union and per-budget changing-view oracles are outside this single-view law.
"""
from __future__ import annotations

import numpy as np

from .architecture_inverse_v1 import inverse_mass_thresholds
from .architecture_rank_v1 import truth_identity
from .architecture_truth_v1 import complete_truth_identity


SEMANTICS='m4-single-view-complete-positive-source-support-v1'


def single_view_inverse(profile,full_truth,*,view_kind):
    """Return four literal mass thresholds and exact complete-support budget.

The supervised caller binds each query's one fixed served/named view and
original full-reference truth before owner filtering. A supplied metadata
label alone cannot establish that scientific provenance.
"""
    if view_kind not in ('fixed_named_view','point_selected_single_view'):
        raise ValueError('Union and changing-view per-budget oracle require different inverse definitions')
    if (full_truth.get('scope')!='current_reference' or full_truth.get('complete_truth_identity')!=complete_truth_identity(full_truth) or
        profile.get('source_truth_identity')!=truth_identity(full_truth)):
        raise ValueError('Exact original full source-truth identity required before view filtering')
    for source,target in [('offsets','truth_offsets'),('ids','truth_ids'),('weights','truth_weights')]:
        if not np.array_equal(full_truth[source],profile[target]):raise ValueError('Full positive source support was changed before inversion')
    original_count=np.asarray(full_truth['eligible_counts'])
    offsets=np.asarray(profile['truth_offsets']);counts=np.asarray(profile['eligible_reference_count'])
    if (original_count.dtype!=np.int64 or original_count.shape!=counts.shape or not len(counts) or
        np.any(original_count<15) or offsets.shape!=(len(counts)+1,) or np.any(np.diff(offsets)<=0)):
        raise ValueError('Nonempty complete source table with at least15 eligible references per query required')
    literal=inverse_mass_thresholds(profile,[1.,3.,5.,10.,15.])
    semantic=np.full(len(counts),np.inf,np.float64);missing=np.empty(len(counts),np.int64)
    strict=np.asarray(profile['rank_strictly_closer']);ties=np.asarray(profile['rank_tie_count'])
    for q in range(len(counts)):
        lo,hi=offsets[q:q+2];absent=strict[lo:hi]<0;missing[q]=int(absent.sum())
        if not absent.any():semantic[q]=int(np.max(strict[lo:hi]+ties[lo:hi]))
    budgets=literal['inverse_budgets'].copy();budgets[:,-1]=semantic
    disagreement=semantic!=literal['inverse_budgets'][:,-1]
    return dict(semantics=SEMANTICS,view_kind=view_kind,
        inverse_budgets=budgets,target_labels=('mass1','mass3','mass5','mass10','complete_positive_source_support'),
        unreachable=np.isposinf(budgets),missing_positive_support_items=missing,
        literal_fp64_mass15_inverse=literal['inverse_budgets'][:,-1].copy(),
        literal_fp64_mass15_unreachable=literal['unreachable'][:,-1].copy(),
        full_view_recovered_mass=literal['full_view_recovered_mass'],full_target_diagnostic_disagreement=disagreement,
        full_source_truth_identity=full_truth['complete_truth_identity'],rank_truth_identity=profile['source_truth_identity'],
        arithmetic='Masses1/3/5/10 preserve the generic stored-FP64 weighted sum. Complete support requires inclusion probability1 for every original positive source item: infinity if any is excluded, else max(strictly_closer+tie_count). Literal FP64 mass15 inverse is separately retained. No tolerance, clipping, renormalization or unreachable-query replacement.',
        scope='M4 single-view diagnostic semantic amendment. Target1 reachability and its jointly attainable ratio population may change; recall, coverage, utility and primary gates are unchanged. Original full-panel support must remain authenticated by the caller.')
