"""R31 inverse budgets, source distance and public cohort/loading diagnostics."""
from .common import *
from . import bulk_window_routing as experiment
from . import bulk_window_inputs as inputs
from . import recall_budget_core as inverse_core
from .global_structure_core import family_summary
from .public_source import Source
from experiments.benchmark_20261019.metrics import _top15_source_excess,_distance_excess_summary
from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
from experiments.tile_zoom_round2_20261022.sources import catalog
import numpy as np
import time
import sys


def run(support,count):
    start=time.monotonic();c,reg=experiment.validated_case(support,count)
    index=read(c['scores']);routing=read(c['routes'])
    assert index['registration']==routing['registration']==bind(c['registration'])
    summaries={a:read(b['path']) for a,b in index['scores'].items()}
    first=summaries['owner_only'];tp=first['truth'];assert bind(tp['path'])==tp
    truth,ta=_load_truth_panel(Path(tp['path']).parent)
    groups=inputs.array(read(ROOT/'registrations/public-dev-metadata-v1.json')['datasets']['openalex-denseon']['groups'])
    metadata=catalog()['openalex-denseon'];cohorts={}
    for field,record in metadata['cohorts'].items():
        if field!='year_raw':cohorts[field]=inputs.array(record['labels']).astype(str)
    source=Source('openalex-denseon');q=source.vectors('dev_queries');refs=source.arrays(c['role'])[0][:c['count']]
    records=[];baseline_recall=baseline_excess=None
    try:
        for arm in experiment.ARMS:
            s=summaries[arm];assert s['routes']==bind(c['routes']) and s['truth']==tp
            keys=['truth_offsets','truth_weights','rank_strictly_closer','rank_tie_count','eligible_reference_count',
                'full_reference_count_after_self_exclusion','requested_budget','recall','coverage','map_top15_reference_positions']
            a={k:inputs.array(s['arrays'][k]) for k in keys}
            np.testing.assert_allclose(inverse_core.recall_at(a,a['requested_budget']),a['recall'],rtol=0,atol=2e-15)
            inverse=inverse_core.inverse(a);descriptions=inverse_core.describe(inverse)
            excess,receipt=_top15_source_excess(source.store,refs,q,a,ta['cutoff'],truth['metric'])
            assert np.isfinite(excess).all() and (excess>=0).all()
            folder=c['folder']/'diagnostics'/arm
            saved=experiment.save_arrays(folder,dict(source_excess=excess,**{k:inverse[k] for k in ['budgets','fractions','attainable']}))
            if baseline_recall is None:baseline_recall=a['recall'];baseline_excess=excess
            delta=a['recall']-baseline_recall;edelta=excess.mean(1)-baseline_excess.mean(1)
            route={k:inputs.array(v) for k,v in routing['arms'][arm].items()}
            tails=[]
            for field,labels in cohorts.items():
                for label in np.unique(labels):
                    mask=labels==label;families=len(np.unique(groups[mask]));v=a['recall'][mask]
                    row=dict(field=field,value=str(label),queries=int(mask.sum()),families=families,
                        means=v.mean(0).tolist(),zero_fraction=(v==0).mean(0).tolist(),
                        paired_recall_difference_mean=delta[mask].mean(0).tolist(),
                        coverage_mean=float(a['coverage'][mask].mean()),
                        loading_mean=float(a['eligible_reference_count'][mask].mean()),
                        source_excess_mean=float(excess[mask].mean()),source_excess_difference=float(edelta[mask].mean()),
                        attainable_fractions=inverse['attainable'][mask].mean(0).tolist(),at_least30_families=families>=30)
                    if families>=30:row['paired']=family_summary(np.c_[delta[mask],edelta[mask]],groups[mask])
                    tails.append(row)
            distributions={}
            for field in [*experiment.SCALAR_FIELDS,'marked_leaf_count','loaded_leaf_count']:
                values=route[field];distributions[field]=dict(mean=float(values.mean()),quantiles=np.quantile(values,[0,.05,.5,.95,1]).tolist())
            target=experiment.core.TARGETS.get(arm,12 if arm=='bulk12_coalesced' else None)
            records.append(dict(arm=arm,score=index['scores'][arm],arrays=saved,inverse_targets=inverse_core.TARGETS,
                inverse_budget_descriptions=descriptions,minimal_budget_and_predecessor_verified=True,
                source_excess_summary=_distance_excess_summary(excess),source_read_receipt=receipt,
                paired_source_excess_difference=family_summary(edelta[:,None],groups),
                routing_distributions=distributions,anchor_target=target,
                target_attainment_fraction=float(route['target_met'].mean()) if target is not None else None,
                overfetch_fallback_fraction=float(route['overfetch_fallback'].mean()),cohorts=tails))
    finally:source.close()
    immutable(c['diagnostics'],dict(status='complete',registration=bind(c['registration']),scores=bind(c['scores']),
        routes=bind(c['routes']),records=records,reference_metric_bindings=reg['reference_metric_bindings'],
        interpretation='Unchanged reference density, shape and corrected tissue are inherited from each parent. Window restrictions change eligible retrieval, source coverage and loading only. Inverse targets above coverage remain unattainable. Candidate count and request-count proxy are not end-to-end latency.',
        source=bind(Path(__file__)),protected_roles_opened=False,elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('R31 diagnostics',c['key'],flush=True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
