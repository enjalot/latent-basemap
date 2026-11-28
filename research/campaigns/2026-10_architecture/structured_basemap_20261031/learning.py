"""Fixed-panel learning and exposure evidence for the complete six-cell matrix."""
from .durable_common import *
from . import fits, profiles, contrasts
from experiments.universality_capacity_20261028 import main_fits as inherited_fits
import numpy as np
import sys,time,math

REG=ROOT/'registrations/phase-a-execution-v1.json'


def graph_exposure(stats,events,edge_count,weight_quantiles,batch_positive=1638):
    assert stats['pipeline_sampler_class']=='DeviceEdgeSampler'
    assert stats['pipeline_positive_sampling']=='uniform' and not stats['pipeline_positive_with_replacement']
    assert not stats['pipeline_weighted_effective'] and not stats['pipeline_uniform_with_replacement']
    assert edge_count==stats['n_pos_edges'] and edge_count<400000000
    attempted=int(stats['attempted_batches']);successful=int(stats['positive_lr_optimizer_steps'])
    assert attempted>=successful and successful==stats['optimizer_steps_succeeded']==stats['scheduler_steps']
    assert 0<events<=successful*batch_positive
    batches=math.ceil(edge_count/batch_positive);passes,remainder=divmod(attempted,batches)
    drawn=passes*edge_count+min(remainder*batch_positive,edge_count)
    missed_events=drawn-events
    assert 0<=missed_events<=(attempted-successful)*batch_positive
    # An edge absent from all successful updates must have been skipped in
    # every complete permutation. This gives a deterministic lower bound,
    # not a statistical estimate or proof each edge was visited.
    missing_max=min(edge_count,missed_events//passes) if passes else edge_count
    q=np.asarray(weight_quantiles,np.float64);levels=np.array([0,.1,.5,.9,.99,1.])
    assert len(q)==6 and np.isfinite(q).all() and np.all(np.diff(q)>=0) and q[0]>=0
    # Linear order-statistic quantiles imply at least E-ceil(p*(E-1))
    # observations at or above each threshold. Integrate these lower bounds.
    counts=edge_count-np.ceil(levels*(edge_count-1)).astype(np.int64)
    total_mass_lower=float(q[0]*edge_count+np.sum(np.diff(q)*counts[1:]))
    weight_fraction_lower=max(0.,1-missing_max*q[-1]/total_mass_lower) if total_mass_lower>0 else None
    return dict(completed_attempted_permutations=passes,attempted_batches=attempted,successful_updates=successful,
        actual_successful_positive_events=events,exact_attempted_positive_events=drawn,positive_events_on_unsuccessful_batches=missed_events,
        unique_successfully_exposed_directed_edges_lower_bound=edge_count-missing_max,unique_successfully_exposed_directed_edges_upper_bound=edge_count,
        unweighted_edge_fraction_lower_bound=1-missing_max/edge_count,stored_fuzzy_weight_fraction_lower_bound=weight_fraction_lower,
        stored_fuzzy_weight_fraction_upper_bound=1.,quantile_based_total_fuzzy_weight_lower_bound=total_mass_lower,
        exact_full_exposure_proven=missing_max==0,method='Verified uniform without-replacement per-epoch permutations. Each never-successful edge consumes one skipped positive event in every completed permutation; divide total skipped slots by complete passes. Weight bound uses finite stored-weight order statistics. No new edge bitmap or exact identity claim.',
        caveat='Exposure does not imply sufficient optimization or useful map fidelity. Stored fuzzy-weight exposure is descriptive; the actual positive objective is binary/uniform.')


def fit_path(ds,n,w):
    root=ROOT/'phase-a' if n==2000000 else PREV_SECONDARY
    return root/'fits'/f'{ds}-A{n}-w{w}-d2-s42/fit.json'


def run(ds):
    started=time.monotonic();reg=read(REG)
    for b in reg['sources']:checked(b)
    panel_path=PREV/'data'/ds/'learning-panels-v2/complete.json';panels=read(panel_path)
    roles=read(checked(panels['roles']));components=np.load(PREV/'data'/ds/'components.u32.npy',mmap_mode='r')
    families={}
    for name,panel in panels['panels'].items():
        role=roles['records'][panel['role']]
        ids=np.load(checked(role['ids']),mmap_mode='r')[:panel['rows']]
        assert np.array_equal(ids,np.load(checked(panel['ids'])))
        rows=np.load(checked(role['selector']),mmap_mode='r')[:panel['queries']]
        families[name]=components[rows]
    gates=read(ROOT/'registrations/phase-a-science-v1.json')['gates'];records=[]
    for n,w in contrasts.CELLS:
        fp=fit_path(ds,n,w);fit=read(fp)
        assert fit['successful_updates']==fits.LONG and fit['scientific_horizon_status']=='complete'
        assert fit['inference_reload_exact'] and fit['actual_n']==n
        curves={read(checked(b))['successful_updates']:(b,read(checked(b))) for b in fit['curves']}
        required=set(round(f*fits.LONG) for f in [.1,.25,.5,.75,1])|{fits.SHORT,round(fits.SHORT*n/2000000)}
        assert required.issubset(curves)
        late,final=curves[round(.75*fits.LONG)][1],curves[fits.LONG][1]
        comparisons={}
        for name in panels['panels']:
            a=np.load(checked(late['panels'][name]['per_query']));b=np.load(checked(final['panels'][name]['per_query']))
            for key in ['truth_ids','truth_offsets','truth_weights','budget_labels','budgets']:
                assert np.array_equal(a[key],b[key]),('Learning panel changed',name,key)
            features=['recall:'+str(v) for v in a['budget_labels']]+['relation_error','positive_relation_error','negative_relation_error']
            delta=np.column_stack([b['recall']-a['recall']]+[b[k]-a[k] for k in features[-3:]])
            ci=profiles.mean_intervals(delta,families[name])
            base=float(a['relation_error'].mean());change=float((b['relation_error']-a['relation_error']).mean())
            gain=float((b['recall'][:,0]-a['recall'][:,0]).mean())
            comparisons[name]=dict(start_update=round(.75*fits.LONG),end_update=fits.LONG,features=features,paired_changes=ci,
                mean_relation_error_start=base,mean_relation_error_change=change,
                relative_relation_error_improvement=-change/base if base>0 else None,
                mean_B15_change=gain,registered_potentially_unfinished_flag=(gain>gates['unfinished_last_quarter_B15'] or (base>0 and -change/base>gates['unfinished_last_quarter_relation_error'])),
                scope='Same fixed within16384 panel,256 queries. Family intervals conditional on this fit/support. Raw UMAP relation error is scale sensitive and is not the adaptive training objective. A false flag is not evidence of convergence.')
        counts=dict(np.load(checked(fit['exposure_counts'])))
        assert all(len(v)==n for v in counts.values())
        positive=(counts['positive_anchor']>0)|(counts['positive_target']>0)
        role=roles['records'][f'train_A_{n}'];rows=np.load(checked(role['selector']),mmap_mode='r')
        for name,v in counts.items():
            events=fit['actual_positive_pair_events'] if name.startswith('positive') else fit['actual_negative_pair_events']
            assert int(v.sum())==events
        graph_folder=fits.graph_dir(ds,n) if n==2000000 else inherited_fits.graph_dir(ds,n)
        graph=read(graph_folder/'graph.json');fuzzy=read(graph_folder/'fuzzy.json')
        stats=fit['training_stats']
        records.append(dict(cell=fit['cell'],fit=bind(fp),curves=[dict(receipt=b,**c) for b,c in curves.values()],
            late_learning=comparisons,positive_row_union=dict(rows=int(positive.sum()),fraction=float(positive.mean()),
                families=int(len(np.unique(components[rows[positive]]))),definition='Observed in either endpoint of a positive pair, not unique-edge coverage.'),
            exposure_summary=fit['exposure_summary'],exposure_counts=fit['exposure_counts'],
            graph=dict(receipt=bind(graph_folder/'graph.json'),fuzzy=bind(graph_folder/'fuzzy.json'),qualification=graph['qualification'],
                directed_fuzzy_edges=fuzzy['edge_count'],degree_quantiles=fuzzy['degree_quantiles'],weight_quantiles=fuzzy['weight_quantiles'],connected_components=fuzzy['connected_components'],
                positive_events_per_stored_directed_edge=fit['actual_positive_pair_events']/fuzzy['edge_count'],
                successful_edge_exposure=graph_exposure(stats,fit['actual_positive_pair_events'],fuzzy['edge_count'],fuzzy['weight_quantiles']),
                weight_semantics='Binary positive targets and uniform retained-edge sampling; stored fuzzy weights do not become weighted BCE probabilities or sampling weights.'),
            effective_sampling={k:v for k,v in stats.items() if k.startswith('pipeline_') or k in ['rank_sampling_control','attempted_batches','optimizer_steps_attempted','optimizer_steps_succeeded','nonfinite_loss_skips','nonfinite_gradient_skips','amp_overflow_skips','finite_loss_batches','positive_lr_optimizer_steps','scheduler_steps']},
            costs=dict(fit_seconds=fit['fit_seconds'],load_seconds=fit.get('load_seconds'),weight_bytes_fp32=fit['weight_bytes_fp32'],rough_dense_training_flops=fit['rough_dense_training_flops'],flops_scope=fit['flops_scope']),
            dose_update=round(fits.SHORT*n/2000000),dose_scope='Same650874 cosine horizon. Equal updates per support row differs from equal updates and FLOPs;2M reuses323102.'))
        del counts,positive
    immutable(ROOT/'phase-a/learning'/f'{ds}.json',dict(status='complete',registration=bind(REG),dataset=ds,panels=bind(panel_path),cells=records,
        gates=gates,validity='Full horizon, exact panels, family joins and event-count conservation verified.',
        mechanism='Fixed-panel learning, final observed row/family exposure, graph construction and effective sampler reported separately. Scale-sensitive coarse-panel loss and full-support objective are different.',
        utility='Full profiles and serving measurements determine candidate usefulness separately.',promotion='Not assessed.',
        limitations=['One support stream and fit seed. No general scaling law.','Event/edge ratios alone do not prove complete edge visitation; the explicit permutation/skip-derived bounds are reported separately.','A flat retrieval curve or absent unfinished flag does not establish an optimum.'],
        elapsed_seconds=time.monotonic()-started,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
