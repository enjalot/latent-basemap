"""Source distance, cohort tails and loading tradeoffs for conditional zoom."""
from .common import *
from .public_source import Source
from .global_structure_core import family_summary
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
from experiments.benchmark_20261019.metrics import _top15_source_excess, _distance_excess_summary
from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
from experiments.tile_zoom_round2_20261022.sources import catalog
import numpy as np
import csv
import time
import sys

REPORT = ROOT/'reports/round08-query-adaptive-zoom-1m-v2.json'
OUT = ROOT/'reports/round08-query-adaptive-zoom-diagnostics-v1.json'


def stage():
    identifier = 'r08-query-adaptive-zoom-diagnostics-v1'
    job(identifier,[PYTHON,'-m',MODULE+'.query_adaptive_zoom_diagnostics','run'],seconds=300,
        threads=4,memory=8,disk=.03,outputs=[OUT],dependencies=[REPORT],priority=40)
    validate(read(ROOT/'specs'/(identifier+'.job.json')),read(ROOT/'campaign.json'))


def run():
    start = time.monotonic(); report = read(REPORT); assert report['status'] == 'complete'
    assert not any(r['advance_to_4m'] for r in report['records'])
    reg = read(report['registration']['path']); fit = read(reg['parent']['path'])
    controls = {key:read(reg[key]['path']) for key in ['parent_tile_control','fixed_cut_control']}
    global_report = read(controls['parent_tile_control']['global_score']['path'])
    truth_binding = global_report['identity']['truth']; assert bind(truth_binding['path']) == truth_binding
    truth, truth_arrays = _load_truth_panel(Path(truth_binding['path']).parent)
    source = Source('openalex-denseon'); q = source.vectors('dev_queries')
    refs = source.arrays(fit['reference_role'])[0][:fit['reference_count']]
    labels = catalog()['openalex-denseon']; group_binding = labels['query_roles']['dev_queries']['groups']
    assert bind(group_binding['path']) == group_binding; groups = np.load(group_binding['path'])
    cohorts = {}
    for field, record in labels['cohorts'].items():
        if field == 'year_raw':
            continue
        b = record['labels']; assert bind(b['path']) == b; cohorts[field] = np.load(b['path']).astype(str)
    conditions = [(name,control['arrays'],control['means'],control['loaded_references']['mean'],
                   control['source_neighbor_coverage']['mean']) for name,control in controls.items()]
    conditions += [(r['arm'],r['arrays'],r['means'],r['loaded_reference_mean'],r['source_neighbor_coverage_mean'])
                   for r in report['records']]
    outputs = []; base_excess = base_recall = None; csvrows = []
    outdir = ROOT/'reports/query-adaptive-zoom-diagnostics'; outdir.mkdir(exist_ok=True)
    for name,bindings,means,loading,coverage in conditions:
        for key in ['map_top15_reference_positions','recall']:
            assert bind(bindings[key]['path']) == bindings[key]
        positions = np.load(bindings['map_top15_reference_positions']['path'])
        recall = np.load(bindings['recall']['path'])
        excess, receipt = _top15_source_excess(source.store,refs,q,
            dict(map_top15_reference_positions=positions),truth_arrays['cutoff'],truth['metric'])
        assert np.isfinite(excess).all() and (excess >= 0).all()
        p = outdir/(name+'.source_excess.npy'); np.save(p,excess)
        if base_excess is None:
            base_excess = excess; base_recall = recall
        per_query_delta = excess.mean(1)-base_excess.mean(1)
        paired_excess = family_summary(per_query_delta[:,None],groups)
        tails = []
        for field, values in cohorts.items():
            for value in np.unique(values):
                mask = values == value; count = len(np.unique(groups[mask])); delta = recall[mask]-base_recall[mask]
                tail = dict(field=field,value=str(value),queries=int(mask.sum()),families=count,
                    means=recall[mask].mean(0).tolist(),difference_from_parent=delta.mean(0).tolist(),
                    source_excess_mean=float(excess[mask].mean()),source_excess_difference=float(per_query_delta[mask].mean()),
                    at_least30_families=count >= 30)
                if count >= 30:
                    tail['paired'] = family_summary(np.c_[delta[:,[0,2,5]],per_query_delta[mask]],groups[mask])
                tails.append(tail)
        outputs.append(dict(name=name,arrays=bindings,means=means,mean_loading=loading,source_coverage=coverage,
            source_excess=bind(p),source_excess_summary=_distance_excess_summary(excess),
            paired_source_excess_difference_from_parent=paired_excess,source_read_receipt=receipt,cohorts=tails))
        for j,label in enumerate(['B15','B250','B2000','FFR0.01%','FFR0.1%','FFR1%']):
            csvrows.append(dict(condition=name,budget=label,recall=means[j],loaded_reference_mean=loading,
                source_coverage=coverage,source_excess_mean=float(excess.mean()),
                source_excess_difference=paired_excess['mean'][0],
                source_excess_difference_ci_low=paired_excess['ci95'][0][0],
                source_excess_difference_ci_high=paired_excess['ci95'][1][0]))
    source.close()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    fig,axes = plt.subplots(1,2,figsize=(11.6,6.2))
    styles = {'parent_tile_control':('Parent','#555555','s'), 'fixed_cut_control':('Fixed cut','#ad5935','s'),
        'all15_depth1':('All15, depth1','#8da9be','o'), 'all15_depth2':('All15, depth2','#35699a','o'),
        'atleast14_depth2':('At least14, depth2','#608444','^')}
    for row in outputs:
        label,color,marker = styles[row['name']]
        for ax,value in zip(axes,[row['means'][2],row['source_coverage']]):
            ax.scatter(row['mean_loading'],100*value,c=color,marker=marker,s=55,label=label)
    axes[0].set_ylabel('Tile-restricted B2000 recall (%)'); axes[1].set_ylabel('Global source-neighbor coverage (%)')
    for ax in axes:
        ax.set_xlabel('Mean references loaded per query'); ax.grid(alpha=.15)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.92),ncol=3,frameon=False)
    fig.suptitle('Query-specific zoom preserves more neighbors, but misses the loading gate',fontsize=14,y=.99)
    fig.text(.07,.035,'OpenAlex1M reference-only tree;4,096 independently placed public queries. The fixed cut is the earlier best-basis0.001policy.\n'
        'All15 depth2 loads11.24% fewer points than the parent while preserving its source coverage exactly in this panel.\n'
        'All three policies fail the frozen transfer gate: at least15% less loading than parent and5% less than the fixed cut.\n'
        'These are per-query restricted views. They do not form one common coordinate map or alter global-map density scores.\n'
        'Source-anchor lookup and reference fitting are inherited costs; paired intervals, cohort tails and all six budgets accompany the figure.',fontsize=9,color='.3')
    fig.subplots_adjust(left=.08,right=.98,top=.76,bottom=.28,wspace=.26)
    artifacts = []
    for ext in ['png','svg']:
        p = ROOT/'delivery'/('query-adaptive-zoom-v1.'+ext); fig.savefig(p,dpi=170,bbox_inches='tight',pad_inches=.15); artifacts.append(bind(p))
    plt.close(fig)
    p = ROOT/'delivery/query-adaptive-zoom-v1.csv'
    with p.open('w',newline='') as handle:
        writer = csv.DictWriter(handle,fieldnames=list(csvrows[0]));writer.writeheader();writer.writerows(csvrows)
    artifacts.append(bind(p))
    write(OUT,dict(status='complete',screen=bind(REPORT),records=outputs,artifacts=artifacts,
        no_4m_transfer_admitted=True,source_distance_core=bind(REPO/'experiments/benchmark_20261019/metrics.py'),
        conditional_views_not_added_to_single_map_inventory=True,source=bind(Path(__file__)),
        protected_roles_opened=False,elapsed_seconds=time.monotonic()-start,completed_utc=now()))


if __name__ == '__main__':
    {'stage':stage,'run':run}[sys.argv[1]]()
