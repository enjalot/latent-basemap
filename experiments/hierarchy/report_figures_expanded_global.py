"""Global recovery, sampling and paired effects for the audited expanded panel."""
import itertools
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, now, read, sha, write
import report_figures_hierarchy_followups as plotting

OUT = H/'report-figures-expanded-global-v1'
STUDY = H/'monet-expanded-global-scores-v1'
CASES = ['oldwhole100', 'whole200k', 'full_unit', 'block_full_unit', 'graph_block', 'graph_two_sweeps', 'whole_two_sweeps']
LABELS = ['Whole · 48K', 'Whole · 200K', 'Whole 1M · 100', 'Geometric cores · 100', 'Graph cores · 100', 'Graph cores · 2 × 50', 'Whole 1M · 2 × 50']
COLORS = ['#505c66', '#999999', '#4b9b8b', '#b07736', '#c17fb2', '#793d91', '#24749e']
EFFECTS = [
    ('coordinated_blocks_vs_restarted_whole', 'Two-sweep cores − restarted whole'),
    ('block_schedule_effect', 'Two-sweep cores − one-sweep cores'),
    ('whole_schedule_effect', 'Restarted whole − one-call whole'),
    ('schedule_by_block_interaction', 'Difference of schedule effects'),
    ('coordinated_blocks_vs_200k', 'Two-sweep cores − 200K whole'),
    ('geometric_blocks_vs_whole', 'Geometric blocks − whole 1M'),
]


def old_array(d, w, mode, case):
    key = f'{d}d-w{w:02d}'
    if case not in ['oldwhole100', 'block_full_unit']:
        path = H/'monet-feedback-sweeps-v1'/key/f'{case}-{mode}-global-recall.f64.npy'
    elif mode == 'free': path = H/'monet-scale-scores1m-v1'/key/f'{case}-free-global-recall.f64.npy'
    else: path = H/'monet-reference-cap-v1'/key/f'{case}-global-recall.f64.npy'
    return plotting.array(path)


def run():
    tick = time.monotonic(); plotting.OUT = OUT
    intent = read(H/'report-figures-expanded-global-intent-v1.json'); write(OUT/'contract.json', intent)
    for path, digest in intent['input_sha256'].items(): plotting.bind(path, digest)
    audited = plotting.wait(H/'monet-expanded-global-audit-v1')
    assert audited['all72metrics_and256regional_resamples_reproduced'] and audited['all_gates_reproduced']
    summary = plotting.wait(STUDY); assert summary['family_size'] == 72
    values = {d: {} for d in [2, 3]}; oldmeans = {d: {m: {} for m in plotting.MODES} for d in [2, 3]}
    for d in [2, 3]:
        for w in plotting.WINDOWS:
            values[d][w] = {m: {} for m in plotting.MODES}
            local = plotting.array(H/'monet-scale-scores1m-v1'/f'{d}d-w{w:02d}'/'global-development-local.u32.npy')
            for mode in plotting.MODES:
                for case in CASES:
                    a = plotting.array(STUDY/f'{d}d-w{w:02d}'/f'{case}-{mode}-recall.f64.npy'); values[d][w][mode][case] = a
                    np.testing.assert_array_equal(a[local], old_array(d, w, mode, case))
        for mode in plotting.MODES:
            for case in CASES:
                np.testing.assert_allclose(np.concatenate([values[d][w][mode][case] for w in plotting.WINDOWS]).mean(0), summary['means'][str(d)][mode][case], atol=5e-14, rtol=0)
                oldmeans[d][mode][case] = np.concatenate([old_array(d, w, mode, case) for w in plotting.WINDOWS]).mean(0)
    differences = []
    for item in summary['comparisons']:
        differences.append(np.stack([sum(c*values[item['dimension']][w][item['mode']][case] for case, c in item['coefficients'].items()).mean(0) for w in plotting.WINDOWS]))
    delta = np.concatenate(differences, axis=1); np.testing.assert_array_equal(delta, plotting.array(STUDY/'regional-differences.f64.npy'))
    draws = np.array(list(itertools.product(range(4), repeat=4)), np.uint8); boot = delta[draws].mean(1)
    np.testing.assert_array_equal(draws, plotting.array(STUDY/'bootstrap-draws.u8.npy')); np.testing.assert_array_equal(boot, plotting.array(STUDY/'bootstrap-exact-regional.f64.npy'))
    intervals = np.quantile(boot, [.025/72, 1-.025/72], axis=0).T
    for i, item in enumerate(summary['comparisons']):
        np.testing.assert_allclose(differences[i].mean(0), item['difference'], atol=5e-14, rtol=0)
        np.testing.assert_allclose(intervals[i*3:i*3+3], item['family95_intervals'], atol=5e-14, rtol=0)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'svg.fonttype': 'none'})
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.6), sharex=True, sharey=True)
    for i, mode in enumerate(plotting.MODES):
        for j, d in enumerate([2, 3]):
            ax = axes[i, j]
            for case, label, color in zip(CASES, LABELS, COLORS):
                ax.plot([15, 250, 2000], 100*np.asarray(summary['means'][str(d)][mode][case]), 'o-', color=color, label=label, linewidth=1.7)
            ax.set(xscale='log', xticks=[15,250,2000], xticklabels=['15','250','2,000'], ylim=(0,85), title=f"{d}D · {'free' if mode == 'free' else 'references + queries capped'}"); plotting.style(ax)
            if j == 0: ax.set_ylabel('Global source top-15 recovered (%)')
            if i == 1: ax.set_xlabel('Map-neighbor budget B')
    handles, labels = axes[0,0].get_legend_handles_labels(); fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5,.95), ncol=3, fontsize=8, frameon=False)
    fig.suptitle('MONET: expanded global recovery on unchanged maps', y=.995, fontsize=15)
    fig.subplots_adjust(top=.79,bottom=.18,left=.085,right=.98,wspace=.15,hspace=.35)
    fig.text(.085,.04,'128 existing development queries in each of eight fixed regions; exact source truth among 101,076,700 eligible references.\nMaps and query coordinates are unchanged; missing global neighbors earn zero. Descriptive means, with all 72 metrics retained.\nThese are regional views of different candidate populations, not a complete 103M map or a fresh-query confirmation.',fontsize=9,color='#48545c')
    plotting.save(fig,'monet-expanded-global-recovery')
    fig, axes = plt.subplots(2, 2, figsize=(14.6, 9.6), sharey=True)
    for i, mode in enumerate(plotting.MODES):
        for j, d in enumerate([2, 3]):
            ax = axes[i,j]; selected=[next(x for x in summary['comparisons'] if x['dimension']==d and x['mode']==mode and x['effect']==effect) for effect,_ in EFFECTS]
            for k,(color,label) in enumerate([('#24749e','B15'),('#4b9b8b','B250'),('#b07736','B2,000')]):
                means=100*np.array([x['difference'][k] for x in selected]);ci=100*np.array([x['family95_intervals'][k] for x in selected])
                ax.errorbar(means,np.arange(6)+(k-1)*.20,xerr=np.stack([means-ci[:,0],ci[:,1]-means]),fmt='o',color=color,capsize=2,label=label)
            ax.axvline(0,color='#48545c',linewidth=1);ax.set(yticks=np.arange(6),yticklabels=[label for _,label in EFFECTS],ylim=(5.5,-.5),title=f"{d}D · {'free' if mode=='free' else 'references + queries capped'}",xlabel='Change in recovery (percentage points)');plotting.style(ax)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.62,.94),ncol=3,frameon=False)
    fig.suptitle('MONET: all expanded-panel comparisons and retention budgets',y=.99,fontsize=15)
    fig.subplots_adjust(top=.84,bottom=.17,left=.27,right=.98,wspace=.20,hspace=.32)
    fig.text(.08,.035,'Intervals use all 256 resamples of the same four regions and adjustment across the 72-metric family. More queries do not add independent regions.\nThe schedule interaction is diagnostic, with no selection gate. Other screens also require +1 B15 point, broader/cohort retention and regional consistency.\nBoth two-call arms reset annealing and pruning; this does not isolate coordination alone. Original confirmation remains sealed.',fontsize=9,color='#48545c')
    plotting.save(fig,'monet-expanded-global-effects')
    fig,axes=plt.subplots(2,2,figsize=(13.4,8.8),sharey=True)
    for i,mode in enumerate(plotting.MODES):
        for j,d in enumerate([2,3]):
            ax=axes[i,j]
            before=100*np.array([oldmeans[d][mode][case][0] for case in CASES]);after=100*np.array([summary['means'][str(d)][mode][case][0] for case in CASES])
            for k in range(len(CASES)):ax.plot([before[k],after[k]],[k,k],color='#b5bdc3',linewidth=1.5)
            ax.plot(before,np.arange(7),'o',color='#8a959e',label='Original · 16 probes/region');ax.plot(after,np.arange(7),'s',color='#24749e',label='Expanded · 128 queries/region')
            ax.set(yticks=np.arange(7),yticklabels=LABELS,ylim=(6.5,-.5),xlabel='Global-source B15 (%)',title=f"{d}D · {'free' if mode=='free' else 'references + queries capped'}");plotting.style(ax)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.60,.94),ncol=2,frameon=False)
    fig.suptitle('MONET: sensitivity to the number of global probes',y=.99,fontsize=15)
    fig.subplots_adjust(top=.82,bottom=.18,left=.21,right=.98,wspace=.20,hspace=.36)
    fig.text(.08,.035,'Point means only, with no intervals on this figure. The expanded set contains the original probes; old truth and scores replay exactly.\nEach dimension still has four fixed regions. Regional quality on these queries was already exposed; this is a measurement expansion, not fresh validation.\nAll seven fixed maps are shown. The separate 72-metric paired family supplies uncertainty and diagnostic decisions.',fontsize=9,color='#48545c')
    plotting.save(fig,'monet-expanded-global-sampling')
    write(OUT/'figure-data.json', {'study':summary,'audit':audited,'original16probe_means':{str(d):{m:{c:a.tolist() for c,a in v.items()} for m,v in modes.items()} for d,modes in oldmeans.items()}})
    write(OUT/'bindings.json',plotting.BINDINGS)
    write(OUT/'summary.json',{'status':'complete','utc':now(),'seconds_including_queue':time.monotonic()-tick,'all_means_72metrics_256resamples_and_old_panel_parity_replayed':True,'figures':3,'bound_artifacts':len(plotting.BINDINGS),'bindings_sha256':sha(OUT/'bindings.json'),'files':{p.name:sha(p) for p in OUT.iterdir() if p.suffix in ['.png','.svg'] or p.name=='figure-data.json'},'visual_review':'pending','new_quality_computation_or_confirmation':False,'production_promotion':False})


if __name__ == '__main__':
    with threadpool_limits(limits=2): run()
