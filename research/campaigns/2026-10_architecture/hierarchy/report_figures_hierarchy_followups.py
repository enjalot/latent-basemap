"""Audited mechanism, graph-boundary and 3D strength-response figures."""
import os
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, checked, guard, now, read, sha, write
from audit_comparisons import controls

OUT = H/'report-figures-hierarchy-followups-v2'
BINDINGS = {}
WINDOWS = [0, 4, 8, 12]
CASES = ['graph_block', 'block_full_unit', 'full_unit', 'whole200k']
MODES = ['free', 'bothcap']
PANELS = ['regional1m', 'global']
COLORS = ['#793d91', '#b07736', '#24749e', '#8a959e']
LABELS = ['Source-graph blocks · 1M', 'Geometric blocks · 1M', 'Whole continuation · 1M', 'Whole control · 200K']


def check(): guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def bind(path, expected=None):
    check(); value = sha(path)
    if expected is not None: assert value == expected
    BINDINGS[str(path)] = value


def array(path): bind(path); return np.load(path)


def wait(folder):
    while not (folder/'terminal.json').exists(): check(); time.sleep(5)
    terminal = read(folder/'terminal.json'); bind(folder/'terminal.json'); assert terminal['status'] == 'complete'
    bind(folder/'summary.json', terminal['summary_sha256']); return read(folder/'summary.json')


def style(ax):
    ax.spines[['top', 'right']].set_visible(False); ax.grid(axis='y', alpha=.18); ax.set_axisbelow(True)


def save(fig, name):
    for extension in ['png', 'svg']: fig.savefig(OUT/f'{name}.{extension}', dpi=160, facecolor='white')
    plt.close(fig)


def mechanism():
    folder = H/'monet-fit-insertion-diagnostic-v1'; summary = wait(folder)
    audited = wait(H/'monet-fit-insertion-audit-v1'); dose = wait(H/'monet-insertion-dose-v1'); da = wait(H/'monet-insertion-dose-audit-v1')
    assert audited['all108metrics_and256regional_draws_reproduced'] and not audited['placement_loss_leads']
    assert not dose['experiment_executed'] and da['conditional_skip_reproduced']
    panels = ['uniform1m_training', 'inner_outer_core_training']; values = {d: {} for d in [2, 3]}
    for d in [2, 3]:
        for w in WINDOWS:
            values[d][w] = {}
            for panel in panels:
                values[d][w][panel] = {}
                for name in summary['means'][str(d)][panel]:
                    values[d][w][panel][name] = array(folder/f'{d}d-w{w:02d}'/f'{panel}-{name}-recall.f64.npy')
        for panel in panels:
            for name, mean in summary['means'][str(d)][panel].items():
                np.testing.assert_allclose(np.concatenate([values[d][w][panel][name] for w in WINDOWS]).mean(0), mean, atol=5e-14, rtol=0)
    regional = []
    for item in summary['comparisons']:
        regional.append(np.stack([sum(c*values[item['dimension']][w][item['panel']][name] for name, c in item['coefficients'].items()).mean(0) for w in WINDOWS]))
    delta = np.concatenate(regional, axis=1); np.testing.assert_array_equal(delta, array(folder/'regional-differences.f64.npy'))
    boot = array(folder/'bootstrap-exact-regional.f64.npy'); ci = np.quantile(boot, [.025/108, 1-.025/108], axis=0).T
    for i, item in enumerate(summary['comparisons']):
        np.testing.assert_allclose(regional[i].mean(0), item['difference'], atol=5e-14, rtol=0)
        np.testing.assert_allclose(ci[3*i:3*i+3], item['family95_intervals'], atol=5e-14, rtol=0)
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 6.6), sharey=True)
    for ax, d in zip(axes, [2, 3]):
        for j, (case, color, label) in enumerate([('full_unit', '#24749e', 'Whole 1M'), ('block_full_unit', '#793d91', 'Geometric blocks · 1M')]):
            item = next(x for x in summary['comparisons'] if x['dimension'] == d and x['panel'] == 'inner_outer_core_training' and x['effect'] == 'fitted_minus_reinserted' and x['case'] == case)
            means = 100*np.asarray(item['difference']); intervals = 100*np.asarray(item['family95_intervals']); y = np.arange(3)+(j-.5)*.18
            ax.errorbar(means, y, xerr=np.stack([means-intervals[:, 0], intervals[:, 1]-means]), fmt='o', color=color, capsize=3, label=label)
        ax.axvline(0, color='#48545c', linewidth=1)
        ax.plot(2, -.3, marker='v', color='#b07736', markersize=7); ax.annotate('B15 follow-up trigger', (2, -.3), xytext=(0, 15), textcoords='offset points', ha='center', fontsize=8, color='#855522')
        ax.set(yticks=range(3), yticklabels=['B15', 'B250', 'B2,000'], title=f'{d}D · core training probes', xlabel='Fitted − reinserted recovery (percentage points)', ylim=(2.5, -.9)); style(ax)
    handles, labels = axes[0].get_legend_handles_labels(); fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5,.91), ncol=2, frameon=False)
    fig.suptitle('MONET: insertion loss is smaller than the preset follow-up trigger', y=.98, fontsize=15)
    fig.subplots_adjust(top=.76, bottom=.25, left=.085, right=.98, wspace=.18)
    fig.text(.085,.055,'Four fixed 1M regions per dimension; 128 core training probes per region. Points participated in the original fit.\nSelf is excluded from truth, map rankings and reinsertion references. This is a transductive mechanism diagnostic.\nIntervals use the complete 108-metric family and all 256 regional resamples. Neither whole-map B15 gap reaches 2 points;\nthe conditional 100/400/1,600-update experiment was not executed. Broader recovery often favors reinsertion.', fontsize=9, color='#48545c')
    save(fig, 'monet-fit-versus-insertion')
    return summary


def graph_maps():
    folder = H/'monet-graph-core-maps-v1'; summary = wait(folder); audited = wait(H/'monet-graph-core-map-audit-v1')
    partition = wait(H/'monet-graph-partition-v2'); wait(H/'monet-graph-partition-audit-v2')
    assert summary['experiment_executed'] and audited['all72metrics_and256regional_draws_reproduced']
    values = {d: {} for d in [2, 3]}
    for d in [2, 3]:
        for w in WINDOWS:
            values[d][w] = {m: {p: {} for p in PANELS} for m in MODES}
            for mode in MODES:
                for panel in PANELS:
                    for case in CASES: values[d][w][mode][panel][case] = array(folder/f'{d}d-w{w:02d}'/f'{case}-{mode}-{panel}-recall.f64.npy')
        for mode in MODES:
            for panel in PANELS:
                for case in CASES:
                    np.testing.assert_allclose(np.concatenate([values[d][w][mode][panel][case] for w in WINDOWS]).mean(0), summary['means'][str(d)][mode][panel][case], atol=5e-14, rtol=0)
    regional = []
    for item in summary['comparisons']:
        regional.append(np.stack([sum(c*values[item['dimension']][w][item['mode']][item['panel']][name] for name, c in item['coefficients'].items()).mean(0) for w in WINDOWS]))
    np.testing.assert_array_equal(np.concatenate(regional, axis=1), array(folder/'regional-differences.f64.npy'))
    boot = array(folder/'bootstrap-exact-regional.f64.npy'); ci = np.quantile(boot, [.025/72, 1-.025/72], axis=0).T
    for i, item in enumerate(summary['comparisons']):
        np.testing.assert_allclose(regional[i].mean(0), item['difference'], atol=5e-14, rtol=0)
        np.testing.assert_allclose(ci[3*i:3*i+3], item['family95_intervals'], atol=5e-14, rtol=0)
    records = partition['regions']; labels = [f"{r['dimension']}D · w{r['window']:02d}" for r in records]; y = np.arange(8)
    fig, axes = plt.subplots(1, 2, figsize=(13, 7.4))
    for offset, key, label, color in [(-.14, 'geometry', 'Geometric cores', '#b07736'), (.14, 'source_graph', 'Source-graph cores', '#793d91')]:
        axes[0].barh(y+offset, [100*r[key]['weighted_cut_fraction'] for r in records], height=.26, label=label, color=color)
    axes[0].set(yticks=y, yticklabels=labels, xlabel='Parent affinity crossing core boundaries (%)', title='Training graph: lower cut in 7 of 8 regions'); axes[0].invert_yaxis(); axes[0].legend(frameon=False, fontsize=9, loc='upper center', bbox_to_anchor=(.5, 1.20), ncol=2); style(axes[0])
    for panel, marker, color, label in [('regional1m', 'o', '#24749e', '1M regional truth · 128 queries/region'), ('global', 's', '#793d91', 'Global truth · 16 probes/region')]:
        changes = [100*(values[r['dimension']][r['window']]['free'][panel]['graph_block']-values[r['dimension']][r['window']]['free'][panel]['block_full_unit'])[:, 0].mean() for r in records]
        axes[1].plot(changes, y, marker, color=color, label=label)
    axes[1].axvline(0, color='#48545c', linewidth=1); axes[1].set(yticks=y, yticklabels=labels, xlabel='Source-graph − geometric block B15 (points)', title='Unseen queries: measure the consequence'); axes[1].invert_yaxis(); axes[1].legend(frameon=False, fontsize=8, loc='upper center', bbox_to_anchor=(.5, 1.20)); style(axes[1])
    fig.suptitle('MONET: better graph boundaries must earn a map-fidelity benefit', y=.98, fontsize=15)
    fig.subplots_adjust(top=.77, bottom=.22, left=.10, right=.98, wspace=.38)
    fig.text(.10,.05,'Four size-matched cores per region; same parent, float affinities, full context, update budget and 100-update insertion.\nLeft: 17.22% lower mean cut; 23.97% / 9.07% by dimension. Right: per-region point changes in the free view, no region-wise intervals.\nTraining cut is not map recall. All regions remain included; the full 72-metric family determines diagnostic gates.', fontsize=9, color='#48545c')
    save(fig, 'monet-graph-boundaries-and-fidelity')
    for panel, title, name in [('regional1m', 'regional 1M source truth', 'monet-graph-core-regional-recovery'), ('global', 'global source truth', 'monet-graph-core-global-recovery')]:
        fig, axes = plt.subplots(2, 2, figsize=(12.3, 8.4), sharex=True, sharey=True)
        for i, mode in enumerate(MODES):
            for j, d in enumerate([2, 3]):
                ax = axes[i, j]
                for case, label, color in zip(CASES, LABELS, COLORS): ax.plot([15, 250, 2000], 100*np.asarray(summary['means'][str(d)][mode][panel][case]), 'o-', color=color, label=label, linewidth=1.8)
                ax.set(xscale='log', xticks=[15, 250, 2000], xticklabels=['15', '250', '2,000'], ylim=(0, 85), title=f"{d}D · {'free' if mode == 'free' else 'references + queries capped'}"); style(ax)
                if j == 0: ax.set_ylabel('Source top-15 recovered (%)')
                if i == 1: ax.set_xlabel('Map-neighbor budget B')
        handles, labels = axes[0, 0].get_legend_handles_labels(); fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5,.94), ncol=2, frameon=False, fontsize=9)
        fig.suptitle('MONET graph-core control: '+title, y=.995, fontsize=15)
        fig.subplots_adjust(top=.80, bottom=.18, left=.085, right=.98, wspace=.15, hspace=.35)
        fig.text(.085,.045,'Four fixed regions per dimension; identical development queries and source truth across methods.\nMissing source neighbors receive zero credit. Means are descriptive; the registered 72-metric family includes all comparisons.\nThese are regional views, not a consistent full 103M map. Both caps use radius 5 in the same native-derived frame.', fontsize=9, color='#48545c')
        save(fig, name)
    return summary, partition


def openalex_values(folder):
    columns = []
    for panel, budgets in [('original250k', [15, 250, 2000]), ('density2m', [15, 250, 2000, 16000])]:
        p = folder/panel; bind(p/'score.json'); record = read(p/'score.json'); recall = array(p/'recall.f64.npy'); continuity = array(p/'continuity.f64.npy')
        columns.extend(recall[:, record['budgets'].index(k)] for k in budgets); columns.append(continuity)
    return np.column_stack(columns)


def strength():
    folder = H/'openalex-3d-strength-v1'; summary = wait(folder); audited = wait(H/'openalex-3d-strength-audit-v1')
    assert audited['all45metrics_and100000paired_draws_reproduced'] and summary['selected_candidate'] is None
    cases = ['weight025', 'weight050', 'weight075', 'selected085', 'local100']; weights = np.array([.25, .50, .75, .85, 1.])
    values = {'selected': openalex_values(controls(3)['selected'][1])}
    for case in cases: values[case] = openalex_values((H/'openalex-full3d-scores-v2' if case in ['selected085', 'local100'] else folder)/'scores'/case)
    for case, a in values.items(): np.testing.assert_allclose(a.mean(0), summary['means'][case], atol=5e-14, rtol=0)
    delta = np.concatenate([values[case]-values['selected'] for case in cases], axis=1); np.testing.assert_array_equal(delta, array(folder/'differences.f64.npy'))
    boot = array(folder/'bootstrap.f64.npy'); intervals = np.quantile(boot, [.025/45, 1-.025/45], axis=0).T
    for i, item in enumerate(summary['comparisons']):
        np.testing.assert_allclose(delta[:, i*9:i*9+9].mean(0), item['difference'], atol=5e-14, rtol=0)
        np.testing.assert_allclose(intervals[i*9:i*9+9], item['family95_intervals'], atol=5e-14, rtol=0)
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.5), sharex=True)
    for ax, metric, title in zip(axes.ravel(), [0, 4, 2, 7], ['250K references · B15', '2M references · B15', '250K references · B2,000', '2M references · B16,000']):
        means = 100*np.array([c['difference'][metric] for c in summary['comparisons']]); ci = 100*np.array([c['family95_intervals'][metric] for c in summary['comparisons']])
        ax.errorbar(weights*100, means, yerr=np.stack([means-ci[:, 0], ci[:, 1]-means]), fmt='o-', color='#24749e', capsize=3, label='All queries · adjusted intervals')
        seams = 100*np.array([c['boundary_differences']['seam'][metric] for c in summary['comparisons']]); ax.plot(weights*100, seams, 's:', color='#b07736', label='374 boundary queries · means')
        ax.axhline(0, color='#48545c', linewidth=.8); ax.axhline(.5 if metric in [0,4] else -.5, color='#8a959e', linestyle='--', linewidth=1, label='Primary gain / retention threshold')
        ax.set(title=title, ylabel='Change from incumbent (points)', xticks=weights*100, xticklabels=['25', '50', '75', '85', '100']); style(ax)
    for ax in axes[1]: ax.set_xlabel('Local map weight (%)')
    handles, labels = axes[0,0].get_legend_handles_labels(); fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5,.94), ncol=2, frameon=False, fontsize=8)
    fig.suptitle('OpenAlex 3D: the strength–retention response', y=.995, fontsize=15)
    fig.subplots_adjust(top=.80, bottom=.18, left=.085, right=.98, wspace=.25, hspace=.35)
    fig.text(.085,.04,'5,000 exposed development queries; same full 128-window local map and incumbent, constant weights for references and queries.\nThree new strengths plus existing 85% / 100% endpoints; one 45-metric family, 100,000 paired resamples. Boundary means have no intervals.\nAll broader/cohort/boundary guards are also required. This diagnostic does not select a new weight or reopen the failed 85% confirmation.', fontsize=9, color='#48545c')
    save(fig, 'openalex-3d-strength-response')
    return summary


def run():
    start = time.monotonic(); plan = read(H/'report-figures-hierarchy-followups-intent-v2.json'); write(OUT/'contract.json', plan)
    for p, d in plan['input_sha256'].items(): bind(p, d)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'svg.fonttype': 'none'})
    mechanism_data = mechanism(); write(OUT/'progress.json', {'status': 'mechanism_figure_ready', 'utc': now()})
    strength_data = strength(); write(OUT/'progress.json', {'status': 'mechanism_and_strength_figures_ready', 'utc': now()})
    graph_data, partition_data = graph_maps()
    write(OUT/'figure-data.json', {'mechanism': mechanism_data, 'strength': strength_data, 'graph_maps': graph_data, 'partitions': partition_data})
    write(OUT/'bindings.json', BINDINGS)
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds_including_queue': time.monotonic()-start,
          'all_plotted_means_and_intervals_replayed': True, 'figures': 5,
          'bound_artifacts': len(BINDINGS), 'bindings_sha256': sha(OUT/'bindings.json'),
          'files': {p.name: sha(p) for p in OUT.iterdir() if p.suffix in ['.png', '.svg'] or p.name == 'figure-data.json'},
          'visual_review': 'pending', 'new_quality_computation_or_confirmation': False, 'production_promotion': False,
          'scope': 'Five figure pairs from independently audited full study results. Training cut, transductive probes, unseen development and original confirmation decisions remain distinct.'})


if __name__ == '__main__':
    with threadpool_limits(limits=2): run()
