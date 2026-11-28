"""Audited full3D failure and the prespecified second2D seed, without new quality."""
import os
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, checked, guard, now, read, sha, write
from audit_comparisons import controls

OUT = H/'report-figures-openalex-followups-v1'
BINDINGS = {}
LABELS = ['250K · B15', '250K · B250', '250K · B2,000', '250K · continuity',
          '2M · B15', '2M · B250', '2M · B2,000', '2M · B16,000', '2M · continuity']


def check(): guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def bound(path, expected=None):
    check(); digest = sha(path)
    if expected is not None: assert digest == expected
    BINDINGS[str(path)] = digest


def metrics(folder):
    columns = []
    for panel, budgets in [('original250k', [15, 250, 2000]), ('density2m', [15, 250, 2000, 16000])]:
        p = folder/panel; rec = read(p/'score.json'); bound(p/'score.json')
        bound(p/'recall.f64.npy', rec['recall_sha256']); bound(p/'continuity.f64.npy', rec['continuity_sha256'])
        recall = np.load(p/'recall.f64.npy'); cont = np.load(p/'continuity.f64.npy')
        assert len(recall) == len(cont) == 5000
        columns.extend(recall[:, rec['budgets'].index(b)] for b in budgets); columns.append(cont)
    return np.column_stack(columns)


def style(ax):
    ax.spines[['top', 'right']].set_visible(False); ax.grid(axis='y', alpha=.18); ax.set_axisbelow(True)


def save(fig, name):
    for extension in ['png', 'svg']: fig.savefig(OUT/f'{name}.{extension}', dpi=160, facecolor='white')
    plt.close(fig)


def forest(ax, comparison, title):
    mean = 100*np.asarray(comparison['difference']); ci = 100*np.asarray(comparison['family95_intervals'])
    assert np.all(ci[:, 0] <= mean) and np.all(mean <= ci[:, 1])
    ax.errorbar(mean, np.arange(9), xerr=np.stack([mean-ci[:, 0], ci[:, 1]-mean]), fmt='o',
                color='#24749e', capsize=3, markersize=4)
    ax.axvline(0, color='#48545c', linewidth=1); ax.axhline(3.5, color='#bbb', linewidth=.7)
    ax.set(yticks=np.arange(9), yticklabels=LABELS, title=title, xlabel='Change (percentage points)'); ax.invert_yaxis(); style(ax)


def run():
    start = time.monotonic(); plan = read(H/'report-figures-openalex-followups-intent-v1.json'); write(OUT/'contract.json', plan)
    for path, digest in plan['input_sha256'].items(): checked(path, digest); BINDINGS[path] = digest
    fullroot = H/'openalex-full3d-scores-v2'; seedroot = H/'openalex-secondary-seed-scores-v1'
    full = read(fullroot/'summary.json'); seed = read(seedroot/'summary.json')
    audit3 = read(H/'openalex-3d-audit-v3/summary.json'); audit2 = read(H/'openalex-secondary-seed-audit-v1/summary.json')
    assert audit3['all_gates_reproduced'] and not audit3['full3D_development_screen_passed']
    assert audit2['all_gates_reproduced'] and audit2['development_screen_passed'] and audit2['point_estimate_stability_passed']
    vals3 = {case: metrics(folder) for case, (_, folder) in controls(3).items()}
    vals3.update({case: metrics(fullroot/'scores'/case) for case in ['selected085', 'local100']})
    vals2 = {'selected': metrics(controls(2)['selected'][1]),
             'primary_seed': metrics(H/'openalex-placement-mix-v1/scores/selected085'),
             'secondary_seed': metrics(seedroot/'scores/secondary_seed')}
    for root, summary, values in [(fullroot, full, vals3), (seedroot, seed, vals2)]:
        for case, a in values.items(): np.testing.assert_allclose(a.mean(0), summary['means'][case], atol=5e-14, rtol=0)
        candidate = 'selected085' if root == fullroot else 'secondary_seed'
        delta = np.concatenate([values[candidate]-values[r['control']] for r in summary['comparisons']], axis=1)
        bound(root/'differences.f64.npy'); bound(root/'bootstrap.f64.npy')
        np.testing.assert_array_equal(delta, np.load(root/'differences.f64.npy'))
        m = summary['family_size']; ci = np.quantile(np.load(root/'bootstrap.f64.npy'), [.025/m, 1-.025/m], axis=0).T
        for j, r in enumerate(summary['comparisons']):
            np.testing.assert_allclose(delta[:, j*9:j*9+9].mean(0), r['difference'], atol=5e-14, rtol=0)
            np.testing.assert_allclose(ci[j*9:j*9+9], r['family95_intervals'], atol=5e-14, rtol=0)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'svg.fonttype': 'none'})
    cases = ['native', 'affine4M', 'selected', 'selected085']
    labels = ['Native neural map', '4M affine placement', 'Incumbent conditional placement', '85% local / 15% incumbent']
    colors = ['#8a959e', '#b07736', '#24749e', '#793d91']
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.8), sharey=True)
    for ax, ids, budgets, name in zip(axes, [[0, 1, 2], [4, 5, 6, 7]], [[15, 250, 2000], [15, 250, 2000, 16000]], ['250K references', '2M references']):
        for case, label, color in zip(cases, labels, colors):
            ax.plot(budgets, 100*np.asarray(full['means'][case])[ids], 'o-', color=color, linewidth=2, label=label)
        ax.set(xscale='log', xticks=budgets, xticklabels=[f'{v:,}' for v in budgets], ylim=(0, 85),
               title=name, xlabel='Map-neighbor budget B'); style(ax)
    axes[0].set_ylabel('Source top-15 recovered (%)')
    fig.suptitle('OpenAlex 3D: tighter neighborhoods, lower broad recovery', y=.98, fontsize=15)
    handles, names = axes[0].get_legend_handles_labels(); fig.legend(handles, names, loc='upper center', bbox_to_anchor=(.5,.92), ncol=2, frameon=False, fontsize=9)
    fig.subplots_adjust(top=.73, bottom=.23, left=.07, right=.98, wspace=.14)
    fig.text(.07,.055,'5,000 unchanged development queries; full 128-window recipe. Means use identical query/reference roles.\nThe 85% local candidate fails broader, cohort and boundary retention. No fresh 3D confirmation is admitted.',fontsize=9,color='#48545c')
    save(fig,'openalex-3d-development-recovery')

    primary = full['comparisons'][0]; assert primary['control'] == 'selected'
    fig, axes = plt.subplots(1,2,figsize=(13.2,7.1))
    forest(axes[0], primary, 'All 5,000 queries · family-adjusted intervals')
    ax = axes[1]
    for cohort, color, label in [('seam','#b07736','374 boundary queries'),('interior','#24749e','4,626 interior queries')]:
        ax.plot(100*np.asarray(primary['boundary_differences'][cohort]),np.arange(9),'o',color=color,label=label)
    ax.axvline(0,color='#48545c',linewidth=1); ax.axvline(-1,color='#b07736',linestyle=':',linewidth=1,label='Boundary retention floor: −1 point')
    ax.axhline(3.5,color='#bbb',linewidth=.7); ax.set(yticks=np.arange(9),yticklabels=LABELS,title='Boundary breakdown · point changes',xlabel='Change (percentage points)'); ax.invert_yaxis(); style(ax)
    ax.legend(loc='lower right',fontsize=8,frameon=False)
    fig.suptitle('OpenAlex 3D: why the fixed recipe fails its retention screen',y=.98,fontsize=15)
    fig.subplots_adjust(top=.88,bottom=.20,left=.14,right=.98,wspace=.55)
    fig.text(.14,.045,'Change from the incumbent. Left: registered 27-metric family, 100,000 paired query resamples.\nRight: native-route boundary rule fixed in advance; no subgroup confidence intervals. Continuity is shown on a 0–100 scale.\nOriginal B2000 falls 1.101 points; dense B16000 falls 0.917, exceeding the 0.5-point mean retention tolerance.',fontsize=9,color='#48545c')
    save(fig,'openalex-3d-development-change')

    fig, axes = plt.subplots(1,2,figsize=(13.2,7.1))
    forest(axes[0],seed['comparisons'][0],'Second seed − incumbent')
    forest(axes[1],seed['comparisons'][1],'Second seed − primary seed')
    fig.suptitle('OpenAlex 2D: the prespecified second seed repeats the gain',y=.98,fontsize=15)
    fig.subplots_adjust(top=.88,bottom=.20,left=.14,right=.98,wspace=.55)
    fig.text(.14,.045,'5,000 original development queries, not the fresh confirmation panel. Registered 18-metric family, 100,000 paired resamples.\nTight gains and point/cohort/boundary retention pass against the incumbent. Point stability passes against the primary seed;\nstatistical noninferiority is not established. No best-seed selection or fresh-query tuning.',fontsize=9,color='#48545c')
    save(fig,'openalex-2d-second-seed-change')
    write(OUT/'figure-data.json', {'full3D': {'means':full['means'],'comparisons':full['comparisons'],'boundary_counts':full['boundary_counts']},
                                  'second2Dseed':{'means':seed['means'],'comparisons':seed['comparisons']}})
    write(OUT/'bindings.json',BINDINGS)
    write(OUT/'summary.json',{'status':'complete','utc':now(),'seconds':time.monotonic()-start,
          'all_plotted_means_and_intervals_replayed':True,'bound_artifacts':len(BINDINGS),'bindings_sha256':sha(OUT/'bindings.json'),
          'files':{p.name:sha(p) for p in OUT.iterdir() if p.suffix in ['.png','.svg'] or p.name=='figure-data.json'},
          'visual_review':'pending','new_quality_or_confirmation_opened':False,'production_promotion':False,
          'scope':'Three figure pairs from independently audited existing results; raw query metrics and stored bootstrap quantiles reproduced. Development and confirmation scopes remain separate.'})


if __name__ == '__main__':
    with threadpool_limits(limits=2): run()
