"""Report fitted-panel attainability separately from unseen-query utility."""
from .common import *
from . import free_panel
import csv
import numpy as np


def label(c):
    if c['kind']=='free':return f"Free {c['dimension']}D (fitted panel)"
    return f"Neural {c['training_n']//1000000}M / w{c['width']} / {c['dimension']}D"


def plot(records,ds):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
    for p,r in records:
        c=r['cell'];style='--' if c['kind']=='free' else '-';name=label(c)
        axes[0].plot([15,250,2000],[100*r['profile']['budgets'][b]['mean_recall'] for b in ['B15','B250','B2000']],marker='o',ls=style,label=name)
        a=np.array(r['scale_estimates']['mean']).reshape(5,4)
        axes[1].plot(r['ks'],a[:,1],marker='o',ls=style,label=name)
    axes[0].set_xlabel('Candidate budget');axes[0].set_ylabel('Recovery of source top 15 (%)')
    axes[1].set_xlabel('Neighborhood size');axes[1].set_ylabel('RNX (chance corrected)')
    for ax in axes:ax.set_xscale('log');ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.suptitle(ds.title()+': fitted free coordinates and existing neural maps\n1,024 queries within the same 16,384 alignment-fit points; information and fit recipes differ')
    p=DOCS/'figures'/f'free-panel-{ds}.svg';fig.savefig(p);plt.close(fig);return bind(p)


def refresh():
    reg=read(free_panel.REG);reports=[(p,read(p)) for p in sorted((ROOT/'reports').glob('free-panel-score-*-v2.json')) if read(p).get('status')=='complete']
    contrasts=[(p,read(p)) for p in sorted((ROOT/'reports').glob('free-panel-contrast-*-v2.json')) if read(p).get('status')=='complete']
    byid={r['cell']['id']:r for p,r in reports};pairs={r['id']:r for p,r in contrasts}
    graph=[(p,read(p)) for p in sorted((ROOT/'reports').glob('free-panel-graph-*-v1.json'))]
    fits=[(p,read(p)) for p in sorted((ROOT/'data').glob('*/free-panel-d*-v1/fit.json'))]
    sp=ROOT/'free-panel-report-state.json';previous=read(sp) if sp.exists() else {};seen=previous.get('seen',[]);new=[(p,r) for p,r in reports+contrasts if str(p) not in seen];figures=dict(previous.get('figures',{}))
    for ds in ['monet','openalex']:
        if any(r.get('cell',{}).get('dataset')==ds for p,r in new):figures[ds]=plot([(p,r) for p,r in reports if r['cell']['dataset']==ds],ds)
    lines=['# What geometry can free coordinates attain on a small fixed panel?','',f'Updated {now()}. [Campaign](README.md) · [Unseen-query scale profiles](multiscale-report.md) · [Native insertion](native-baseline-report.md)','',
        f'**{sum(r.get("status")=="complete" for p,r in graph)}/2 source graphs, {len(fits)}/4 free-coordinate fits, {len(reports)}/14 endpoint profiles and {len(contrasts)}/12 matched contrasts complete.** This exploratory U4 continuation was registered after earlier 2D outcomes were exposed. It does not use confirmation.','',
        'The original scorer rejected the unsigned-versus-signed stable-ID hash before producing any endpoint outcome. Twelve failed scoring attempts remain charged. A separately registered v2 repair canonicalizes the same IDs to signed int64 and requires synthetic unsigned-format and real-panel identity/B15-parity controls before scoring. Source graphs, all four fits, query roles, metrics and contrast roster are unchanged.','',
        'The free-coordinate layouts fit the existing 16,384-point alignment-fit panel, including all 1,024 queries scored here. The neural maps were trained on their original separate A supports; these panel points were absent from neural gradients, although the alignment-fit role has already served transform fitting and timing diagnostics. A free-versus-neural gap therefore compares fitted panel geometry under different information, targets and optimization budgets. It does not isolate architecture or measure free-layout generalization.','',
        'Each space has one exact FP64 cosine source graph with 15 nonself neighbors. Chosen graph distances are cast to FP32 for pinned UMAP0.6.0. Both native dimensions use 200 epochs, spectral initialization, seed42, five negatives, a 1,638-entry rank range and the same graph. The actual optimizer initialization is retained. No layout, seed or parameter sweep selects the reported outcome.','',
        'The exact pinned local implementation uses Adam, learning rate1.0, repulsion strength1.0 and adaptive rank-window negative-force scaling (128 audit samples; prior(range/n)^0.75; adaptation through the first half). Graph-neighbor exclusion is disabled. Both dimensions share this policy, while their geometry, actual adaptive negatives and forces can differ. The outcomes therefore concern this complete dimension-dependent recipe, not classic uniform-negative UMAP. [Source-verified defaults]('+str(ROOT/'reports/native-layout-pinned-defaults-v1.json')+') (gsv).','',
        '## Complete endpoint roster','',
        '| Space | Layout | B15 / B250 / B2000 recovery (%) | Zero B15 (%) | Median budget for 50% / p90 budget for 90% |','|---|---|---|---:|---|']
    for c in reg['cells']:
        r=byid.get(c['id'])
        if r:
            s=r['profile'];q=s['inverse_budget']['quantiles'];vals=' / '.join(f"{100*s['budgets'][b]['mean_recall']:.3f}" for b in ['B15','B250','B2000'])
            lines.append(f"| {c['dataset']} | {label(c)} | {vals} | {100*s['zero_recovery_fraction'][0]:.2f} | {q[1][2]:.1f} / {q[2][4]:.1f} |")
        else:lines.append(f"| {c['dataset']} | {label(c)} | Pending / unresolved | — | — |")
    lines+=['','Every source artifact retains all six fixed/fractional candidate budgets, lower/median/upper recovery tails, zero fractions, source coverage/excluded mass, false-neighbor distance excess and five inverse-budget distributions. All queries have 16,383 eligible references after stable-identity self exclusion. Complete source and map boundary ties receive fractional credit. B15 is checked against the independent panel QNX15 calculation.','',
        '| Space | Layout | QNX15 / T15 / C15 | RNX15 / RNX4096 | Exact coordinate collision fraction | Source/map15-radius Spearman |','|---|---|---|---|---:|---:|']
    for p,r in reports:
        a=np.array(r['scale_estimates']['mean']).reshape(5,4);d=r['density'];rho=d['source_map15_radius_spearman'];rr='undefined' if rho is None else f'{rho:.4f}'
        lines.append(f"| {r['cell']['dataset']} | {label(r['cell'])} | {a[0,0]:.4f} / {a[0,2]:.4f} / {a[0,3]:.4f} | {a[0,1]:.4f} / {a[-1,1]:.4f} | {d['coordinate_collision_fraction']:.6f} | {rr} |")
    lines+=['','The full scale profile retains QNX, RNX, trustworthiness, continuity and per-query distance-rank correlation at K=15/64/256/1024/4096. Source/map radius association and exact coordinate collisions describe panel density only; neither establishes metric-distance preservation or catalog behavior.']
    for ds in figures:lines+=['',f'![{ds} fitted-panel profiles](figures/free-panel-{ds}.svg)']
    lines+=['','## Frozen paired comparisons','',
        'Changes below are after minus before on identical query/family/reference identities. Free16D minus free2D compares output dimension within this transductive recipe. Free minus neural uses different fitted information and is an attainable comparator. Positive recovery change is better; negative zero fractions or inverse budgets are better.','',
        '| Comparison | B15 change (percentage points; conditional 95% interval) | B250 | B2000 |','|---|---|---|---|']
    def effect(v,j):
        ci=v['ci95_percentile'][j];return f"{100*v['mean'][j]:+.3f} [{100*ci[0]:+.3f}, {100*ci[1]:+.3f}]"
    rows=[]
    for c in reg['comparisons']:
        r=pairs.get(c['id'])
        lines.append('| '+c['id']+' | '+(' | '.join(effect(r['quality_effects'],j) for j in range(3)) if r else 'Pending / unresolved | — | —')+' |')
        if r:
            for kind,names,v in [('quality',r['feature_order'],r['quality_effects']),('scale',[f'K{k}:{m}' for k in r['ks'] for m in r['scale_metric_order']],r['scale_effects'])]:
                for j,name in enumerate(names):rows.append(dict(comparison=c['id'],dataset=c['dataset'],kind=kind,feature=name,mean_change=v['mean'][j],ci95_low=v['ci95_percentile'][j][0],ci95_high=v['ci95_percentile'][j][1]))
    cp=DOCS/'free-panel-effects.csv'
    if rows:
        with cp.open('w',newline='') as out:w=csv.DictWriter(out,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        lines+=['','[All registered paired effects](free-panel-effects.csv) include six recovery/zero axes, five mean inverse budgets, source-distance excess and every scale metric.']
    lines+=['','## Validity, meaning, cost and remaining questions','',
        'Validity checks bind exact roles and canonical vectors, test self exclusion, stable source ties and flat-map fractional/inverse behavior, witness source-graph arithmetic independently, capture actual initialization and require finite output. The inherited multiscale qualification tests tie integration, chance correction and trustworthiness/continuity.','',
        'Mechanism: a better fitted2D panel layout would show that this neural projection falls below attainable geometry for these points. It would leave target, optimization, network capacity and generalization explanations open. A 16D benefit adds an output-dimension tradeoff within the tested recipe. A weak free layout is a recipe-specific result, not an impossibility theorem.','',
        'Utility is limited to this fixed panel. Coordinates are fitted state, not a reusable inference model or a catalog service. Conditional 2,000-query-family intervals omit fitting, panel-draw and simultaneous uncertainty; the fitted queries are not independent generalization tests. **Promotion is not assessed.**','',
        'Costs: this continuation reserves at most 22.5 CPU-core hours including controllers, no new GPU hours and about 0.10 GiB retained output. Actual failed and successful stages enter campaign accounting. Graph construction uses a 64-row cost pilot; cost rejection leaves the cell unresolved. The 36-hour deadline and earlier fit/work cutoffs remain unchanged.','',
        '| Space / dimension | Native fit seconds | Total fit-stage seconds including preparation |','|---|---:|---:|']
    for p,r in fits:lines.append(f"| {r['dataset']} / {r['dimension']}D | {r['fit_seconds']:.2f} | {r['elapsed_seconds']:.2f} |")
    lines+=['','The distinguishing next observation would be a separately registered teacher/student fit or out-of-sample insertion test that controls the training information more closely. The current experiment does not complete either question.','',f'- [Frozen registration]({free_panel.REG}) (gsv).',f'- [Canonical-ID scorer repair]({ROOT/"registrations/U4-free-panel-scoring-v2.json"}) (gsv).']
    for p,r in graph+fits+reports+contrasts:lines.append(f'- [{p.stem}]({p}) (gsv): source bindings, numerical outcomes and costs.')
    (DOCS/'free-panel-report.md').write_text('\n'.join(lines)+'\n')
    with (DOCS/'report.md').open('a') as out:out.write('\n[Small-panel free-coordinate geometry](free-panel-report.md) compares transductively fitted native2D/16D layouts with fixed neural projections, explicitly separating fitted information from generalization.\n')
    if new:
        with (DOCS/'journal.md').open('a') as out:
            out.write('\n## '+now()+' — Small-panel geometry comparators\n\n**What did we test?** Fixed native2D/16D fitted layouts and existing neural maps on the same alignment-fit panel. **What changed and what did we learn?**\n\n')
            for p,r in new:
                if 'cell' in r:out.write(f"- {r['cell']['id']}: B15 / B250 / B2000 = "+' / '.join(f"{100*r['profile']['budgets'][b]['mean_recall']:.3f}%" for b in ['B15','B250','B2000'])+'.\n')
                else:out.write(f"- {r['id']}: B15 paired change "+effect(r['quality_effects'],0)+' percentage points.\n')
            out.write('\n**How certain?** Conditional fixed-panel query-family intervals; no fit or panel-draw uncertainty. **Unanswered:** Whether a student can learn this geometry and retain it on unseen queries at catalog scale. **Distinguishing observation:** A newly registered teacher/student or insertion comparison with controlled information. Free coordinates here fit their scored points; this is attainability evidence, not a generalization result.\n')
    manifest=read(DOCS/'evidence/manifest.json');manifest['free_panel_geometry']=[bind(p) for p,r in graph+fits+reports+contrasts];manifest['free_panel_figures']=figures;manifest['native_layout_pinned_defaults']=bind(ROOT/'reports/native-layout-pinned-defaults-v1.json')
    if rows:manifest['free_panel_effects']=bind(cp)
    write(DOCS/'evidence/manifest.json',manifest);write(sp,dict(updated_utc=now(),seen=[str(p) for p,r in reports+contrasts],figures=figures))


if __name__=='__main__':refresh()
