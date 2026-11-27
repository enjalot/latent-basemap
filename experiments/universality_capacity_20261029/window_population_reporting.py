"""Unbound presentation of population stress for fixed reusable windows."""
from .common import *

LABELS = dict(overview_all='Unfiltered overview', overview_window='Overview, window filtered',
              local_anchor_overview='Overview via local anchors', local_bary='Local barycenter',
              local_attraction='Local attraction')


def interval(ci, i, scale=100):
    lo, hi = ci['ci95_percentile'][i]
    return f"{scale*ci['mean'][i]:+.3f} [{scale*lo:+.3f}, {scale*hi:+.3f}]"


def figure():
    import numpy as np
    models=('overview_window','local_anchor_overview','local_bary','local_attraction')
    files=[ROOT/'hierarchy'/ds/'window-population-score-v2'/(pop+'-'+model+'.json')
           for ds in ('openalex','monet') for pop in ('262144','1000000') for model in models]
    if not all(p.exists() for p in files):return False
    bindings=[bind(p) for p in files]
    cache=dict(renderer_revision=2,inputs=bindings)
    dest=DOCS/'figures/window-population-density.svg';manifest=dest.with_suffix('.sources.json')
    if dest.exists() and dest.with_suffix('.png').exists() and manifest.exists() and read(manifest)==cache:return True
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors=['#777777','#2a9d8f','#8358aa','#dd6b20']
    labels=['Overview in window','Overview via local anchors','Local barycenter','Local attraction']
    fig,axes=plt.subplots(2,3,figsize=(12,7),sharex=True,sharey='col')
    handles=[];uppers=np.zeros(3)
    for row,(ds,name) in enumerate((('openalex','OpenAlex'),('monet','MONET'))):
        for model,color,label in zip(models,colors,labels):
            records=[read(ROOT/'hierarchy'/ds/'window-population-score-v2'/(pop+'-'+model+'.json'))['groups']['all']['recall_uncertainty'] for pop in ('262144','1000000')]
            for col in range(3):
                means=np.asarray([v['mean'][col] for v in records])*100
                limits=np.asarray([v['ci95_percentile'][col] for v in records])*100
                uppers[col]=max(uppers[col],float(limits[:,1].max()))
                h=axes[row,col].errorbar([.262144,1],means,yerr=np.stack([means-limits[:,0],limits[:,1]-means]),color=color,marker='o',capsize=3,label=label)
                if row==0 and col==0:handles.append(h)
        for col,budget in enumerate((15,250,2000)):
            ax=axes[row,col];ax.grid(alpha=.2);ax.set_xlim(.19,1.07)
            ax.set_xticks([.262144,1],['262K','1M'])
            if row==0:ax.set_title(f'B{budget} recovery')
            if col==0:ax.set_ylabel(name+'\nRecovery, %')
            if row==1:ax.set_xlabel('Unseen reference population')
    for col in range(3):axes[0,col].set_ylim(0,uppers[col]*1.08)
    fig.suptitle('More unseen points crowd fixed windows',fontsize=18)
    fig.legend(handles,labels,loc='lower center',ncol=2,bbox_to_anchor=(.5,.005))
    fig.tight_layout(rect=(0,.10,1,.94));dest.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(dest);fig.savefig(dest.with_suffix('.png'),dpi=140);plt.close(fig);write(manifest,cache)
    return True


def refresh():
    reg = ROOT/'registrations/hierarchy-window-population-v1.json'
    if not reg.exists(): return []
    r = read(reg); f = r['forecasts']; events = []
    lines = ['# How does a fixed atlas handle more unseen points?', '',
        f'[Scientific plan](window-population-plan.md) · [Frozen registration]({reg}) · [Window coverage](overlap-coverage.md) · [Resources](resource-accounting.md)', '',
        'The same persistent 2D overview, 16 windows, local chart coordinates and 65,536 training points receive a larger unseen population. No map is refitted as references grow from 262,144 to one million. Four controls separate candidate restriction, insertion through local source anchors, learned local geometry and attraction-only arrival placement. The unfiltered native overview remains a current-target control.', '',
        'Exactly 1,024 previously exposed density-development query families are used in both datasets. Their identities were frozen before the new outcomes. Old 4,096-query profiles are subset by identity; their old aggregates are not mixed with these results. Source15 truth uses the inherited qualified CUDA-FP32 arithmetic, distinct from the neural full-corpus study’s CPU-FP64 truth. Conditional family intervals do not measure fit or draw variability.', '',
        'Local barycenter and attraction coordinates share the same raw chart frame. Their distances are defined only within an owner window. An explicit raw-frame 262K bridge avoids assuming that a similarity alignment preserves FP32 rank ties. Original query and 262K reference coordinates, owners, anchor identities/distances and query optimizer statistics must remain bitwise identical.', '',
        f"The 33-stage roster has full bounds of {f['new_cpu_core_hours_bound']:.3f} CPU-core hours, {f['new_gpu_stage_hours_bound']:.3f} GPU-stage hours and 0.15 GiB new storage. Complete enrolled forecast at admission: {f['campaign_cpu_core_hours_full_enrolled_bound']:.3f}/232 CPU-core hours before the closeout reserve and {f['campaign_gpu_stage_hours_full_enrolled_bound']:.3f}/24 GPU-stage hours. The post-capacity storage forecast is {f['post_capacity_peak_gib']:.3f} GiB; earlier peak and 36-hour deadline remain unchanged.", '']
    if figure():lines += ['![Recovery as the unchanged atlas receives more points](figures/window-population-density.svg)', '', 'Points show current-source-target recovery and conditional 95% family intervals. Lines join two measured populations; they are not interpolated predictions. Coordinates and windows stay fixed. The fixed-target competition analysis below separates added competitors from changed source neighbors.', '']
    qual = ROOT/'reports/hierarchy-window-population-qualification-v1.json'
    lines += [f"Numerical qualification: **{read(qual)['status']}**. [Exhaustive tie, role-subset and fixed-target checks]({qual})." if qual.exists() else 'Numerical qualification is pending.', '']
    repair = ROOT/'reports/hierarchy-window-population-qualification-v2.json'
    if repair.exists():
        v = read(repair)
        lines += [f"The original qualification failed because its legacy dense reference omitted top-15 diagnostics at zero source coverage. The separately registered v2 check verifies exact positions and distances against a direct exhaustive oracle for all {v['synthetic_queries']} fixture queries, including {v['zero_coverage_queries']} with zero coverage. It also preserves all dense recall/rank, fixed-target and duplicate/subset checks. [Repair evidence]({repair}). The failed attempt remains charged; production scoring, roles and scientific gates are unchanged.", '']
    execution = ROOT/'registrations/hierarchy-window-population-partition-score-v2.json'
    if execution.exists():
        er = read(execution); eq = ROOT/'reports/hierarchy-window-population-partition-score-qualification-v2.json'
        lines += ['### Exact scoring execution', '',
            f'The original combined-tree scorer hit its cost gate in several cells. A [separate execution registration]({execution}) groups queries by their fixed owner and builds an exact reference tree for that owner. Full source targets, full-population budget denominators, distances and scientific gates are unchanged. Successful original profiles are reused; only missing cost-limited profiles receive one new attempt. This is evaluation cost, not a change to insertion or serving performance.', '',
            f"The new roster reserves {er['forecast']['new_cpu_core_hours_bound']:.3f} CPU-core hours, zero GPU hours and 0.04 GiB. Original failed attempts remain charged.", '']
        if eq.exists():
            v = read(eq)
            lines += [f"Qualification **{v['status']}**: all numerical arrays match the original scorer on synthetic 2D/3D ties, duplicates, zero coverage and fixed-target fixtures, and all {len(v['calibration'])} dataset/model/target calibration cases. An independent exhaustive top-15 oracle covers every synthetic row. [Evidence]({eq}). Ordered calibration timings are not controlled speedup estimates.", '']
    for ds, name in [('openalex', 'OpenAlex'), ('monet', 'MONET')]:
        original = ROOT/'hierarchy'/ds/'window-population-v1'
        successor = ROOT/'hierarchy'/ds/'window-population-score-v2'
        out = successor if (successor/'execution-prepare.json').exists() else original
        lines += ['## '+name, '']
        if out == successor:
            lines += [f'[Original cost-limited profiles and partial analyses]({original}) remain preserved. The tables below use the exact scoring successor, including hardlinked successful original profiles. [Execution provenance]({out/"execution-prepare.json"}).', '']
        p = out/'projection.json'
        if p.exists():
            v = read(p)
            lines += [f"Projection completed in {v['elapsed_seconds']:.1f}s, including {v['reference_loading_seconds']:.1f}s of reference loading. All original query and 262,144 reference coordinates/owners match bitwise. [Full projection, anchor checks, optimizer statistics and persistence evidence]({p}). These are coordinate-generation timings, separate from inherited complete serving benchmarks.", '']
        primary=out/'1000000-contrasts.json'
        density=out/'density-contrasts.json'
        if primary.exists() and density.exists():
            comparisons={c['name']:c for c in read(primary)['comparisons']}
            if 'arrival_objective' in comparisons:
                ci=comparisons['arrival_objective']['paired']
                profile=read(out/'1000000-local_attraction.json')['groups']['all']
                lines += [f"At one million references, attraction-only insertion adds **{interval(ci,0)}pp B15**, {interval(ci,1)}pp B250 and {interval(ci,2)}pp B2000 over the same raw local charts with barycentric insertion. Absolute attraction B15 is **{100*profile['recall_uncertainty']['mean'][0]:.3f}%**, while **{100*profile['zero_recovery_fraction'][0]:.3f}%** of queries recover no source target at B15. Relative gains leave substantial fine detail unresolved.", '']
                unreachable=profile['inverse_budget']['unreachable_fraction'][2]
                lines += [f"The owner window contains an average {100*profile['coverage_uncertainty']['mean'][0]:.2f}% of full-source target mass. For {100*unreachable:.2f}% of queries, recovering half of the source target mass is impossible within that window, regardless of local rank quality. This coverage limit is separate from the much larger zero-recovery rate at the tight budget.", '']
            if 'local_geometry' in comparisons:
                ci=comparisons['local_geometry']['paired']
                lines += [f"The extra learned local geometry, after using local anchors, changes B15 {interval(ci,0)}pp, B250 {interval(ci,1)}pp and B2000 {interval(ci,2)}pp. This isolates a different contribution from the larger combined local-system gain.", '']
            dc={c['name']:c['paired'] for c in read(density)['comparisons'] if c['model']=='local_attraction'}
            if len(dc)==3:
                lines += [f"Growing the fixed atlas from 262K to one million references changes attraction B15 by {interval(dc['total_population_change'],0)}pp using each population’s current source neighbors. With the original 262K source targets held fixed, added competition changes B15 by {interval(dc['fixed262144_target_competition'],0)}pp. New current targets offset part of the loss; unchanged old coordinates alone do not guarantee density-robust recovery.", '']
        for pop in ('262144', '1000000', '1000000-fixed262144'):
            lines += ['### '+pop, '', '| Map | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % | Mean candidates |', '|---|---|---|---|---|---|---|']
            present = False
            for model, label in LABELS.items():
                p = out/(pop+'-'+model+'.json')
                if not p.exists(): continue
                present = True; v = read(p); g = v['groups']['all']; mean = g['recall_uncertainty']['mean']
                lines.append(f"| [{label}]({p}) | {100*mean[0]:.3f} | {100*mean[1]:.3f} | {100*mean[2]:.3f} | {100*g['zero_recovery_fraction'][0]:.3f} | {100*g['coverage_uncertainty']['mean'][0]:.3f} | {g['loaded_candidates']['mean']:,.0f} |")
            if not present: lines.append('| Pending | — | — | — | — | — | — |')
            lines += ['', 'Linked profiles retain all six budgets, uncertainty, tail quantiles, unreachable targets, source-distance excess, window/boundary cohorts and coordinate density. The fixed262K-target population deliberately has no newly admitted unfiltered-root profile.', '']
            p = out/(pop+'-contrasts.json')
            if not p.exists(): continue
            v = read(p); lines += ['| Controlled change | B15, pp [95% CI] | B250 | B2000 | Original exploratory gates |', '|---|---|---|---|---|']
            for c in v['comparisons']:
                ci = c['paired']; gates = ', '.join(k+': '+('pass' if b else 'not passed') for k, b in c['useful_frontier'].items())
                lines.append(f"| {c['name']} | {interval(ci,0)} | {interval(ci,1)} | {interval(ci,2)} | {gates} |")
            for c in v['unavailable']: lines.append(f"| {c['name']} | Unresolved | — | — | Missing input |")
            lines += ['', f'[Full paired profile and unavailable comparisons]({p}). A failed gate applies to this contrast and population; it does not reject the technique family.', '']
            if pop == '1000000':
                events.append((str(p), f"### {name} — reusable windows at one million unseen references\n\n**What did we test?** Four fixed-map window controls and the retained unfiltered overview on exactly the frozen 1,024-query density role. **What changed?** Only the candidate population and the declared anchor/geometry/arrival factors; no model or window refit. **What did we learn?** [Paired full profiles]({p}) separate restriction, insertion, local geometry and attraction at one million references. **How certain?** Conditional family intervals at fixed fits; missing cells remain unresolved. **What remains unanswered?** Four-million behavior and useful multiwindow ranking. **What would distinguish the explanations?** Fixed262K-target competition versus changing source targets, with exact old coordinates and complete coverage/tail profiles.\n"))
        p = out/'density-contrasts.json'
        if p.exists():
            v = read(p); lines += ['### More candidates versus different targets', '',
                '| Map / contribution | B15, pp [95% CI] | B250 | B2000 | Coverage change, pp |', '|---|---|---|---|---|']
            for c in v['comparisons']:
                ci = c['paired']; lines.append(f"| {LABELS[c['model']]} / {c['name']} | {interval(ci,0)} | {interval(ci,1)} | {interval(ci,2)} | {interval(ci,12)} |")
            lines += ['', f'[Identity, coverage and fixed-budget monotonicity checks; unresolved models]({p}). Original262K targets under one-million competition differ from a future fixed1M-target study at four million. Scaled budgets change absolute candidate count and do not receive the fixed-budget monotonicity claim.', '']
    lines += ['Validity, mechanism, utility and promotion are separate. Every point receives coordinates from frozen training support without interactions with other arrivals. Source lookup is part of insertion cost; plotted coordinates are persistent within the named overview or chart. No promotion, continuous seam guarantee, new confirmation result or four-million window-quality claim is made.', '']
    (DOCS/'window-population.md').write_text('\n'.join(lines))
    return events
