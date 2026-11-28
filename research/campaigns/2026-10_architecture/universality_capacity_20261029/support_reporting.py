"""Living report for fitted support versus persistent insertion-index density."""
from .common import *


def interval(c,i):
    lo,hi=c['ci95_percentile'][i]
    return f"{100*c['mean'][i]:+.3f} [{100*lo:+.3f}, {100*hi:+.3f}]"


def refresh():
    registration=ROOT/'registrations/native-support-scale-v1.json'
    if not registration.exists():return []
    r=read(registration);f=r['forecasts'];events=[]
    lines=['# Does more support extend a persistent native map?', '',
        f'[Frozen registration]({registration}) · [3D detail evidence](native3d-detail.md) · [Insertion performance](insertion-performance.md) · [Resources](resource-accounting.md)', '',
        'This study separates fitted geometry from insertion-anchor density. It compares 65,536 and 262,144 training points in both OpenAlex and MONET, in 2D and 3D. Every fitted map stays frozen as unseen points arrive. Placement uses only the fixed training support; it never refits a neighborhood around a query or uses other evaluation arrivals as anchors.', '',
        '| Variant | Fitted geometry | Insertion anchors |', '|---|---|---|',
        '| small | Existing 65,536-point native layout | Original 65,536 |',
        '| large_fixed_anchors | New 262,144-point layout | Original 65,536 only |',
        '| large_all_anchors | Same new 262,144-point layout | All 262,144 |', '',
        'The first contrast changes fitted support while holding the insertion index fixed. The second changes the index while holding geometry fixed. Output dimension is paired within each variant. The native 200-epoch recipe remains the same; support size changes graph targets, negative populations and total work. Equal epochs are not equal FLOPs, and this is not a pure parameter-capacity experiment.', '',
        'Development queries and clean reference prefixes were frozen before execution. Current targets at one million and four million references remain separate from the original one-million targets under four-million competition. The common fitted-support panel uses 512 training queries against the original 65,536 training references; it is not an unseen-generalization estimate. Confirmation and sealed reserves remain closed.', '',
        f"Admitted larger-follow-up bounds: {f['new_cpu_core_hours_bound']:.3f} CPU-core hours, {f['new_gpu_stage_hours_bound']:.3f} GPU-stage hours and {f['retained_disk_gib_bound']:.2f} GiB retained storage. The complete enrolled campaign forecast at admission was {f['campaign_cpu_core_hours_full_enrolled_bound']:.3f}/232 CPU-core hours after closeout reserve and {f['campaign_gpu_stage_hours_full_enrolled_bound']:.3f}/24 GPU-stage hours. These are ceilings. Calibration cost gates can leave a comparison unresolved.", '']
    summary_paths=[ROOT/'hierarchy'/ds/'support-scale-v1/1000000-contrasts.json' for ds in ('openalex','monet')]
    if all(p.exists() for p in summary_paths):
        lines+=['At one million clean unseen references, both datasets distinguish a denser insertion index from a larger fitted layout. Keeping the original65,536 anchors while fitting262,144 points reduces broad-budget recovery; using all262,144 anchors in that same new layout improves recovery. This is evidence for an anchor-density benefit, not a general benefit from larger fitted geometry.', '',
            'The common fitted-point control also loses broad-budget recovery when support grows. Thus an insertion-only explanation is insufficient. Changing neighborhood targets, the native objective and optimization work remain plausible causes. A matched locality-target or optimization-dose intervention would distinguish them; the present experiment changes support with a fixed200-epoch recipe. These findings are conditional on the two fixed fits and exposed development roles.', '']
    plot_rows=[]
    for ds in ('openalex','monet'):
        folder=ROOT/'hierarchy'/ds/'support-scale-v1'
        lines+=['## '+ds, '', '| Artifact | State | Evidence |', '|---|---|---|']
        for name in ('prepare','graphs','fit-d2','fit-d3','projection','movement','density-contrasts'):
            p=folder/(name+'.json')
            if name=='density-contrasts' and not p.exists() and (folder/'density-partial-contrasts.json').exists():p=folder/'density-partial-contrasts.json'
            lines.append(f"| {name} | {read(p)['status'] if p.exists() else 'Pending'} | "+(f'[Artifact]({p})' if p.exists() else '—')+' |')
            if p.exists() and read(p).get('completeness')=='partial':lines.append(f"| Unresolved density models | {', '.join(v['model'] for v in read(p)['missing_models'])} | Resource-limited; no repeated escalation |")
        lines+=['', '| Population / variant | B15 recovery | B250 | B2000 | Zero at B15 | Evidence |', '|---|---|---|---|---|---|']
        for pop in ('1000000','4000000','4000000-fixed1000000','fitted_common65536'):
            for dim in (2,3):
                for variant in ('small','large_fixed_anchors','large_all_anchors'):
                    p=folder/(pop+f'-d{dim}_'+variant+'.json')
                    if not p.exists():continue
                    v=read(p);s=v['groups']['all'];means=s['recall_uncertainty']['mean']
                    lines.append(f"| {pop} / d{dim}_{variant} | {100*means[0]:.3f}% | {100*means[1]:.3f}% | {100*means[2]:.3f}% | {100*s['zero_recovery_fraction'][0]:.3f}% | [Full profile]({p}) |")
                    if pop in ('1000000','4000000'):plot_rows.append((ds,int(pop),dim,variant,means))
        lines+=['', '| Population / contrast | B15 change, pp [95% CI] | B250 | B2000 | Zero-B15 change | Evidence |', '|---|---|---|---|---|---|']
        for pop in ('1000000','4000000','4000000-fixed1000000','fitted_common65536'):
            p=folder/(pop+'-contrasts.json')
            if not p.exists():p=folder/(pop+'-partial-contrasts.json')
            if not p.exists():continue
            v=read(p)
            for missing in v.get('missing_comparisons',[]):
                lines.append(f"| {pop} / {missing['name']} | Unresolved: resource-limited input | — | — | — | [Missing profiles]({p}) |")
            for pair in v['comparisons']:
                c=pair['paired'];name=pair['name'];low,high=c['ci95_percentile'][0]
                direction='improved' if low>0 else 'decreased' if high<0 else 'remains unresolved'
                lines.append(f'| {pop} / {name} | {interval(c,0)} | {interval(c,1)} | {interval(c,2)} | {interval(c,6)} | [Paired profiles]({p}) |')
                events.append((str(p)+':'+name,
                    f"### {ds} — support/index contrast {name}, {pop}\n\n**What did we test?** {name} at the registered reference population. **What changed?** The named dimension, fitted-support or insertion-index factor; fitted coordinates stay fixed under arrivals. **What did we learn?** Tight recovery {direction}: B15 {interval(c,0)}pp, B250 {interval(c,1)}pp, B2000 {interval(c,2)}pp. **How certain?** Conditional paired family intervals for these fixed maps and exposed queries, not fit/draw variability or simultaneous inference. **Unanswered:** Whether any gain extends absolute useful detail, and at what insertion cost. **Distinguishing observation:** A support gain with the old index identifies changed geometry; a further gain using the new index identifies anchor-density benefit. Fixed-target competition distinguishes crowding from changed source targets. [Evidence]({p}).\n"))
        movement=folder/'movement.json'
        if movement.exists():
            v=read(movement)
            lines+=['', '| Dimension | Median geometry change / old RMS | Geometry and index change / old RMS | Index-only change / new RMS |', '|---|---|---|---|']
            for dim,data in v['dimensions'].items():
                q=data['quantiles'];lines.append(f'| {dim}D | {q[0][1]:.4f} | {q[1][1]:.4f} | {q[2][1]:.4f} |')
            lines+=['', f'[Displacement tails, training alignment and query-family intervals]({movement}). A new training-support version may move existing points. Independent arrivals into one frozen version must not move them. These are distinct properties.', '']
    if plot_rows:
        import matplotlib;matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(2,2,figsize=(11,7),sharex=True)
        colors={'small':'#777777','large_fixed_anchors':'#D55E00','large_all_anchors':'#0072B2'}
        for row,ds in enumerate(('openalex','monet')):
            for col,index in enumerate((0,1)):
                ax=axes[row,col]
                for dim in (2,3):
                    for variant,color in colors.items():
                        values=sorted((n,mean[index]*100) for space,n,d,v,mean in plot_rows if (space,d,v)==(ds,dim,variant))
                        if values:ax.plot([p[0] for p in values],[p[1] for p in values],marker='o',linestyle='--' if dim==2 else '-',color=color,label=f'{dim}D {variant}')
                ax.set_xscale('log');ax.set_title(ds+' / '+('B15' if index==0 else 'B250'));ax.set_ylabel('Source15 recovery (%)');ax.grid(alpha=.2)
                if row==1:ax.set_xlabel('Clean unseen references')
        axes[0,0].legend(fontsize=7);fig.tight_layout();path=DOCS/'figures/native-support-density.svg';path.parent.mkdir(exist_ok=True);fig.savefig(path);plt.close(fig)
        lines+=['', '![Support, index and dimension across population](figures/native-support-density.svg)', '']
    lines+=['## Interpretation limits', '',
        'Validity checks bind artifacts, roles and exact source/map ranks; old-map parity and independent-arrival checks precede scoring. Mechanism is limited to the named factors. Utility retains six budgets, zeros, inverse-budget tails, source excess, source-region cohorts, density, movement and measured costs. The figures show means; paired uncertainty and full population scope are in the tables and linked artifacts. Broad global topology is not measured in this study. Promotion is not assessed.', '',
        'Exact source-anchor lookup is part of this serving contract and its memory and runtime count. It is distinct from feed-forward neural inference. No seed or draw replication is scheduled. A cost-gate failure or inconclusive contrast remains unresolved; no technique family is rejected.']
    (DOCS/'native-support.md').write_text('\n'.join(lines)+'\n')
    return events
