"""Unbound question-organized presentation of overlapping training contexts."""
from .common import *
from .window_population_reporting import interval


def figure():
    models=('root','root_anchor','bary','attraction');datasets=('openalex','monet')
    inputs=[ROOT/'hierarchy'/ds/'overlap-context-v1'/(m+'.json') for ds in datasets for m in models]
    if not all(p.exists() for p in inputs):return False
    destination=DOCS/'figures/overlap-context.svg';manifest=destination.with_suffix('.sources.json');cache=dict(render_revision=1,sources=[bind(p) for p in inputs])
    if destination.exists() and destination.with_suffix('.png').exists() and manifest.exists() and read(manifest)==cache:return True
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    fig,axes=plt.subplots(2,3,figsize=(13,7.2));colors=['#6d7781','#3b7b9d','#b17c37','#287d59'];labels=['Overview','Context\nanchors','Local\nbarycenter','Local\nattraction']
    for row,ds in enumerate(datasets):
        records=[read(ROOT/'hierarchy'/ds/'overlap-context-v1'/(m+'.json'))['groups']['all']['recall_uncertainty'] for m in models]
        for column,budget in enumerate((15,250,2000)):
            ax=axes[row,column]
            for i,a in enumerate(records):
                mean=100*a['mean'][column];lo,hi=np.asarray(a['ci95_percentile'][column])*100
                ax.errorbar(i,mean,yerr=[[mean-lo],[hi-mean]],fmt='o',color=colors[i],capsize=4,lw=2,ms=7)
            ax.set_xticks(range(4),labels);ax.set_xlim(-.45,3.45);ax.set_ylim(0,max(100*a['ci95_percentile'][column][1] for a in records)*1.18)
            ax.set_title(('OpenAlex' if ds=='openalex' else 'MONET')+f' · B{budget}');ax.grid(axis='y',alpha=.2)
            if column==0:ax.set_ylabel('Mean source-neighbor recovery, %')
    fig.suptitle('Fixed overlapping training contexts: geometry and arrival controls',fontsize=15)
    fig.text(.5,.025,'262,144 references; 4,096 exposed families. Pointwise conditional 95% intervals; fixed fits and identical visible candidates.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.06,1,.93));destination.parent.mkdir(parents=True,exist_ok=True);fig.savefig(destination);fig.savefig(destination.with_suffix('.png'),dpi=140);plt.close(fig);write(manifest,cache);return True


def refresh():
    reg=ROOT/'registrations/hierarchy-overlap-context-v1.json'
    if not reg.exists():return []
    r=read(reg);f=r['forecasts'];events=[]
    lines=['# Do fixed overlapping training regions recover useful neighbors?','',
        f'[Scientific plan](overlap-geometry-proposal.md) · [Frozen registration]({reg}) · [Why visibility alone failed](overlap-gain-loss.md) · [Resource accounting](resource-accounting.md)','',
        'Each fixed chart now contains its owner region and all one-hop adjacent regions. The 2D overview, 16 owners and 65,536 unique training points stay fixed; the training points have about 336,000 context memberships in each dataset. Each point receives persistent coordinates in every declared context containing its owner. This is a reusable multi-chart map; raw distances are never compared across different charts.','',
        'The four controls use identical visible candidates and full source targets: unchanged overview coordinates; overview geometry inserted through expanded-context anchors; jointly fitted 2D context geometry with barycentric placement; and the same geometry with fixed attraction placement. The old shared-frame union is a system comparison, since geometry, anchors and the chart contract change together.','',
        f"Full new bounds: {f['new_cpu_core_hours_bound']:.3f} CPU-core hours, {f['new_gpu_stage_hours_bound']:.3f} GPU-stage hours and {f['new_retained_gib_bound']:.3f} GiB. Admission storage plus all reservations and closeout: {f['prospective_storage_with_all_reservations_and_closeout_gib']:.3f}/6 GiB.",'',
        'Both datasets use 262,144 clean references, the existing 4,096 exposed development families and 1,024 calibration queries. All source preprocessing and exclusions are inherited. Conditional family intervals do not describe fit/draw variability or independent confirmation. More memberships mean more graph, fit and serving work; this is not an equal-compute comparison or evidence of learned scale sharing.','']
    if figure():lines+=['![Four matched overlap controls](figures/overlap-context.svg)','']
    labels=dict(root='Overview / one-hop union',root_anchor='Overview / context anchors',bary='Fitted context / barycenter',attraction='Fitted context / attraction')
    for ds,title in [('openalex','OpenAlex'),('monet','MONET')]:
        out=ROOT/'hierarchy'/ds/'overlap-context-v1';lines+=['## '+title,'']
        p=out/'prepare.json'
        if p.exists():
            v=read(p);lines += [f"{v['unique_training_points']:,} unique support points; {v['total_training_memberships']:,} training memberships; {v['complete_reference_coordinate_memberships']:,} reference coordinate memberships. [Exact context roster]({p}).",'']
        lines+=['| Fixed map | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |','|---|---|---|---|---|---|']
        for model,label in labels.items():
            p=out/(model+'.json')
            if not p.exists():lines.append(f'| {label} | Pending or unavailable | — | — | — | — |');continue
            g=read(p)['groups']['all'];a=g['recall_uncertainty']['mean']
            lines.append(f"| [{label}]({p}) | {100*a[0]:.3f} | {100*a[1]:.3f} | {100*a[2]:.3f} | {100*g['zero_recovery_fraction'][0]:.3f} | {100*g['coverage_uncertainty']['mean'][0]:.3f} |")
        lines+=['','Each linked profile retains six budgets, absolute uncertainty, tails, excluded mass, inverse-budget unreachable fractions, source excess, chart density and boundary/window cohorts.','']
        p=out/'contrasts.json'
        if p.exists():
            v=read(p);lines+=['| Change | B15, pp [95% CI] | B250 | B2000 | Original margins |','|---|---|---|---|---|']
            for c in v['comparisons']:
                a=c['groups']['all'];message=', '.join(k+': '+('pass' if b else 'not passed') for k,b in c['useful_frontier'].items())
                lines.append(f"| {c['name']} | {interval(a,0)} | {interval(a,1)} | {interval(a,2)} | {message} |")
            for c in v['unavailable']:lines.append(f"| {c['name']} | Unresolved | — | — | Missing cell |")
            lines+=['',f'[Paired cohorts and exact identity checks]({p}). A failed margin limits the named contrast, not overlapping maps as a family.','']
            learned='; '.join(c['name']+' B15 '+interval(c['groups']['all'],0)+'pp' for c in v['comparisons'] if c['name'] in ('local_geometry','arrival_objective','system_vs_old_shared_union'))
            events.append((str(p),f"### {title} — fixed overlapping training contexts\n\n**What did we test?** A fixed overview and four controls with the same one-hop candidate union. **What changed?** Context anchor pools, jointly fitted local geometry, and independent attraction placement are declared separate contrasts. **What did we learn?** {learned}. [Full quality profile]({p}). **How certain?** Conditional paired intervals for4,096 exposed families and fixed maps; scientific status {v['scientific_status']}. **What remains unanswered?** Whether the benefit requires new chart geometry after matching arrival optimization, density at larger populations, and useful seam/cost tradeoffs. **Distinguishing observation:** Add attraction on unchanged overview geometry with the same context anchors, and compare overlap against the old owner charts at the same arrival rule under a new identity.\n"))
        p=out/'movement.json'
        if p.exists():
            v=read(p)
            if v.get('scientific_status')=='complete':
                lines+=['### Chart disagreement and version movement','','| Root-RMS-normalized quantity | Mean [95% CI] |','|---|---|']
                a=v['mean_intervals']
                for i,name in enumerate(v['metric_order']):
                    lo,hi=a['ci95_percentile'][i];lines.append(f"| {name} | {a['mean'][i]:.4f} [{lo:.4f}, {hi:.4f}] |")
                lines+=['',f'[Full movement tails and training-only alignments]({p}). These are same-point chart disagreements, not a continuous-navigation or semantic seam guarantee. Movement between map versions is distinct from unchanged old coordinates when new points arrive.','']
        p=out/'performance.json'
        if p.exists():
            v=read(p);lines+=['### Complete insertion into every required chart','',f"Cold worker to first point: {v['cold']['module_entry_to_ready_first_point_seconds']:.3f}s. Complete payload includes all required contexts, rather than only the owner chart.",'',
                '| Map | Rows | Warm median, ms | Emitted memberships | Coordinate bytes |','|---|---|---|---|---|']
            for c in v['warm']:
                if c['rows'] not in (1,1024):continue
                sample=c['raw'][0];lines.append(f"| {c['model']} | {c['rows']} | {1000*c['summary']['complete_request_seconds']['median']:.3f} | {sample['emitted_context_memberships']:,} | {sample['coordinate_payload_bytes']:,} |")
            lines+=['',f'[Every timing observation, source/lookup breakdown, payload and memory scope]({p}). Three ordered warm observations on a shared host are not latency-tail intervals or causal speedups. Source/PCA, overview, routing and every required context are included; source encoder, map-neighbor indexing, rendering and network are excluded.','']
    lines+=['The completed [arrival-matched follow-up](overlap-geometry-arrival.md) supplies both missing controls. Overlap improves broad recovery, while OpenAlex loses fine detail and MONET has an unresolved fine-detail change. Native geometry after attraction helps OpenAlex at all three named budgets; MONET retains a fine-versus-broad tradeoff. Use those matched conclusions when interpreting this initial system comparison.','',
        'Validity, mechanism, utility and promotion remain separate. No promotion or confirmation is assessed.','']
    (DOCS/'overlap-context.md').write_text('\n'.join(lines));return events
