"""Unbound presentation of3D detail under fixed overview windows."""
from .common import *
from .window_population_reporting import interval


def figure():
    reg=ROOT/'registrations/hierarchy-overview-detail-dimension-v1.json'
    if not reg.exists():return False
    r=read(reg);files=[]
    for ds in ('openalex','monet'):
        out=ROOT/'hierarchy'/ds/'overview-detail-dimension-v1';control=r['inputs'][ds]['controls']['1000000']
        files += [Path(control[key]['path']) for key in ('d2_barycenter','d2_attraction')]
        files += [out/('1000000-'+model+'.json') for model in ('local_bary','local_attraction')]
    if not all(p.exists() for p in files):return False
    cache=dict(renderer_revision=1,inputs=[bind(p) for p in files])
    dest=DOCS/'figures/overview-detail-dimension.svg';manifest=dest.with_suffix('.sources.json')
    if dest.exists() and dest.with_suffix('.png').exists() and manifest.exists() and read(manifest)==cache:return True
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors=['#8ba3bf','#294a73','#91bcb3','#19766a'];labels=['2D barycenter','2D attraction','3D barycenter','3D attraction']
    fig,axes=plt.subplots(2,3,figsize=(12,7),sharey='col');upper=np.zeros(3)
    handles=[]
    for row,name in enumerate(('OpenAlex','MONET')):
        records=[read(p)['groups']['all']['recall_uncertainty'] for p in files[row*4:row*4+4]]
        for col,budget in enumerate((15,250,2000)):
            ax=axes[row,col]
            for i,(record,color,label) in enumerate(zip(records,colors,labels)):
                value=100*record['mean'][col];lo,hi=np.asarray(record['ci95_percentile'][col])*100;upper[col]=max(upper[col],hi)
                h=ax.bar(i,value,color=color,width=.7,label=label,yerr=np.array([[value-lo],[hi-value]]),capsize=3,error_kw=dict(lw=1))
                if row==0 and col==0:handles.append(h)
            ax.set_xticks(range(4),['2D B','2D A','3D B','3D A']);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
            if row==0:ax.set_title(f'B{budget} recovery')
            if col==0:ax.set_ylabel(name+'\nRecovery, %')
    for col in range(3):axes[0,col].set_ylim(0,upper[col]*1.13)
    fig.suptitle('3D detail helps at one million points; absolute recovery still varies',fontsize=16)
    fig.legend(handles,labels,loc='lower center',ncol=4,bbox_to_anchor=(.5,.008))
    fig.tight_layout(rect=(0,.08,1,.93));dest.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(dest);fig.savefig(dest.with_suffix('.png'),dpi=140);plt.close(fig);write(manifest,cache);return True


def refresh():
    reg=ROOT/'registrations/hierarchy-overview-detail-dimension-v1.json'
    if not reg.exists():return []
    r=read(reg);f=r['forecasts'];events=[]
    lines=['# Can 3D detail extend a fixed 2D overview?', '',
        f'[Scientific plan](overview-detail-dimension-plan.md) · [Frozen registration]({reg}) · [Matched 2D population study](window-population.md) · [Resource accounting](resource-accounting.md)', '',
        'The overview,16windows,65,536training points,source graphs and arrival anchors stay fixed. New native3Dlocal charts are compared with the completed2Dcharts using barycentric and attraction-only insertion. Every arriving point receives persistent coordinates independently of other arrivals. The root remains2D; local distances belong to a named chart.', '',
        'The same1,024exposed density-development families,source truth and262K/1M/fixed262K-target populations are retained. All old1Mreference and5,120query2Dcoordinates/owners must reproduce exactly before any3Dprofile is accepted. Conditional family intervals describe fixed fits and query roles,not seed/draw variability or confirmation.', '',
        f"Full new bounds:{f['new_cpu_core_hours_bound']:.3f} CPU-core hours,{f['new_gpu_stage_hours_bound']:.3f} GPU-stage hours and0.18GiB retained. Full enrolled forecast at admission:{f['campaign_cpu_core_hours_full_enrolled_bound']:.3f}/232CPU-core hours before the8-hour closeout reserve,{f['campaign_gpu_stage_hours_full_enrolled_bound']:.3f}/24GPU-stage hours.", '']
    if figure():lines += ['![Matched 2D and 3D local detail at one million references](figures/overview-detail-dimension.svg)', '', 'Bars show all four matched cells and pointwise conditional 95% family intervals. B denotes barycentric insertion; A denotes attraction placement. Paired effects, rather than overlap of these intervals, determine the registered contrasts below.', '']
    barrier=f.get('resource_barrier_terminal_receipt')
    if barrier:
        p=Path(barrier)
        lines += [f"Disk admission waits for the full-MONET projection’s terminal receipt. This is a resource dependency: either success or failure releases its reservation. At registration, concurrent full reservations forecast{f['current_concurrent_forecast_gib']:.3f}GiB; after that reservation closes, the full proposed roster plus all other reservations and closeout forecast{f['prospective_storage_with_full_reservations_and_closeout_gib']:.3f}/6GiB. The live storage guard is unchanged. Barrier: **{'closed' if p.exists() else 'pending'}**. [Receipt]({p}).", '']
    q=ROOT/'reports/hierarchy-overview-detail-dimension-qualification-v1.json'
    lines += [f"Reused-kernel qualification: **{read(q)['status']}**. [Evidence]({q})." if q.exists() else 'Qualification and new fits are pending the resource barrier.', '']
    for ds,name in [('openalex','OpenAlex'),('monet','MONET')]:
        out=ROOT/'hierarchy'/ds/'overview-detail-dimension-v1';lines+=['## '+name,'']
        p=out/'local-fit.json'
        if p.exists():
            v=read(p);lines += [f"All16native3Dcharts completed in{v['elapsed_seconds']:.1f}s, with exact fuzzy-edge counts/weight sums matched to the2Dfits. [Fit and per-chart receipts]({p}). Equal epochs do not mean equal compute; initialization shape and optimization stream differ.",'']
        p=out/'projection.json'
        if p.exists():
            v=read(p);lines += [f"All1Mreference and5,120query2Dcontrol coordinates/owners match exactly.3Dplacement completed in{v['elapsed_seconds']:.1f}s including reconstruction of those controls. [Projection, optimizer and persistence checks]({p}). This stage timing is separate from complete serving costs.",'']
        primary=out/'1000000-factorial.json'
        if primary.exists():
            contrasts={c['name']:c for c in read(primary)['comparisons']}
            if 'dimension_attraction' in contrasts:
                c=contrasts['dimension_attraction']['groups']['all'];profile=out/'1000000-local_attraction.json'
                g=read(profile)['groups']['all']
                lines += [f"At one million references, adding a third local dimension after attraction is already present changes B15 by **{interval(c,0)}pp**, B250 by {interval(c,1)}pp and B2000 by {interval(c,2)}pp. Absolute 3D-attraction B15 is **{100*g['recall_uncertainty']['mean'][0]:.3f}%**; **{100*g['zero_recovery_fraction'][0]:.3f}%** of queries recover no source target at that budget. The positive dimension contrast does not establish adequate fine detail.", '']
            if 'objective_3d' in contrasts:
                c=contrasts['objective_3d'];ci=c['groups']['all']
                lines += [f"Within 3D, attraction changes B15 by {interval(ci,0)}pp and B2000 by {interval(ci,2)}pp. The original useful-B15 margin is {'passed' if c['useful_frontier']['useful_B15'] else 'unresolved at its required magnitude'}; the B2000 non-harm guard is {'passed' if c['useful_frontier']['B2000_guard'] else 'not established by its interval'}. A failed non-harm guard is not, by itself, evidence of a resolved harmful effect.", '']
            if 'dimension_objective_interaction' in contrasts:
                ci=contrasts['dimension_objective_interaction']['groups']['all']
                lines += [f"The dimension-by-arrival interaction is {interval(ci,1)}pp at B250 and {interval(ci,2)}pp at B2000: the benefits overlap at these budgets. Dimension changes native geometry, scale and the optimization realization, so this is not a proof of an irreducible dimensional limit.", '']
        for pop in ('262144','1000000','1000000-fixed262144'):
            lines += ['### '+pop,'','| Cell | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |','|---|---|---|---|---|---|']
            bindings=dict(r['inputs'][ds]['controls'][pop])
            bindings.update(d3_barycenter={'path':str(out/(pop+'-local_bary.json'))},d3_attraction={'path':str(out/(pop+'-local_attraction.json'))})
            for model in r['model_order']:
                p=Path(bindings[model]['path'])
                if not p.exists():lines.append(f'| {model} | Pending | — | — | — | — |');continue
                g=read(p)['groups']['all'];a=g['recall_uncertainty']['mean']
                lines.append(f"| [{model}]({p}) | {100*a[0]:.3f} | {100*a[1]:.3f} | {100*a[2]:.3f} | {100*g['zero_recovery_fraction'][0]:.3f} | {100*g['coverage_uncertainty']['mean'][0]:.3f} |")
            lines += ['', 'Linked profiles retain all six budgets, uncertainty, tails, unreachable targets, source excess, collision density and window/boundary cohorts.','']
            p=out/(pop+'-factorial.json')
            if not p.exists():continue
            v=read(p);lines += ['| Controlled change | B15, pp [95% CI] | B250 | B2000 | Original exploratory gates |','|---|---|---|---|---|']
            for c in v['comparisons']:
                ci=c['groups']['all'];gates=c['useful_frontier'];gate='Explanatory interaction' if gates is None else ', '.join(k+': '+('pass' if b else 'not passed') for k,b in gates.items())
                lines.append(f"| {c['name']} | {interval(ci,0)} | {interval(ci,1)} | {interval(ci,2)} | {gate} |")
            for c in v['unavailable']:lines.append(f"| {c['name']} | Unresolved | — | — | Missing cell |")
            lines += ['',f'[Full factorial and cohorts]({p}). Failed margins apply to the named comparison and population,not the whole family.','']
            if pop=='1000000':
                events.append((str(p),f"### {name} —3D detail within the unchanged2Doverview at one million\n\n**Test:** Dimension×arrival objective with identical window owners,source graphs/anchors and frozen density-role queries. **Changed:** Native local dimension only; all2Dcontrol coordinates were reconstructed exactly. **Learned:** [Full factorial]({p}) separates dimension effects from their overlap with arrival optimization. **Certainty:** Conditional family intervals at fixed fits; scale andoptimization stream remain confounded with dimension. **Unanswered:** Four-million behavior,continuous3D/2Dtransitions and new-fit/draw variability. **Distinguishing observation:** Current versusfixed-target density profiles,full tails and complete serving costs reveal whether relative gain extends the useful operating range.\n"))
        p=out/'density-contrasts.json'
        if p.exists():
            v=read(p);lines += ['### Density and competition','','| Cell / change | B15, pp [95% CI] | B250 | B2000 |','|---|---|---|---|']
            for c in v['comparisons']:lines.append(f"| {c['model']} / {c['name']} | {interval(c['paired'],0)} | {interval(c['paired'],1)} | {interval(c['paired'],2)} |")
            lines += ['',f'[Identity, coverage and fixed-budget monotonicity checks]({p}).','']
        p=out/'movement.json'
        if p.exists():lines += [f'[Parent/child, original sibling, height, movement distributions and paired dimensional effects]({p}). Training-only alignment to the2Doverview leaves a rank-deficient plane; the out-of-plane orientation is a numerical gauge. These diagnostics do not establish continuous seams or comparable cross-chart distances.','']
        p=out/'performance.json'
        if p.exists():
            v=read(p);lines += [f"Fresh-worker time to first point:{v['cold']['module_entry_to_ready_first_point_seconds']:.3f}s. [All warm1/32/256/1024requests, component timings, raw observations and canonical-coordinate checks]({p}). Three ordered shared-host observations are not latency-tail uncertainty; encoder,rendering,network and map-neighbor lookup are excluded.",'']
    lines += ['Validity, mechanism, utility and promotion remain separate. Native dimension changes geometry,scale and optimization realization; it does not isolate an abstract dimensional limit. Attraction has a fixed32-step budget,not a convergence claim. No promotion or new confirmation is assessed.','']
    (DOCS/'overview-detail-dimension.md').write_text('\n'.join(lines))
    return events
