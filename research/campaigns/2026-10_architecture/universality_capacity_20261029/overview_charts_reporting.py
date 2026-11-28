"""Scientific report for charts refitted inside learned-overview windows."""
from .common import *
from .detail_reporting import ci


def refresh():
    reg=ROOT/'registrations/hierarchy-overview-charts-v1.json'
    if not reg.exists():return []
    r=read(reg);events=[];plot_rows=[]
    lines=['# Can overview windows convert coverage into useful detail?', '',
           f'[Registration]({reg}) · [Original atlas](hierarchy-atlas-report.md) · [Coverage evidence](seam-report.md) · [Independent dimension study](native3d-detail.md)', '',
           'This experiment keeps the native 2D overview and training support fixed. It uses the previously frozen overview partition to rebuild local source graphs and local 2D charts. Every arriving point first receives its unchanged overview coordinate, then enters one fixed window and receives a local coordinate from training anchors.', '',
           'The original source partition is the control. Within each partition, unchanged root coordinates with window filtering isolate exclusion; root coordinates with restricted anchors measure the insertion change; local coordinates with those same anchors measure local geometry. An overall partition change also changes local graphs and negative populations, so it is not a pure capacity comparison.', '',
           'Both spaces use the same existing exposed development roles. Fitted support queries are descriptive and distinct from unseen queries. Fixed-target scoring keeps the original 65,536-source neighbors while increasing candidate competition to 262,144.', '']
    for ds in ('openalex','monet'):
        out=ROOT/'hierarchy'/ds/'overview-charts-v1'
        lines += ['## '+ds, '', '| Population / view | B15 change, pp [95% CI] | B250 | B2000 | Coverage change | Payload change, points | Evidence |',
                  '|---|---|---|---|---|---|---|']
        complete=0
        for population in ('fitted','65536','262144','262144-fixed65536'):
            p=out/(population+'-partition-contrasts.json')
            if not p.exists():continue
            v=read(p);complete+=1
            for c in v['comparisons']:
                delta=c['paired'];n=len(delta['mean'])-1
                lo,hi=delta['ci95_percentile'][n]
                payload=f"{delta['mean'][n]:+,.0f} [{lo:+,.0f}, {hi:+,.0f}]"
                lines.append(f"| {population} / {c['model']} | {ci(delta,0)} | {ci(delta,1)} | {ci(delta,2)} | {ci(delta,12)} | {payload} | [Full paired profile]({p}) |")
                if c['model']=='local_window':
                    after=read(checked(c['after']))['groups']['all'];absval=after['recall_uncertainty']['mean'];zero=after['zero_recovery_fraction'][0]
                    events.append((str(p),f"### {ds} — overview-window local charts, {population}\n\n**What did we test?** Local2Dcharts under the frozen learned-overview partition versus the originalsourcepartition, with the same training support and unchanged overview. **What changed?** Window membership, its local source graph, insertion anchors and resulting local geometry; named controls separate these effects. **What did we learn?** OverallB15 change {ci(delta,0)}pp, B250 {ci(delta,1)}pp, B2000 {ci(delta,2)}pp; full-source coverage change {ci(delta,12)}pp. Absoluteoverview-chart recovery is {100*absval[0]:.3f}%/{100*absval[1]:.3f}%/{100*absval[2]:.3f}%, with {100*zero:.3f}% zeroB15queries. **How certain?** Conditional paired family intervals, one fixed recipe per system; fitted/unseen cohorts remain separate. **Unanswered:** Larger support/populations, insertion optimization and seam constraints. **Distinguishing observation:** The within-partition root/filter/anchor/geometry controls show whether coverage survives as useful detail or is lost in placement. [Paired evidence]({p}) · [Mechanism controls]({v['within_partition_controls']['path']}).\n"))
                    if population in ('65536','262144'):
                        for label,key in [('Source windows','before'),('Overview windows','after')]:
                            profile=read(checked(c[key]))['groups']['all']['recall_uncertainty']
                            plot_rows.append((ds,int(population),label,profile['mean'][1],profile['ci95_percentile'][1]))
            lines += [f"[Within-partition filter, insertion and geometry controls for {population}]({v['within_partition_controls']['path']}).", '']
        if not complete:lines += ['| Pending bounded stages | — | — | — | — | — | — |', '']
        controls=out/'262144-within-partition-contrasts.json'
        if controls.exists():
            v=read(controls)
            lines += ['### What causes the larger-population change?', '',
                      '| Control at 262,144 references | B15 change, pp [95% CI] | B250 | B2000 |',
                      '|---|---|---|---|']
            for c in v['comparisons']:
                lines.append(f"| {c['name']} | {ci(c['paired'],0)} | {ci(c['paired'],1)} | {ci(c['paired'],2)} |")
            local=next(c['paired'] for c in v['comparisons'] if c['name']=='local_geometry')
            anchor=next(c['paired'] for c in v['comparisons'] if c['name']=='insertion_rule')
            unresolved=local['ci95_percentile'][0][0]<=0<=local['ci95_percentile'][0][1]
            interpretation=('The additional tight-neighborhood effect of refitting local geometry is unresolved. '
                            if unresolved else 'Local geometry has an identified additional tight-neighborhood effect in this fixed-fit comparison. ')
            if local['ci95_percentile'][2][1]<0:
                interpretation+='The local-geometry B2000 contrast is negative even after the better window/anchor rule. '
            interpretation+='The insertion control changes only which training anchors place points in the unchanged root geometry. Its gain must not be attributed to newly fitted local charts.'
            lines += ['',interpretation,'']
            events.append((str(controls)+':mechanism',f"### {ds} — overview-window mechanism controls\n\n**What did we test?** Restricted root anchors versus full-root insertion, followed by local versus root geometry using the same restricted anchors. **What changed?** One named placement/geometry factor at a time inside the frozen overview partition. **What did we learn?** Insertion B15 {ci(anchor,0)}pp; added local geometry B15 {ci(local,0)}pp and B2000 {ci(local,2)}pp. {interpretation} **How certain?** Conditional paired family intervals at262,144 clean references; no seed/draw uncertainty. **Unanswered:** Placement objective, dimension interaction and smooth seams. **Distinguishing observation:** A fixed-anchor insertion control or a seam constraint with unchanged geometry can test those mechanisms separately. [Evidence]({controls}).\n"))
        density=out/'262144-fixed65536-contrasts.json'
        if density.exists():lines += [f'[Fixed-target competition, changed targets and monotonicity checks]({density}).', '']
        movement=out/'movement.json'
        if movement.exists():
            v=read(movement);q=v['groups']['all']['quantiles']
            lines += [f"Root-to-child median displacement is {q[0][1]:.4f} root RMS; sibling-view disagreement is {q[1][1]:.4f}. [Full tails and boundary cohorts]({movement}).", '',
                      'Original source-boundary cohorts and new overview-boundary cohorts are reported separately. These are same-point transitions after training-only alignment, without a perceptual tolerance or continuous-pan claim.', '']
        projection=out/'projection.json'
        if projection.exists():lines += [f'[Frozen-coordinate checks, source lookups, interpolation and artifact identities]({projection}). Complete serving must also pay for inherited root placement; these stage timings do not replace the full insertion benchmark.', '']
    if plot_rows:
        import matplotlib;matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import numpy as np
        fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
        for ds,ax in zip(('openalex','monet'),axes):
            for label in ('Source windows','Overview windows'):
                rows=sorted([v for v in plot_rows if v[0]==ds and v[2]==label],key=lambda v:v[1])
                if not rows:continue
                values=np.array([v[3] for v in rows])*100;bounds=np.array([v[4] for v in rows])*100
                ax.errorbar([v[1] for v in rows],values,yerr=np.maximum(0,np.stack([values-bounds[:,0],bounds[:,1]-values])),marker='o',label=label,capsize=3)
            ax.set_title(ds);ax.set_xscale('log');ax.set_xlabel('Clean unseen reference count');ax.grid(alpha=.2)
            if any(v[0]==ds for v in plot_rows):ax.legend()
        axes[0].set_ylabel('Full-source15 recovery within250 map neighbors (%)');fig.tight_layout()
        dest=DOCS/'figures/overview-chart-density.svg';dest.parent.mkdir(exist_ok=True);fig.savefig(dest);plt.close(fig)
        lines += ['![Local chart quality under population growth](figures/overview-chart-density.svg)', '', 'Intervals condition on fixed fits and query families. The paired tables are the primary comparisons; overlapping marginal intervals are not a paired-effect test.', '']
    lines += ['## Decision scope', '',
              'Validity checks precede dependent comparisons. Mechanism follows the named controls. Utility preserves coverage, density, tails, movement and cost instead of selecting a single winning average. Promotion is not assessed. An incomplete or cost-limited profile stays unresolved.']
    (DOCS/'overview-charts.md').write_text('\n'.join(lines)+'\n')
    return events
