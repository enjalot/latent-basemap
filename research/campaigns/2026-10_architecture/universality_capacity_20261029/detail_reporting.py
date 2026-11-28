"""Living interpretation of the registered retained-overview3D detail study."""
from .common import *


def ci(value,index):
    lo,hi=value['ci95_percentile'][index]
    return f"{100*value['mean'][index]:+.3f} [{100*lo:+.3f}, {100*hi:+.3f}]"


def refresh():
    registration=ROOT/'registrations/hierarchy-native3d-detail-v1.json'
    if not registration.exists(): return []
    r=read(registration);events=[]
    lines=['# Does 3D detail help a reusable window?', '',
           f'[Frozen registration]({registration}) · [Atlas controls](hierarchy-atlas-report.md) · [Insertion cost](insertion-performance.md) · [Seams](seam-report.md)', '',
           'The existing 2D overview stays fixed. This comparison fits native 3D detail charts on the same training support, source graphs and sixteen windows as the 2D atlas. The same frozen training anchors insert every unseen point independently. A matched global 3D layout provides a dimension control; it does not replace the overview.', '',
           'Output dimension is the only recipe parameter changed. Random initialization has a different shape and the optimizer follows a different realized stream. Equal epochs do not mean equal floating-point work. Each pair must have identical fuzzy graph edges and total weight. These are exploratory fixed-fit comparisons in OpenAlex and MONET, without seed or draw replication.', '',
           f"The full new bounds are {r['forecast']['new_cpu_core_hours_full_bound']:.3f} CPU-core hours, {r['forecast']['new_gpu_stage_hours_bound']:.3f} GPU-stage hours, and {r['forecast']['new_retained_disk_gib_bound']:.2f} GiB retained storage. These are admission ceilings, not spending targets.", '']
    for ds in ('openalex','monet'):
        out=ROOT/'hierarchy'/ds/'native3d-detail-v1'
        lines += ['## '+ds, '']
        fitpaths=[out/(m+'-fit.json') for m in ('global','local')]
        for mode,p in zip(('global','local'),fitpaths):
            if p.exists():
                v=read(p);lines += [f"{mode.capitalize()} fit: {v['elapsed_seconds']:.2f} seconds; exact matched fuzzy graph work verified. [Fit and chart identities]({p}).", '']
        lines += ['| Population / view | B15 change, pp [95% CI] | B250 | B2000 | Zero-B15 change | Evidence |',
                  '|---|---|---|---|---|---|']
        completed=0
        for pop in ('fitted','65536','262144','262144-fixed65536'):
            p=out/(pop+'-contrasts.json')
            if not p.exists(): continue
            v=read(p);completed+=1
            for comparison in v['comparisons']:
                c=comparison['paired'];model=comparison['model'];after=read(checked(comparison['after']))
                absolute=after['groups']['all']['recall_uncertainty']['mean']
                zero=after['groups']['all']['zero_recovery_fraction'][0]
                lines.append(f'| {pop} / {model} | {ci(c,0)} | {ci(c,1)} | {ci(c,2)} | {ci(c,6)} | [Full paired profile]({p}) |')
                bound=c['ci95_percentile'][0]
                direction=('increases tight recovery' if bound[0]>0 else 'decreases tight recovery' if bound[1]<0 else 'leaves the direction of tight recovery unresolved')
                events.append((str(p)+':'+model,
                    f"### {ds} — native 3D {model}, {pop}\n\n**What did we test?** 3D versus 2D on the same native support graph, window membership and insertion anchors, retaining the original2Doverview. **What changed?** Output dimension; initialization shape and realized optimizer stream change with it. **What did we learn?** This fixed-fit comparison {direction}: B15 {ci(c,0)}pp, B250 {ci(c,1)}pp and B2000 {ci(c,2)}pp. Absolute3D recovery is {100*absolute[0]:.3f}%/{100*absolute[1]:.3f}%/{100*absolute[2]:.3f}%; {100*zero:.3f}% of queries recover none atB15. **How certain?** Conditional paired family intervals on the named population; fitted points are not the unseen cohort. **Unanswered:** Larger support, insertion objective and shared-frame seams. **Distinguishing observation:** A gain in fitted3D but not unseen3D would motivate an insertion control; a persistent gain under both reference prefixes and fixed targets would support reusable detail within this window contract. [Full evidence]({p}).\n"))
        if not completed: lines += ['| Awaiting qualified fits and paired profiles | — | — | — | — | — |']
        lines += ['', 'The 65,536 and 262,144 rows are clean heldout reference populations. The fixed-target row keeps the original 65,536-source targets while increasing competing references. Fitted512 support queries are a separate population and cannot identify an insertion penalty on their own. Coverage and candidate payload must remain exactly equal within each dimension pair.', '']
        movement=out/'movement.json'
        if movement.exists():
            v=read(movement)
            lines += ['| Alignment frame | Root-to-child median / root RMS | Sibling median / root RMS |', '|---|---|---|']
            for frame,data in v['frames'].items():
                q=data['groups']['all']['displacement_quantiles']
                lines.append(f'| {frame} | {q[0][1]:.4f} | {q[1][1]:.4f} |')
            lines += ['', f'[Boundary cohorts, planar/height components and raw movement]({movement}). Training-only alignment to a2Dplane leaves out-of-plane reflection unidentified. These measurements describe same-point view disagreement, not a continuous pan or an identified shared3Daxis.', '']
            events.append((str(movement),f"### {ds} — 3D detail frame disagreement\n\n**Test:** Same unseen points in root/child and sibling views after training-only alignment. **Changed:** Native3Dchart dimension with retained2Doverview. **Learned:** Movement is measured in both a native3Dreference frame and the original2Dplane. **Certainty:** Fixed-fit query-family summaries and tails; the planar gauge does not identify out-of-plane reflection. **Unanswered:** Seam-aware training and continuous boundary trajectories. **Distinguishing observation:** A separately registered shared-boundary constraint that reduces disagreement without erasing local quality. [Quantitative evidence]({movement}).\n"))
    lines += ['## Interpretation limits', '',
              'Validity, mechanism, utility and promotion remain separate. Passing numerical identity checks validates the comparison. Quality and movement then determine a scoped tradeoff; no outcome promotes a model or rejects the local-chart family. Full source-neighbor mass remains the denominator, including neighbors outside the selected window. Reused anchor arrays reduce experiment cost but do not constitute a new end-to-end insertion benchmark.']
    (DOCS/'native3d-detail.md').write_text('\n'.join(lines)+'\n')
    return events
