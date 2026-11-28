"""Question-centered atlas report and learning events, separate from numerics."""
from .common import *
import csv


def refresh():
    reg=ROOT/'registrations/hierarchy-atlas-v1.json'
    if not reg.exists():return []
    lines=['# Can frozen local charts map unseen points?', '',
        'The registered comparison uses 65,536 training points in each of OpenAlex and MONET. '
        'A training-only source hierarchy has 16 leaves. One global native 2D layout and 16 local layouts '
        'are fitted and then frozen. Heldout reference populations of 65,536 and 262,144 are inserted '
        'independently; all 4,096 exposed development queries stay out of fitting. '
        'The first 512 training points also receive a separate fitted-layout diagnostic.', '',
        'These are reusable chart maps with a fixed overview. Placement currently uses exhaustive source-anchor '
        'lookup and weighted interpolation. A chart returns the same new-point position regardless of which '
        'other new points arrive. Known training IDs retain their saved coordinates; the insertion routine is '
        'used only for family-disjoint unseen points. This contract differs from a feed-forward global network.', '',
        '| Control | What changes | What it identifies |','|---|---|---|',
        '| Root, all references | Global coordinates and all eligible references | Whole-map baseline with the same training support |',
        '| Root, selected window | Candidate membership only | Effect of filtering at unchanged coordinates |',
        '| Root, local anchors | Same window; insertion anchors restricted to that leaf | Effect of the insertion rule |',
        '| Local chart, selected window | Same candidate membership, anchor IDs and interpolation; trained coordinates change | Local geometry relative to the restricted-root control |',
        '| Inherited neural context | Existing 4M-trained network, identical evaluation population | Descriptive context; training information and cost differ |','',
        'Global and local graph targets and negative populations differ as part of the atlas construction. '
        'This is not an isolated network-capacity test. Coordinate agreement alone cannot establish useful detail. '
        'Every retrieval denominator remains the full source15 neighborhood, including neighbors outside the window.', '',
        f'[Frozen numerical registration]({reg}) · [Full stage forecasts]({ROOT/"registrations/hierarchy-atlas-job-forecast-v1.json"}) · '
        f'[Execution qualification repair]({ROOT/"registrations/hierarchy-atlas-execution-v2.json"})', '',
        'The full job bounds total 1.411 GPU-stage hours and 23.111 CPU-core hours. '
        'They are reservations for the initial investigation, not measured spending. '
        'All actual charges, including failed qualifications, remain in the shared batch ledger. '
        'No new embedding copy is stored. Serving requires the canonical support vectors in RAM in addition '
        'to the router and coordinates; reconstruction and lookup costs are explicitly measured.', '',
        'The added fixed-target comparison ranks the original 65,536-reference source neighbors among 262,144 candidates without changing coordinates. At fixed candidate budgets, this isolates added competition; current-target scoring separately measures changes in the source neighborhood. Fractional candidate budgets also grow with population.', '',
        '## Current evidence','']
    events=[];rows=[];profiles=[]
    for ds in ['openalex','monet']:
        folder=ROOT/'hierarchy'/ds/'atlas-v1'
        if (folder/'prepare.json').exists():
            p=read(folder/'prepare.json')
            lines.append(f"- {ds}: source/family audit and frozen router complete; leaf sizes {min(p['leaf_counts']):,}–{max(p['leaf_counts']):,}. No quality claim follows from partition completion.")
        for mode in ['global','local']:
            p=folder/(mode+'-fit.json')
            if p.exists():
                f=read(p);lines.append(f"- {ds}: [{mode} training-only layout complete]({p}); quality and unseen insertion are separate results.")
        p=folder/'projection.json'
        if p.exists():
            pval=read(p);lines.append(f"- {ds}: [frozen insertion, transition movement and prototype costs]({p}); source search, transfers and interpolation remain separately timed.")
        for pop in ['fitted','65536','262144','262144-fixed65536']:
            for model in ['root_all','root_window','root_local_anchors','local_window','neural_context']:
                p=folder/(pop+'-'+model+'.json')
                if not p.exists():continue
                v=read(p);g=v['groups']['all'];mean=g['recall_uncertainty']['mean']
                profiles.append((p,v));row=dict(dataset=ds,population=pop,model=model,queries=v['queries'],references=v['references'],
                    B15=mean[0],B250=mean[1],B2000=mean[2],fraction0001=mean[3],fraction001=mean[4],fraction01=mean[5],
                    coverage=g['coverage_uncertainty']['mean'][0],zero_B15=g['zero_recovery_fraction'][0],evidence=str(p))
                rows.append(row)
            p=folder/(pop+'-contrasts.json')
            if not p.exists():continue
            v=read(p)
            for c in v['comparisons']:
                ci=c['paired']['ci95_percentile'];m=c['paired']['mean']
                text=(f"{ds}, {pop}, {c['name']}: B15 change {100*m[0]:+.3f} percentage points "
                      f"[{100*ci[0][0]:+.3f}, {100*ci[0][1]:+.3f}]; B250 {100*m[1]:+.3f} "
                      f"[{100*ci[1][0]:+.3f}, {100*ci[1][1]:+.3f}].")
                lines+=['',text+f' [All paired outcomes and unchanged margins]({p}).']
                events.append((str(p)+':'+c['name'],f"### Frozen atlas — {ds}, {pop}, {c['name']}\n\n"
                    f"**Test:** {c['name']} with identical source truth, queries and reference population. "
                    f"**Changed:** The control described in the atlas report; maps remain frozen for new arrivals. "
                    f"**Learned:** {text} **Certainty:** Pointwise paired family intervals for one fixed fit and exposed query population. "
                    f"**Unanswered:** Larger support/populations, chart transitions and complete serving performance. "
                    f"**Distinguishing observation:** Useful fitted detail with weak heldout insertion motivates a source-anchor/insertion diagnosis; "
                    f"a local-coordinate benefit within matched windows supports a geometry mechanism; coverage or cost failures motivate separate interventions. "
                    f"[Full evidence]({p}).\n"))
    if not rows:
        lines+=['','No atlas quality or insertion outcome is available yet. The completed spatial-window ceiling study is a separate mechanism diagnostic.']
    else:
        lines+=['','## Full-population quality and window coverage','',
            '| Space / population | Method | B15 | B250 | B2000 | Coverage | Zero B15 |','|---|---|---:|---:|---:|---:|---:|']
        for row in rows:
            lines.append(f"| {row['dataset']} / {row['population']} | {row['model']} | {100*row['B15']:.2f}% | {100*row['B250']:.2f}% | {100*row['B2000']:.2f}% | {100*row['coverage']:.2f}% | {100*row['zero_B15']:.2f}% |")
        with (DOCS/'atlas-profiles.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        lines+=['','[Six-budget summary CSV](atlas-profiles.csv). Each linked numerical profile retains all conditional intervals, query tails, unreachable inverse targets, source excess, boundary/source-window cohorts and per-chart density.']
    lines+=['','## Validity and limits','',
        'The native-layout fixture replays exactly and verifies that the supplied graph was used. '
        'A restricted-scoring fixture exposed a limitation of the legacy dense diagnostic oracle: it leaves '
        'map-top15 diagnostics empty when a window contains zero true neighbors. Production tree scores '
        'were independently checked against a complete exact eligible-neighbor sort for those cases. '
        'Recall, ranks, ties and the full-source loss decomposition agree. The GPU adapter canonicalizes '
        'reversed NumPy views before transferring them to Torch. The original failed attempts remain recorded; '
        'no experimental threshold or production scoring definition was changed.', '',
        'The older GPU qualification ran once from an already submitted queue entry after its queue file was '
        'retired; its predicted array-stride failure is charged. The successor controller checks retirement '
        'again at worker launch. Both native fitting and other research branches continue independently.', '',
        'Fitted-support and heldout-reference diagnostics have different populations. Their difference '
        'does not isolate generalization error. Local coordinates are meaningful within a named chart; '
        'concatenating unrelated chart frames does not define global distances or global RNX. '
        'Training-support alignment supplies a separate transition measure, including possible reflections. '
        'All outcomes are exploratory; confirmation remains sealed.', '',
        '[Hierarchy plan](hierarchy-plan.md) · [Window coverage study](hierarchy-window-report.md) · [Resource ledger](resource-accounting.md)', '']
    (DOCS/'hierarchy-atlas-report.md').write_text('\n'.join(lines))
    return events
