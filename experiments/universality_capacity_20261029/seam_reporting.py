"""Living interpretation of the separately registered seam policy diagnostic."""
from .common import *


def refresh():
    reg=ROOT/'registrations/hierarchy-seam-policy-v1.json'
    if not reg.exists():return []
    lines=['# What do atlas boundaries cost?', '',
        'The frozen source hierarchy makes some nearby source points belong to different windows. '
        'This study measures the associated coordinate disagreement and tests one explicit view policy: '
        'use the unchanged overview for points within the registered source-boundary margin; use the local '
        'chart for all other points. The margin is the original H1 value, 0.1 training projection standard '
        'deviations at any ancestor split. It was fixed before atlas quality outcomes.', '',
        'The policy changes which existing view is selected. It does not move points, blend coordinates '
        'or repair agreement between charts. Avoiding a transition is not evidence that the transition '
        'became smooth. Same-point sibling disagreement and root-to-child movement are reported separately, '
        'after frame alignment fitted only on training support.', '',
        'Both datasets use the same 4,096 development queries and full source-neighbor denominators at '
        '65,536 and 262,144 heldout references. A third condition preserves the original 65,536-reference '
        'targets while adding candidates. Exact existing rank arrays are combined by the predeclared rule; '
        'the code recomputes inverse budgets and verifies full-mass accounting. A qualification fixture '
        'also matches independent dense scoring for each selected view, including source and map ties.', '',
        f'[Registration]({reg}) · [Qualification]({ROOT/"reports/seam-policy-qualification-v1.json"}) · '
        '[Atlas controls](hierarchy-atlas-report.md) · [Resource ledger](resource-accounting.md)', '',
        'Eight independent CPU stages are bounded by 1.133 CPU-core hours, 0 GPU-stage hours and '
        '0.028 GiB of summed stage disk reservations. These are bounds, not spending. Each population '
        'can finish independently. Complete serving latency and a trained agreement/overlap intervention '
        'remain separate follow-ups.', '', '## Current evidence', '']
    events=[];found=False
    for ds in ['openalex','monet']:
        folder=ROOT/'hierarchy'/ds/'atlas-v1'
        op=folder/'overview-routing-prepare-v1.json'
        if op.exists():
            found=True;overview=read(op);train=overview['training']
            old=train['source']['mean_edge_coverage'];new=train['overview']['mean_edge_coverage']
            lines+=['',f'### {ds}: route through the learned overview?', '',
                    'One new partition uses the frozen global 2D chart with the qualified spatial tree rule. '
                    'Training support, graph and global coordinates stay fixed. The original source tree remains the control.','',
                    '| Windows | Source-tree training coverage | Overview-tree training coverage |',
                    '|---:|---:|---:|']
            for n,a,b in zip([1,2,4,8,16],old,new):lines.append(f'| {n} | {100*a:.2f}% | {100*b:.2f}% |')
            lines+=['',f'[Training evidence]({op}). This diagnoses a partition recipe. It does not establish unseen routing or new local-chart quality.','']
            events.append((str(op),f'### Overview routing — {ds}, frozen training support\n\n'
                '**Test:** One spatial tree on the learned overview versus the original source tree, with the same support and graph. '
                '**Changed:** Partition recipe only; no chart coordinates move. '
                f'**Learned:** At 16 windows, training-edge coverage changes from {100*old[-1]:.2f}% to {100*new[-1]:.2f}%. '
                '**Certainty:** Exact descriptive counts for this fixed training graph. '
                '**Unanswered:** Generalization through frozen overview insertion and the resulting payload. '
                '**Distinguishing observation:** The preregistered heldout coverage comparison, followed by matched local charts if warranted. '
                f'[Evidence]({op}).\n'))
        ep=folder/'overview-routing-evaluation-v1.json'
        if ep.exists():
            found=True;overview=read(ep)
            for tier,v in overview['tiers'].items():
                g=v['groups']['all'];ci=g['paired_coverage_payload']
                lines+=['',f'### {ds}: overview routing at {int(tier):,} unseen references','',
                        '| Windows | Source-tree coverage | Overview-tree coverage | Paired change, pp [95% CI] | Mean payload, source → overview |',
                        '|---:|---:|---:|---:|---:|']
                for j,n in enumerate(overview['window_counts']):
                    before=g['source'][j];after=g['overview'][j];lo,hi=ci['ci95_percentile'][j]
                    lines.append(f'| {n} | {100*before["coverage"]["mean"][0]:.2f}% | {100*after["coverage"]["mean"][0]:.2f}% | {100*ci["mean"][j]:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}] | {before["payload_mean"]:,.0f} → {after["payload_mean"]:,.0f} |')
                lines+=['',f'[Tails, zero coverage, boundary cohorts, payload and invariants]({ep}). '
                        'Overview routing requires the existing full-support root insertion. The small tree lookup time excludes that cost.','']
                lo,hi=ci['ci95_percentile'][4]
                events.append((str(ep)+':'+tier,f'### Overview routing — {ds}, {tier} unseen references\n\n'
                    '**Test:** Fixed source-tree versus overview-tree windows on the same independently inserted points and full-source targets. '
                    '**Changed:** Membership only, without coordinate fitting. '
                    f'**Learned:** At 16 windows, overview coverage changes {100*ci["mean"][4]:+.2f} percentage points '
                    f'[{100*lo:+.2f}, {100*hi:+.2f}]; mean payload changes from {g["source"][4]["payload_mean"]:,.0f} to {g["overview"][4]["payload_mean"]:,.0f}. '
                    '**Certainty:** Conditional paired family intervals on fixed models and 4,096 development queries. '
                    '**Unanswered:** Local chart quality, seams and complete serving cost. '
                    '**Distinguishing observation:** Matched window/anchor/geometry controls under the alternate frozen partition. '
                    f'[Evidence]({ep}).\n'))
        tp=folder/'training-level-ceilings-v1.json'
        if tp.exists():
            found=True;training=read(tp)
            lines+=['',f'### {ds}: training edges across hierarchy levels','',
                    '| Windows | Retained source15 edges | Mean support payload |',
                    '|---:|---:|---:|']
            for n,cost,coverage in zip(training['window_counts'],training['mean_support_payload'],training['mean_edge_coverage']):
                lines.append(f'| {n} | {100*coverage:.2f}% | {cost:,.0f} |')
            lost=training['source_mass_lost_at_each_split_mean']
            lines+=['',f'The final sibling split excludes {100*lost[-1]:.2f} percentage points; earlier splits exclude {100*sum(lost[:-1]):.2f} points in total. '
                    f'[Exact frozen-support evidence]({tp}). These are descriptive training-edge fractions. They do not establish heldout coverage, chart quality or seam smoothness.','']
            events.append((str(tp),f'### Frozen training hierarchy — {ds}\n\n'
                '**What did we test?** The already registered source-edge exclusion diagnosis, released independently of GPU insertion. '
                '**What changed?** Candidate ancestry at the same frozen support and graph. '
                f'**What did we learn?** Sixteen leaves retain {100*training["mean_edge_coverage"][-1]:.2f}% of training source15 edges. '
                f'The final split loses {100*lost[-1]:.2f} points; the earlier splits lose {100*sum(lost[:-1]):.2f}. '
                '**How certain?** Exact descriptive counts over this fixed support graph, without an unseen-query or edge-independence claim. '
                '**Unanswered?** The corresponding unseen coverage and geometry. '
                '**Distinguishing observation?** Heldout level profiles showing whether exclusion occurs at the same ancestors, '
                f'then a matched overlap or routing intervention. [Evidence]({tp}).\n'))
        lp=folder/'level-ceilings-v1.json'
        if lp.exists():
            found=True;levels=read(lp)
            if tp.exists():
                assert all(abs(a-b)<1e-12 for a,b in zip(training['mean_edge_coverage'],levels['training']['mean_edge_coverage']))
            for tier,v in levels['tiers'].items():
                g=v['groups']['all'];ci=g['coverage_and_payload_mean_intervals'];m=ci['mean'];bounds=ci['ci95_percentile']
                lines+=['',f'### {ds}: source-window ceilings at {int(tier):,} unseen references','',
                    '| Windows | Full-source15 coverage | Conditional 95% interval | Mean loaded references |',
                    '|---:|---:|---:|---:|']
                for j,n in enumerate(levels['window_counts']):
                    lines.append(f'| {n} | {100*m[j]:.2f}% | [{100*bounds[j][0]:.2f}, {100*bounds[j][1]:.2f}]% | {m[5+j]:,.0f} |')
                lines.append(f'\n[All levels, boundary cohorts and training-edge decomposition]({lp}). This is an exclusion ceiling; internal charts have not been fitted.')
                last=g['source_mass_lost_at_each_split_mean'][-1]
                events.append((str(lp)+':'+tier,f'### Source hierarchy levels — {ds}, {tier}\n\n'
                    '**Test:** Full-source neighbor coverage and payload at every level of the frozen source tree. '
                    '**Changed:** Candidate-window ancestry only, with coordinates and source truth fixed. '
                    f'**Learned:** The16leaf window retains {100*m[4]:.2f}% source15 mass '
                    f'[{100*bounds[4][0]:.2f}, {100*bounds[4][1]:.2f}] while loading {m[9]:,.0f} references on average. '
                    f'The last sibling split alone excludes {100*last:.2f} percentage points. '
                    '**Certainty:** Conditional family intervals on the exposed4096query role and this fixed partition. '
                    '**Unanswered:** Whether overlapping or intermediate charts deliver useful geometry at that payload. '
                    '**Distinguishing observation:** A matched intervention aimed at the levels where exclusion actually arises, '
                    f'with full-source quality and cost retained. [Evidence]({lp}).\n'))
        p=folder/'seam-movement-v1.json'
        if p.exists():
            found=True;v=read(p);g=v['groups']['all'];q=g['displacement_quantiles']
            message=(f"{ds}: median root-to-child displacement {q[0][1]:.3f} root RMS; "
                     f"median sibling disagreement {q[1][1]:.3f} root RMS. "
                     'Boundary and last-split cohorts are retained in the linked profile.')
            lines.append(message+f' [Movement and conditional intervals]({p}).')
            events.append((str(p),f'### Atlas boundary movement — {ds}\n\n'
                f'**Test:** Same points in frozen chart views after training-only frame alignment. **Changed:** View only. '
                f'**Learned:** {message} **Certainty:** Fixed atlas and exposed query families; no perceptual threshold. '
                '**Unanswered:** Whether disagreement arises from chart geometry, support restriction or interpolation, '
                'and how it appears during a continuous boundary crossing. **Distinguishing observation:** '
                f'A matched overlap/agreement intervention retaining local quality. [Evidence]({p}).\n'))
        for pop in ['65536','262144','262144-fixed65536']:
            p=folder/(pop+'-parent-fallback-v1.json')
            if not p.exists():continue
            found=True;v=read(p);g=v['groups']['all'];c=v['comparisons'][0]['paired'];mean=c['mean'];ci=c['ci95_percentile']
            message=(f"{ds}, {pop}: {100*v['fallback_fraction']:.2f}% of queries use the overview. "
                     f"Against always-local, B15 changes {100*mean[0]:+.3f} percentage points "
                     f"[{100*ci[0][0]:+.3f}, {100*ci[0][1]:+.3f}], and coverage changes "
                     f"{100*mean[12]:+.3f} points. Mean selected-view payload is "
                     f"{g['loaded_candidates']['mean']:,.0f} references per query.")
            lines+=['',message+f' [All budgets, tails, inverse targets, costs and paired controls]({p}).']
            events.append((str(p),f'### Parent fallback — {ds}, {pop}\n\n'
                '**Test:** The predeclared source-boundary policy versus always-local and always-root views. '
                f'**Changed:** View selection; every coordinate remains fixed. **Learned:** {message} '
                '**Certainty:** Conditional paired family intervals on fixed fits; loaded candidates are not latency. '
                '**Unanswered:** Whether overlap or shared geometry offers a better detail/movement/payload tradeoff. '
                '**Distinguishing observation:** An intervention that recovers boundary relationships while preserving '
                f'the same full-source denominator and useful local detail. [Evidence]({p}).\n'))
    if not found:lines.append('No seam-policy or atlas-movement outcome is available yet. The study awaits the frozen atlas; this is a registered question, not a result.')
    lines+=['','## Interpretation limits','',
        'The root and local frames retain their own density profiles. Mixing a view choice across queries '
        'does not create one global metric space. Sibling charts share a parent split; the last-split cohort '
        'is reported separately from points near any ancestor boundary. These observational cohorts do not '
        'identify one cause of disagreement. The original H1 useful-effect margins are retained for policy '
        'quality contrasts; movement has no retrofitted pass threshold. Promotion is not assessed.','']
    (DOCS/'seam-report.md').write_text('\n'.join(lines))
    return events
