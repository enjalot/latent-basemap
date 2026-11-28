"""Small entry point into the campaign's distinct benchmark and research views."""
from .common import *


def run():
    ended=datetime.now(timezone.utc)>=datetime.fromisoformat(read(ROOT/'campaign.json')['deadline_utc'])
    path=sorted((ROOT/'reports/campaign-inventories-v3').glob('*.json'))[-1]
    inventory=read(path);totals=inventory['benchmark_totals'];bindings=dict(inventory=bind(path))
    rows=[]
    cp=ROOT/'reports/round19-query-multistart-composition-delivery-latest.json'
    if cp.exists():
        composition=read(cp);bindings['four_start_compositions']=bind(cp)
        for case in composition['cases']:
            label=case.get('composition_case',{}).get('key',case.get('key',''))
            if label not in ['support2m-cold','support2m-occupancy','support4m-cold','support4m-occupancy']:continue
            methods=[r for r in case.get('conditions',[]) if r['method']=='querymultistart_ff4_s2']
            if methods:rows.append(dict(case=label,values=methods[0]['means']))
    r28=ROOT/'reports/dimensional-annealing/support2m-reference1m-direct512-dimensional-annealing-source.json'
    source=read(r28) if r28.exists() else None
    if source:bindings['round28_source']=bind(r28)
    transfer=ROOT/'reports/dimensional-annealing/transfer-admitted.json'
    decision=read(transfer) if transfer.exists() else None
    if decision:bindings['round28_transfer']=bind(transfer)
    r29_path=ROOT/'reports/density-transport-evaluation/diffusion_radius-vs-native-density-comparison.json'
    r29=read(r29_path) if r29_path.exists() else None
    if r29:bindings['round29_density']=bind(r29_path)
    r29_transfer=ROOT/'reports/density-transport-evaluation/transfer-admitted.json'
    r29_decision=read(r29_transfer) if r29_transfer.exists() else None
    if r29_decision:bindings['round29_transfer']=bind(r29_transfer)
    racing_path=ROOT/'registrations/round30-query-racing-v1.json'
    if racing_path.exists():bindings['query_racing']=bind(racing_path)
    racing_delivery=ROOT/'reports/query-racing-delivery-latest.json'
    racing=None
    if racing_delivery.exists():
        pointer=read(racing_delivery);racing=read(pointer['report']['path']);bindings['query_racing_results']=pointer['report']
        rows=[dict(case=f"{r['support_rows']//1000000}M / {r['arm']}",values=[r[k] for k in ['B15','B250','B2000','fraction_0.01pct','fraction_0.1pct','fraction_1pct']])
            for r in racing['metrics'] if r['view']=='global' and r['reference_rows']==4000000 and r['arm'] in ['four_start','halving8to4','uniform8']]
    ladder_path=ROOT/'reports/query-multistart-reference-ladder/prospective8m-check.json'
    ladder=read(ladder_path) if ladder_path.exists() else None
    if ladder:bindings['nested_reference_forecast_check']=bind(ladder_path)
    lines=['# Latent basemap: 48-hour research campaign','',
        f'Updated {now()}. The campaign {"ended at" if ended else "runs through"} 2026-10-26 14:37 UTC, with the original three-hour tail reserved for verification.',
        '',f"The latest resource inventory has **{totals['fit_review_passed']}/{totals['conditions']} canonical 4M fits reviewed** and **{totals['complete_public_score_panels']}/{totals['expected_public_score_panels']} public score panels complete**. The [benchmark matrix](benchmark-progress.md) tracks fit reviews and public panels independently. The [full 4M panel view](canonical-4m-public-panels.md) retains every query/reference role; the [fixed-reference scaling view](canonical-scaling.md) compares retrieval, FFR, density and candidate-budget tails across all registered training sizes.",
        '', '[Decision brief and handoff](campaign-handoff.md) · [Metric coverage audit](metric-scope-coverage.md) · [Canonical cohorts and tails](canonical-cohorts.md) · [Bound research artifacts](best-experiment-artifacts.md)',
        '', '## Stronger query placement at 4M references', '',
        'These are reference-refitted OpenAlex maps: all 4M projection-reference positions are fitted inside fixed owners, and 4,096 public development queries are inserted independently. Actual source support is 2M or 4M. They are a different evaluation from the canonical parametric/UMAP matrix.', '',
        '| Actual support / query placement | B15 | B250 | B2000 | FFR 0.01% | FFR 0.1% | FFR 1% |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in rows:lines.append('| '+r['case']+' | '+' | '.join(f'{100*v:.3f}%' for v in r['values'])+' |')
    lines+=['','The [four-start composition report](round19-query-multistart-compositions.md) includes all ten registered maps, paired effects, failures and pending conditions. The [local-seed replication](query-multistart-local-seeds.md) adds the winning inserter to both already planned seed43/44 maps. The [nested projection-reference ladder](query-multistart-reference-scaling.md) fills its missing 1M/2M projection comparisons, with an 8M prediction required before any new 8M multi-start outcome. The [matched support/reference grid](matched-support-reference.md) keeps source-support and fitted-reference size separate. Do not infer a support effect by subtracting unrelated reference populations.','',
        *(['The matched projection-reference 8M check is complete: four-start B15 is '
            f"{100*ladder['records'][1]['observed_means'][0]:.3f}%, versus the frozen linear prediction "
            f"{100*ladder['records'][1]['errors']['linear']['prediction'][0]:.3f}%. "
            'Broader-budget errors remain visible in the [six-metric forecast check](query-multistart-reference-scaling.md); the B15 agreement does not establish a universal scaling law.',''] if ladder else []),
        '## Current experiment and closed alternatives','',
        'The fitted-3D four-start map reaches 33.346% B15 on 1M heldout references at actual 2M support, versus 31.501% for matched native 2D. Its FFR1% lower-bound guard fails, so that transfer is closed. The [voxel query report](query-voxel.md) retains the complete six-budget comparison. These values are not 4M-reference scores.','',
        'The 32-plane search also closes: no original owner benefits over native 2D, and both fallback hybrids retain the native layout. See [projection pursuit](plane-pursuit.md).','']
    if source:
        values={r['arm']:r for r in source['arms']}
        lines.append('The next controlled source screen completes: native250 '+f"{100*values['native250']['mean_source_recall']:.3f}%"+
            ', abrupt250 '+f"{100*values['abrupt250']['mean_source_recall']:.3f}%"+
            ', and anneal250 '+f"{100*values['anneal250']['mean_source_recall']:.3f}%"+
            ' reference source15 recall. Source outcomes are not independent-query retrieval.')
        if decision is None:lines+=['','Independent-query evaluation is pending after the registered source admission.']
        else:lines+=['','Its independent-query transfer decision is '+('admitted for the full matched roster.' if decision['transfer_admitted'] else 'closed; the source gain did not establish an admissible transfer.')]
    else:lines+=['The controlled abrupt-versus-gradual dimensional-collapse source screen is running.']
    lines+=['','[Dimensional-annealing results](dimensional-annealing.md) retain both native controls and all candidate outcomes. Its [protocol](next-dimensional-annealing.md) fixes the extra-optimization dose, source and query gates, and conditional scale comparisons. The [density decomposition](density-owner-decomposition.md) separates association within and between fixed owners. The [whole-owner resampling audit](density-owner-bootstrap.md) compares all 16 frozen density contrasts with their original anchor-bootstrap intervals and reports delete-owner influence; it changes no primary gate.','']
    if r29:
        p=r29['paired'];lo,hi=p['interval95'][2]
        lines+=['The [density-transport experiment](round29-density-transport.md) adapts diffusion cartograms to fixed tile walls. '
            f"At 2M support and 1M heldout references, exact density correlation rises from {p['estimates'][0]:.4f} to {p['estimates'][1]:.4f}, "
            f"a {p['estimates'][2]:+.4f} change with pointwise paired interval [{lo:+.4f}, {hi:+.4f}]. "
            'It retains a uniform-target control and the failed owner-size calibration screen. '
            +('Independent query guards remain pending; density alone does not authorize scaling.' if r29_decision is None else
                'The registered density/query gate '+('admits the [matched 2M/4M transfer](density-transport-scaling.md), retaining both treatments at every cell.' if r29_decision['transfer_admitted'] else 'closes this transfer.')),'']
    if racing_path.exists():
        lines+=['The [query-search allocation experiment](query-racing.md) compares six uniform starts, eight starts pruned to four after one pass, '
            'and eight unpruned starts. The first two match maximum search sweeps. It retains the existing four-start comparator, actual proposal/compute costs, '
            'all six retrieval budgets, and an unchanged reference map. All three candidates now pass at all four matched cells. '
            'At4M support and4M references, selective search reaches32.2445% B15, versus30.9538% with four starts. '
            'Uniform8 reaches32.2461%, while selective search uses about24.5% less measured query-search CPU. '
            'The timing excludes inherited lookup and preparation, and does not establish end-to-end latency.','']
    linear_path=ROOT/'registrations/round32-linear-density-flow-probe-v1.json'
    if linear_path.exists():
        bindings['linear_density_flow']=bind(linear_path)
        lines+=['The [linear density-flow screen](linear-density-flow.md) now has a complete [matched-scale comparison](linear-density-flow-scaling.md): twenty query maps and all eight treatment gates. The radius target passes three of four cells, including actual4M support/4M references; the2M/4M cell misses only the minimum density gain. Transport CPU is37–40% of matched heat transport, with nearly identical density and all query noninferiority guards intact. Uniform targets fail the required native-density improvement. Transport cost excludes original fitting and query placement.','']
    triangular_path=ROOT/'reports/round34-triangular-density-transport-probe-v1.json'
    if triangular_path.exists():
        bindings['triangular_density_source']=bind(triangular_path)
        triangular=read(triangular_path)
        lines+=['The [triangular CDF transport screen](triangular-density-transport.md) retains both coordinate orders and uniform-target controls. '
            +('Its initial source gate admits all-owner replication.' if triangular['full_owner_replication_admitted'] else
              'Both radius-target orders fail the original source-quality guards despite using about3–4% of the linear transport CPU. No full-owner or4M extension is admitted.'),'']
    composed_path=ROOT/'registrations/round35-composed-density-transport-probe-v1.json'
    if composed_path.exists():
        bindings['composed_density_registration']=bind(composed_path)
        composed_result=ROOT/'reports/round35-composed-density-transport-probe-v1.json'
        composed_text=('The [composed density-correction screen](composed-density-transport.md) applies a half triangular displacement, '
            'transports the correction density using the exact inverse and Jacobian, then applies a full opposite-order correction. '
            'It retains all six earlier controls, both composed orders and uniform targets. The original source-quality and cost guards remain, '
            'with an added 0.5% per-owner residual-mass error limit. ')
        if composed_result.exists():
            bindings['composed_density_source']=bind(composed_result);result=read(composed_result)
            full_path=ROOT/'reports/round35-composed-density-transport-full-source-v1.json'
            if full_path.exists():
                bindings['composed_density_full_source']=bind(full_path);full=read(full_path)
                composed_text+=('The full-owner source guard passes; independent-query and exact-density guards are required next.' if full['full_owner_replication_admitted'] else
                    'Both orders passed the small screen but fail the full1M-reference source-neighbor guard: losses of about.00108 exceed the.001limit. No query or4M transfer is admitted.')
            else:
                composed_text+=('The initial source gate admits the complete ten-arm all-owner replication.' if result['full_owner_replication_admitted'] else
                    'Both candidates fail the source screen; no all-owner or4M extension is admitted.')
        else:composed_text+='The qualified sixteen-owner source screen is queued; query and4M admission remain closed.'
        lines+=[composed_text,'']
    branch_path=ROOT/'reports/spatial-branch-search-pilot/summary.json'
    if branch_path.exists():
        bindings['spatial_branch_pilot']=bind(branch_path);branch=read(branch_path)
        lines+=['The [spatial branch-search pilot](spatial-branch-search.md) explores optimistic rectangle bounds inside each original owner. '
            +('Its source/cost gate admits the full source panel.' if branch['full_query_panel_admitted'] else
              'Both candidates stop at the256-query pilot: mean source-proxy gains of.00182and.00312miss the frozen.005minimum, despite passing cost and containment guards. No new global query score or4M extension is admitted.'),'']
    ray_path=ROOT/'reports/source-directed-ray-search-pilot/summary.json'
    if ray_path.exists():
        bindings['source_directed_ray_pilot']=bind(ray_path);ray=read(ray_path)
        lines+=['The [source-directed ray follow-up](source-directed-ray-search.md) uses source sites and a diverse four-position beam to explore rank regions. '
            +('Its pilot admits the full source panel.' if ray['full_query_panel_admitted'] else
              'Both site candidates stop at the pilot: gains of.00234and.00417remain below.005. All cost and ownership guards pass; independent retrieval is not opened.'),'']
    vertices_path=ROOT/'reports/bisector-vertex-search-pilot/summary.json'
    if vertices_path.exists():
        bindings['bisector_vertex_pilot']=bind(vertices_path)
        lines+=['The [combined query-search pilots](query-search-pilots.md) also retain the bisector-vertex follow-up. '
            'Its two candidates gain .00130 and .00260 on the same 256-query source panel, below the frozen .005 threshold. '
            'All three search families stop at their pilots; the shared figure compares source gains, changed-query fractions and measured incremental work.','']
    local_path=ROOT/'registrations/round39-local-neighbor-routing-v1.json'
    if local_path.exists():
        bindings['local_neighbor_routing']=bind(local_path)
        lines+=['The [query-local routing experiment](local-neighbor-routing.md) selects complete tiles from the existing training neighbors of each query’s source anchors. '
            'It tests ordinary and reciprocal boundary context against both bulk12 and boundary025, with identical per-query tile counts and unchanged coordinates. '
            'Every transfer requires the stronger baseline’s recall guard and the original loading limits.','']
    budget_path=ROOT/'reports/budgeted-tile-routing/transfer-admitted.json'
    if budget_path.exists():
        bindings['budgeted_tile_routing']=bind(budget_path);budget=read(budget_path)
        lines+=['The [strict-payload tile selector](budgeted-tile-routing.md) uses conservative integer-cost allocation under each query’s original bulk12 point budget. '
            +('Its initial guards admit the complete matched roster.' if budget['transfer_admitted'] else
              'Its best source-context arm gains .00221 FFR1 with about .97% less mean loading, but misses the frozen .003 effect threshold. No4M transfer is admitted. '
              'Both unconstrained local-boundary controls and all individual payload bounds are retained.'),'']
    quadrant_path=ROOT/'registrations/round41-anchor-quadrant-routing-v1.json'
    if quadrant_path.exists():
        bindings['anchor_quadrant_routing']=bind(quadrant_path)
        lines+=['The [fixed-quadrant routing experiment](anchor-quadrant-routing.md) subdivides existing owners without moving points. '
            'An inverted reference-anchor index estimates source-neighbor mass; whole-owner and quadrant variants use the same utility and per-query point budget. '
            'The full original query owner stays mandatory. The frozen gate also limits mean and maximum request counts, with all three prior controls replayed by the exact evaluator.','']
        quadrant_gate=ROOT/'reports/anchor-quadrant-routing/support4m-ref4m/gate.json'
        if quadrant_gate.exists():
            bindings['anchor_quadrant_actual4m_gate']=bind(quadrant_gate)
            q=read(quadrant_gate);candidate=next(r for r in q['records'] if r['arm']=='anchor_quadrant050')
            score=read(candidate['score']['path']);delta=candidate['paired_recall_differences']['bulk12_replay']['mean'][5]
            lines += [f"At actual 4M support and 4M references, quadrant050 raises FFR1 to {100*score['means'][5]:.2f}% (a {100*delta:.2f} percentage-point gain), "
                f"with {100*(1-candidate['mean_loading_ratio_to_bulk12']):.2f}% less mean payload and {100*(candidate['mean_request_ratio_to_bulk12']-1):.1f}% more mean requests. "
                'Every query respects its original payload bound; B15 is unchanged. Both eligible quadrant settings pass at all four matched cells. '
                '[Fixed window examples](anchor-quadrant-windows.md) show the layout and disclose the one example selected after outcomes.','']
    mixed_path=ROOT/'registrations/round42-mixed-resolution-routing-v1.json'
    if mixed_path.exists():
        bindings['mixed_resolution_routing']=bind(mixed_path)
        lines+=['The [mixed-resolution follow-up](mixed-resolution-routing.md) chooses whole owners and quadrant subsets together, charging exact subtree requests under the same point budget. '
            'Its transfer gate requires an additional FFR1 gain over the stronger quadrant050 control, with a grouped-flat ablation and a coarser-capacity diagnostic.','']
        mixed_gate=ROOT/'reports/mixed-resolution-routing/support4m-ref4m/gate.json'
        if mixed_gate.exists():
            bindings['mixed_resolution_actual4m_gate']=bind(mixed_gate)
            g=read(mixed_gate);r=next(v for v in g['records'] if v['arm']=='mixed050_u256');score=read(r['score']['path'])
            lines += [f"The primary mixed050 selector passes at all four matched cells. At actual 4M/4M its FFR1 is {100*score['means'][5]:.2f}%, "
                f"adding {100*r['paired_recall_differences']['anchor_quadrant050_replay']['mean'][5]:.2f} percentage points over quadrant050. "
                f"Mean loading is {r['mean_loading_ratio_to_bulk12']:.4f} times bulk12 and mean requests {r['mean_request_ratio_to_bulk12']:.4f} times bulk12. "
                'Every query retains its original payload bound and B15 remains unchanged. The 25% mixed selector fails the stronger recall comparison; all failures and diagnostic controls remain visible.','']
    priced_path=ROOT/'registrations/round43-priced-fine-routing-v1.json'
    if priced_path.exists():
        bindings['priced_fine_routing']=bind(priced_path)
        lines+=['The [deeper fixed-grid screen](priced-fine-routing.md) adds another subdivision and selects subtrees using a finite grid of payload and request prices. '
            'It keeps the mixed050 incumbent, compares coarse and fine resolution, and requires a further gain over mixed050 before transfer.','']
        final_priced=ROOT/'reports/priced-fine-routing/support4m-ref4m/gate.json'
        if final_priced.exists():
            bindings['priced_fine_actual4m_gate']=bind(final_priced)
            g=read(final_priced);r=next(v for v in g['records'] if v['arm']=='priced_fine075');score=read(r['score']['path'])
            lines += [f"The 75% fine-grid variant passes all four matched cells and reaches {100*score['means'][5]:.2f}% FFR1 at actual 4M/4M. "
                f"Its mean payload is {100*(1-r['mean_loading_ratio_to_bulk12']):.2f}% below bulk12, while mean requests rise {100*(r['mean_request_ratio_to_bulk12']-1):.1f}%. "
                'The 50% primary variant misses the .003 effect threshold at both 4M-reference cells; those failures remain visible. '
                '[Window examples](priced-fine-windows.md) preserve all positions and disclose the selected illustration.','']
    balanced_path=ROOT/'registrations/round44-balanced-anchor-routing-v1.json'
    if balanced_path.exists():
        bindings['balanced_anchor_routing']=bind(balanced_path)
        lines+=['The [balanced-anchor follow-up](balanced-anchor-routing.md) separates mixture weight from finer cells and tests concave coverage of the fifteen individual source anchors. '
            'It reuses both existing indexes and three exact controls. Transfer requires an additional gain over fine075 under the same point and request constraints.','']
        decision=ROOT/'reports/balanced-anchor-routing/transfer-admitted.json'
        if decision.exists() and not read(decision)['transfer_admitted']:
            bindings['balanced_anchor_closure']=bind(decision)
            lines+=['The initial screen closes without transfer. Fine100 gains .405 percentage points over fine075 but exceeds the mean request cap; balanced tau1 gains .200 points and misses the .300-point effect threshold. All eight policies and failed guards remain in the report.','']
    screened_path=ROOT/'registrations/round45-screened-incumbent-routing-v1.json'
    if screened_path.exists():
        bindings['screened_incumbent_routing']=bind(screened_path)
        lines+=['The [exact-output cost screen](screened-incumbent-routing.md) uses a conservative integer bound to skip intermediate selectors only when their output cannot win. '
            'It reconstructs the cached routing pipeline, verifies every original output and measures intermediate construction plus final covers. Retrieval, density and geometry are unchanged.','']
        complete=list((ROOT/'reports/screened-incumbent-routing').glob('*/summary.json'))
        if len(complete)==4:
            lines+=['All four cells replay exactly. Measured cached-pipeline CPU savings are 18–24%; both 1M-reference cells pass the 20% total-work target, while both 4M-reference cells miss it. All p95 guards pass. These are scoped workstation measurements, not end-to-end latency.','']
    pseudocount_path=ROOT/'registrations/round46-anchor-pseudocount-routing-v1.json'
    if pseudocount_path.exists():
        bindings['anchor_pseudocount_routing']=bind(pseudocount_path)
        lines+=['The [count-dependent smoothing experiment](anchor-pseudocount-routing.md) is complete at all32 policy cells. Tau2 passes initially and tau4 passes at4M support/4M references; no fixed pseudo-count passes every scale. Higher gains often breach the request cap. The [expected-incidence scaling rule](anchor-pseudocount-scaling.md), frozen before the three transfer outputs, also passes two of four cells. Fine075 remains the routing control that passes all four. Density and geometry are unchanged.','']
    fusion_path=ROOT/'registrations/round47-query-window-fusion-v1.json'
    if fusion_path.exists():
        bindings['query_window_fusion']=bind(fusion_path)
        lines+=['The [query/window composition](query-window-fusion.md) combines selective search with the exact frozen fine075 windows, keeping every point inside its original owner. It passes all four matched cells with identical payload, coverage and request counts to the original fine075 router. At4M support/4M references it combines32.2445% B15 with86.6553% FFR1. Reciprocal rank fusion improves wider-budget retrieval but loses B15 against selective search in all four cells, so its original primary gate fails. These are fixed-window retrieval scores; reference geometry is unchanged.','']
    window_query=ROOT/'reports/window-aware-query/projection-v2/pilot.json'
    if window_query.exists():
        bindings['window_aware_query_screen']=bind(window_query)
        lines+=['The [window-aware query screen](window-aware-query.md) recomputes source neighbors inside that same loaded union. It closes at128 queries: the full-window objective gains .3125 percentage points but loses .625 points on the original owner objective; the guarded version gains only .15625 points. Neither clears the frozen source gates, so no independent-query or4M result is inferred.','']
    diverse_query=ROOT/'reports/query-diversity/pilot.json'
    if diverse_query.exists():
        bindings['query_diversity_screen']=bind(diverse_query)
        lines+=['The [fifteen-start and diversity screen](query-diversity.md) also closes before full evaluation. Score-only and determinant-based pruning gain .2604/.2083 source-proxy percentage points, below the .5-point gate, at about2.6 times halving search CPU including fallback. Both exact eight-start controls replay. Previously frozen six-budget forecasts remain explicitly unobserved.','']
    racing_ladder=ROOT/'registrations/query-racing-reference-ladder-v1.json'
    if racing_ladder.exists():
        bindings['query_racing_reference_ladder']=bind(racing_ladder)
        lines+=['The [nested-reference search replication](query-racing-reference-ladder.md) completes all four1M/2M/4M/8M projection prefixes with fixed2M support and the original256-to512 hierarchy. All three search allocations pass their gates at every scale. At8M, halving reaches31.3216% B15 and75.4557% FFR1. Relative to4M, B15 changes−0.2816 percentage points with an interval spanning zero, while FFR1 improves1.7025 points. Frozen power forecasts are close for B15 but overpredict FFR1 by1.4238 points. This is separate from the direct512 support grid; all forecasts, misses, budgets and costs remain exported.','']
    racing_seeds=ROOT/'registrations/query-racing-local-seed-replication-v1.json'
    if racing_seeds.exists():
        bindings['query_racing_local_seeds']=bind(racing_seeds)
        lines+=['The [selective-search seed extension](query-racing-local-seeds.md) reuses both already scheduled local-seed43/44 occupancy maps. It waits for the nested4M seed42 halving gate, retains all three search allocations, and preserves the canonical-neural fit barrier. This is a fixed2M-support/original-hierarchy replication; it does not replicate the separate actual4M-support map. No new fit is added.','']
    backoff=ROOT/'reports/hierarchical-backoff-routing/transfer-admitted.json'
    if backoff.exists():
        bindings['hierarchical_backoff']=bind(backoff)
        lines+=['The [hierarchical-backoff experiment](hierarchical-backoff-routing.md) closes after its initial4096-query cell. All three new policies fail the original FFR1 gain requirement. Singleton hierarchy improves the expected categorical Brier score from.71510 to.69481 and lowers unsupported true-neighbor mass from5.638% to4.111%, but its FFR1 changes by−.0456 percentage points. The [outside-owner decomposition](backoff-residual-diagnostics.md) places99.432% of the Brier improvement inside the already mandatory owner; flat tau2 predicts the selectable outside regions better. No4M transfer is admitted.','']
    kernel_path=ROOT/'reports/routing-kernel-cost-delivery-latest.json'
    optional_tree=ROOT/'registrations/round51-optional-tree-routing-v1.json'
    if optional_tree.exists():
        bindings['optional_tree_routing']=bind(optional_tree)
        decision=ROOT/'reports/optional-tree-routing/transfer-admitted.json'
        if decision.exists():
            bindings['optional_tree_decision']=bind(decision)
            assert not read(decision)['transfer_admitted']
            lines+=['The [optional-tree follow-up](optional-tree-routing.md) closes at the initial cell. Preserving flat tau2’s owner probabilities while smoothing spatial detail reduces hierarchy requests, but all three new policies lose FFR1 against tau2. The best reaches80.923% versus81.174%, a−.2507percentage-point difference with95%paired interval[−.3597,−.1400]. It fails the frozen improvement gates; no4M transfer is admitted. Cross-entropy improves while Brier and actual selectable-neighbor recovery worsen, so neither prediction loss substitutes for retrieval.','']
        else:
            lines+=['The [optional-tree follow-up](optional-tree-routing.md) preserves flat tau2’s owner probabilities and lets evidence control detail within each owner. Its new policies must beat tau2 by at least.1FFR1 percentage points while retaining the earlier recall and resource guards. The initial cell is admitted; later cells require a passing new policy.','']
    stacking=ROOT/'reports/stacking-routing/transfer-admitted.json'
    if stacking.exists():
        bindings['stacking_routing_decision']=bind(stacking)
        assert not read(stacking)['transfer_admitted']
        lines+=['The [source-anchor stacking round](stacking-routing.md) also closes at the initial cell. A leave-one-anchor-out Brier rule selects a per-query mixture of flat tau2 and the optional-tree predictor. Full-cell validation gains .0277 FFR1 percentage points over tau2, with paired interval [−.0326,+.0944]; outside-owner validation has zero mean gain. Both fail the frozen improvement gates. Twenty-six outside-owner queries have no eligible validation folds, fall back to tau2 and remain in retrieval; their undefined validation losses are excluded from loss summaries and reported explicitly. No4M transfer is admitted.','']
    neutral=ROOT/'reports/neutral-query-walk/pilot-support2m-ref1m/gate.json'
    if neutral.exists():
        lines+=['The [neutral-walk pilot](neutral-query-walk.md) closes at128 queries. Both neutral continuations and the matched strict continuation improve three queries, gaining0.0521 percentage points of B15 with interval[0,+0.1563]. Neutral walks traverse equal-score regions but add no measured benefit here. The2/4-sweep inclusive CPU ratios are1.1817/1.3666; all reference positions, owners and selected windows remain unchanged.','']
    prefix=ROOT/'reports/source-prefix-query/pilot-support2m-ref1m/gate.json'
    if prefix.exists():
        lines+=['The [source-prefix agreement pilot](source-prefix-query.md) also closes without expansion. Two ranking-based tie-breaks preserve the exact source15 score and gain0.0521 percentage points of B15 on128 different queries, with95% interval[−0.2604,+0.3646] points. The gain misses the0.1-point threshold and other recall guards; search CPU overhead is about3%. All12 policy/view cells, six budgets and broad diagnostics are retained.','']
    voronoi=ROOT/'reports/voronoi-margin-query/pilot-support2m-ref1m/gate.json'
    if voronoi.exists():
        lines+=['The [owner-local Voronoi-margin pilot](voronoi-margin-query.md) closes without expansion. On128 frozen queries, choosing a larger margin at the same source score changes75 positions but leaves mean B15 unchanged; allowing one source-anchor credit of slack loses0.9375 percentage points. Inclusive search CPU rises about13%. All three retrieval views and six budgets replay their controls exactly, and density/geometry bindings remain unchanged. Neither candidate passes the recall guards, so no full-query or4M transfer is admitted.','']
    shadowmode=ROOT/'registrations/round60-shadow-price-windows-v1.json'
    if shadowmode.exists():
        bindings['shadow_price_windows']=bind(shadowmode)
        lines+=['The [source-only calibrated-price screen](shadow-price-windows.md) passes all four matched cells at all three fixed request targets. Primary1.95 reaches87.4967% FFR1 at4M/4M with mean request ratio1.9504 and unchanged32.2445% B15. Prices use other query families’ source-only utility and costs; no recall enters calibration. This resolves the fixed-price transfer failure on the development grid. Individual fold ratios can exceed2 even when pooled means pass, so the rule is not a guarantee for every traffic mixture. All24 policy cells and broad diagnostics are complete; maps and owners remain fixed.','']
    pricedmode=ROOT/'registrations/round59-rate-distortion-windows-v1.json'
    if pricedmode.exists():
        bindings['rate_distortion_windows']=bind(pricedmode)
        lines+=['The [source-only rate–distortion window screen](rate-distortion-windows.md) completes24 policy cells. No fixed price passes the entire grid: pass counts are2/4 for.004 and3/4 for.008/.012/.016. Primary.012 reaches87.5195% FFR1 at4M/4M with mean request ratio1.9692, but misses the required fine075 gain at4M/1M. Price.008 passes that cell and exceeds the4M/4M request limit. All references and owners remain fixed; exact parent score composition includes fresh scoring witnesses and broad diagnostics.','']
    fixedview=ROOT/'registrations/round58-fixed-map-reference-view-v1.json'
    if fixedview.exists():
        bindings['fixed_map_reference_view']=bind(fixedview)
        lines+=['The [fixed-map population probe](fixed-map-reference-view.md) is complete: both original4M maps and query positions stayed fixed while nested1M/2M/4M views received matching truth, recall/FFR, density and geometry. At4M support, halving B15 rises24.0072%→26.4990%→32.2445% across evaluated reference counts, without refitting. The prospective1M check rejects the simple two-point recall forecasts: the power-law B15 error is+2.2298 percentage points and FFR1 error−0.8388 points, with paired intervals excluding zero. Median radius growth is much more predictable than its tails. These are conditional development comparisons within4M-fitted maps, not a decomposition of independently refitted smaller maps. A qualified exact counting adapter preserves numerical results; interrupted CPU work remains charged. No new fit or GPU work.','']
    rarefaction=ROOT/'reports/rarefaction-radius-scaling/summary.json'
    if rarefaction.exists():
        bindings['rarefaction_radius_scaling']=bind(rarefaction)
        lines+=['The [finite-population radius study](rarefaction-radius-scaling.md) completes24 cells across both fixed4M maps, three evaluated counts and four sampling schemes. Forecasts freeze before the new512k and random-subset outcomes. At4M support with512k evaluated references, radius15 mean absolute log error falls0.6797→0.1475 when the full local distance profile replaces the homogeneous2D rule; tile-population adjustment alone gives0.6792. Marginal95% interval coverage is94.73–96.29% across all cells. Prefix and random-subset behavior is similar on these anchors. This explains geometric thinning behavior without changing or claiming a gain in map quality.','']
    worst=ROOT/'reports/worst-fold-windows-delivery-latest.json'
    if worst.exists():
        bindings['worst_fold_windows']=bind(worst)
        lines+=['The [worst-fold price calibration](worst-fold-windows.md) completes24 policy cells. Primary1.95 brings every evaluated fold below2×bulk12 requests and passes3/4 cells;2M support/4M references misses the FFR1 noninferiority lower bound. At4M/4M it reaches87.4788% FFR1 with pooled/largest-fold request ratios1.94074/1.95519 and unchanged32.2445% B15. Its small recall loss is measured and retained. No universal robust-price pass is claimed; calibration folds are sensitivity scenarios, not a guarantee for future traffic.','']
    composition=ROOT/'registrations/round57-density-query-composition-v1.json'
    if composition.exists():
        bindings['density_query_composition']=bind(composition)
        lines+=['The [query/window composition and density-ranking round](density-query-composition.md) completes all32 policy-cell scores. Ordinary halving+95% passes3/4 cells, including both4M-reference cells; halving+98% passes only4M support/1M references. Both local-radius ranking variants lose low-budget retrieval at every scale despite similar FFR1. This preserves the distinction between improved query placement, source coverage and map density.','']
    stopping=ROOT/'registrations/round56-source-stopping-routing-v1.json'
    if stopping.exists():
        bindings['source_stopping_routing']=bind(stopping)
        lines+=['The [optional-mass stopping screen](source-stopping-routing.md) is complete across all four matched cells. The95% secondary passes3/4 cells, including both4M-reference cells; at4M support/4M references it reaches87.3877% FFR1 with request ratio1.9082. The98% primary passes only4M support/1M references. Neither fixed cap passes, and no single stopping threshold passes the entire grid. All36 policy-cell scores and broad diagnostics remain available.','']
    request_budget=ROOT/'registrations/round55-request-budget-routing-v1.json'
    if request_budget.exists():
        bindings['request_budget_routing']=bind(request_budget)
        lines+=['The [explicit request-budget screen](request-budget-routing.md) closes at the initial cell. The eight-request optimizer improves FFR1 to 81.7367% but exceeds the mean request limit at 2.0927 times bulk12. Proportional per-query caps use only 1.4869–1.5064 times bulk12 requests and lose recall. This separates a better source-mass search from the unresolved request-allocation tradeoff; all three variants remain failed.','']
    coalescing=ROOT/'reports/exact-coalescing-feasibility/complete.json'
    if coalescing.exists():
        bindings['exact_coalescing_feasibility']=bind(coalescing)
        lines+=['The [exact coalescing screen](exact-coalescing-feasibility.md) rules out retaining every kernel-selected point as a sufficient request-count repair. At 4M references, minimum request ratios remain 2.0117 and 2.0476 under the original point caps. The source-only stop rule closes this round without new retrieval scoring.','']
    reconstruction=ROOT/'registrations/round53-reconstruction-routing-v1.json'
    if reconstruction.exists():
        bindings['reconstruction_routing']=bind(reconstruction)
        lines+=['The [convex-reconstruction routing screen](reconstruction-routing.md) is complete across all four matched cells. Both quadratic reconstruction variants fail throughout. The simpler distance kernel passes only initially; at 4M support and 4M references its FFR1 reaches87.3031%, but mean requests reach2.0955 times bulk12, exceeding the2.0 limit. Both4M-reference cells fail only that request guard. The kernel improves prediction Brier in three of four cells, with a small regression at4M support and1M references. Coordinates and ownership stay fixed; source-weight preparation has its own CPU cost.','']
    if kernel_path.exists():
        bindings['routing_kernel_cost']=bind(kernel_path)
        lines+=['The [cached-kernel cost audit](routing-kernel-cost.md) replays five frozen selectors on the same 512 sampled queries, three times per cell. '
            'It separates context lookup, allocation, setup and repeat variation. Mandatory-only and positive-budget branches are reported separately because their prevalence crosses 50% between support sizes. '
            'Incumbent construction and final hierarchy bookkeeping are additional work, so these incremental timings are not end-to-end query latency.','']
    owner_sensitivity=ROOT/'registrations/routing-owner-sensitivity-v1.json'
    if owner_sensitivity.exists():
        bindings['routing_owner_sensitivity']=bind(owner_sensitivity)
        lines+=['The [routing uncertainty audit](routing-owner-sensitivity.md) compares original query-family intervals with whole-owner resampling and delete-owner influence. '
            'It retains every original gate and checks all six recall budgets, coverage, point loading and hierarchy requests across the matched cells.','']
    routing_path=ROOT/'reports/bulk-window-routing/support4m-ref4m/gate.json'
    routing_text='The [whole-tile routing experiment](bulk-window-routing.md) uses global training-anchor owner counts to select additional complete tiles. Exact sibling covers and a cost-controlled coalesced cover keep all positions fixed. It compares against a geometric same-tile-count control, scores all six budgets, and requires an FFR1% gain with loading and other-budget guards before matched 4M transfer.'
    if routing_path.exists():
        bindings['bulk_window_actual4m']=bind(routing_path)
        gate=read(routing_path);by_arm={v['arm']:v for v in gate['records']}
        base=read(by_arm['owner_only']['score']['path']);candidate=read(by_arm['bulk12']['score']['path'])
        routing_text=('The [whole-tile routing experiment](bulk-window-routing.md) keeps every point and owner fixed while selecting additional complete tiles from global training-anchor votes. '
            f"At actual4M support and4M references, bulk12 raises fullN FFR1% from {100*base['means'][5]:.2f}% to {100*candidate['means'][5]:.2f}% "
            f"at {by_arm['bulk12']['mean_loading_ratio_to_owner']:.3f} times owner-only loading. B15 remains {100*candidate['means'][0]:.3f}%. "
            'The geometric same-count control gains much less; exact hierarchy coalescing adds little here. These are restricted retrieval views, not new global or canonical map scores. The report retains every policy, failed guard, inverse-budget tail and pending cell.')
    diffusion_text=('The [boundary-diffusion routing experiment](boundary-diffusion-routing.md) spreads source-anchor votes over the training graph between existing owners. '
        'It holds each query’s tile count fixed and retains the exact bulk12 replay and population-prior control. ')
    diffusion_path=ROOT/'reports/boundary-diffusion-routing/support2m-ref1m/gate.json'
    if diffusion_path.exists():
        bindings['boundary_diffusion_initial_gate']=bind(diffusion_path)
        final_diffusion=ROOT/'reports/boundary-diffusion-routing/support4m-ref4m/gate.json'
        if final_diffusion.exists():
            bindings['boundary_diffusion_actual4m_gate']=bind(final_diffusion)
            diffusion_text+='Allfour matched cells are evaluated. Boundary025 passes at1M references with both support sizes, but its positive4M-reference FFR1 gains of.00273and.00256miss the original.003mean threshold. Every failure and loading guard remains in the report.'
        else:diffusion_text+='The initial source-graph routing gate passes against bulk12, admitting the full five-policy roster at the remaining matched cells. All scale-specific guards remain in the report.'
    else:diffusion_text+='Its initial gate compares FFR and loading with the stronger bulk12 baseline before admitting any matched transfer.'
    lines+=[
        '## Window selection and coverage','',
        'Flow and the four-family union pass their 0.1%-loss-budget 4M-reference loading gates, while some broader FFR values decline. Their [actual-support transfers](window-actual-support-results.md) compare each policy against its own parent and METIS/PageRank control. The [four-start/window combination](four-start-windows.md) retains both window families at both support sizes and compares them with matched four-start parents. The [union report](round17-window-screen.md) retains its failed 0.05% replication.','',
        routing_text,'',
        diffusion_text,'',
        'The [whole-tile candidate-budget audit](whole-tile-budget-audit.md) makes the coverage regime explicit: bulk12’s fullN FFR1 request returns every loaded point for roughly95–96% of observed queries. In those cases achieved recall equals tile coverage, independently of point ordering inside the loaded union. Actual returned candidates, payload and the remaining ranking gap stay separate.','',
        'The [hierarchy audit](hierarchy-coverage.md) measures how true-neighbor coverage and loaded references change while ascending fixed ancestors. Its first-sufficient-ancestor statistic uses evaluation truth: it is an oracle ceiling, not an available router or achieved retrieval. Coordinates remain inside their original tiles.','',
        'The [tile-update comparison](tile-update-tradeoffs.md) shows local refresh quality, density, displacement, compute and point-payload cost for all 24 owner/arm conditions. The [update scaling ladder](tile-update-reference-scaling.md) repeats the same six owners and query identities at 2M/4M-reference prefixes; local metrics remain separate from the global benchmark.','',
        'The [tail-mean request-price screen](tail-risk-windows.md) keeps the R65 recall and resource guards. Both candidates fail the initial largest-evaluated-fold request limit despite acceptable pooled requests and recall; neither advances. The [worst-fold price comparison](worst-fold-windows.md) remains a three-of-four resource/recall tradeoff, not a universal passing rule.','',
        'The [four-start local-seed roster](query-multistart-local-seeds.md) and [selective-search seed comparison](query-racing-local-seeds.md) retain seeds42/43/44. Their maps use the original2M coarse support and256-to512 hierarchy; they do not supply optimizer-seed replication for the separate actual4M-support direct512 map.','',
        'The [CPU source-region execution ledger](region-purity-cpu-execution.md) tracks the remaining source-region measurements alongside GPU benchmarking. Frozen codebooks, metric definitions, role populations and full-reference component witnesses are retained; CPU backend qualification and every attempted job remain auditable. The [CPU map-score ledger](canonical-cpu-scores.md) separately tracks qualified DINO rank scoring, with unchanged source truth and all original scalar and review checks.','',
        'The [2M-to-4M comparison](canonical-2m-to-4m-tradeoffs.md) places retrieval, FFR, density, broad geometry and candidate-budget tails side by side, and checks the frozen support-size forecasts. The [recipe audit](canonical-recipe-comparison.md) verifies all26 accepted recipe pairs and separates per-point exposure from total work. The [remaining projection ledger](deferred-frozen-support-projections.md) records admitted8M insertion extensions that cannot fit the remaining GPU allowance; these are unevaluated, not negative results.','',
        'The [query-search metric comparison](query-racing-broad-metrics.md) joins false-neighbor severity, exact candidate-budget tails, density and broad diagnostics for all16 original search conditions. Its difficult-query tail remains much harder than its median. The [post-hoc hard-query audit](query-tail-coverage.md) connects that tail to same-owner and adaptive-window source-neighbor coverage, retaining every original policy failure. The [owner-count ceiling](owner-cardinality-ceiling.md) uses true neighbors to select complete owners and reports their actual payload; it does not supply a router or a matched-request performance claim.','',
        'The [scaling synthesis](scaling-law-synthesis.md) separates quality forecasts from local-layout cost, fixed-map thinning, dimension and update exposure. Its new cost check is explicitly retrospective: it fits the smaller existing timings and evaluates the already observed8M timings.','',
        '## Metrics and scaling evidence','',
        '- [Metric definitions and limitations](metric-card.md): exact fractional ties, stable-ID self exclusion, full-population FFR, density, broad geometry, source-region agreement, corrected diffuse mass and uncertainty.','- [Median and tail candidate-budget scaling](recall-budget-reference-scaling-view.md): the median and difficult-query tail behave very differently on the fixed-support 1M/2M/4M/8M reference ladder.','- [All inverse recall budgets](recall-budgets.md) and [fractions within the loaded owner](tile-budget-denominators.md): preserve unreachable targets and distinguish candidate counts from loading and latency.','- [Frozen forecast ledger](benchmark-forecast-ledger.md): prospective and retrospective checks stay separate, including the Fineweb failures.','- [Fineweb metric audit](fineweb-metric-audit.md) and [window-aware-loss experiment](round16-negative-window.md): local recall, FFR, density and broad structure can disagree.','- [Compute exposure](benchmark-compute-exposure.md), [fit phases](benchmark-phase-costs-v2.md), [canonical insertion costs](benchmark-projection-costs-v3.md) and [remaining workload](campaign-workload.md): retain different work units and observed costs.','',
        'Public development results are exploratory. Their pointwise intervals do not account for adaptive research selection, optimizer-seed variation or all datasets. Protected/test numerical outcomes remain closed. No single composite score replaces these metric families. The current raw comparison table is [available as CSV](metric-comparison-v5-latest.csv).','',
        '[24-hour checkpoint](checkpoint-24h.md) · [Earlier 12-hour checkpoint](checkpoint-12h.md) · [Derived-cache residency and exact restoration](data-residency.md)','']
    document=ROOT/'delivery/README.md';document.write_text('\n'.join(lines))
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ');out=ROOT/'reports/research-overviews'/(stamp+'.json')
    immutable(out,dict(status='complete',source=bind(Path(__file__)),inputs=bindings,document=bind(document),observed_utc=now()))
    write(ROOT/'reports/research-overview-latest.json',dict(report=bind(out),document=bind(document)))
    print('Campaign entry point refreshed:',document,flush=True)


if __name__=='__main__':run()
