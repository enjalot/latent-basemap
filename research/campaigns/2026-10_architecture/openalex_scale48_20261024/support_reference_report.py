"""All matched support/reference cells, metrics, contrasts and scoped costs."""
from .common import *
from .support_reference_transfer import CASES, METHODS, paths, REG as TRANSFER
from .support_reference_evaluation import names, PRIMARY, REG as EVALUATION
from .support_reference_comparisons import REG as COMPARISONS, BASE as CONTRASTS
from .reference_pipeline_costs import producers, measured
import csv
import io

METRICS = ['B15', 'B250', 'B2000', 'FFR_0.01pct', 'FFR_0.1pct', 'FFR_1pct']


def table_csv(path, rows):
    stream = io.StringIO()
    if rows:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    path.write_text(stream.getvalue())


def optional(path):
    path = Path(path)
    if not path.exists(): return None
    result = read(path); assert result['status'] == 'complete'
    return result


def run():
    records = []; roster = []; metric_rows = []; bindings = []; cost_rows = []; cost_stages = []
    index = producers()
    def cost(stage, scope, artifact):
        if not Path(artifact).exists():
            cost_stages.append(dict(stage=stage, scope=scope, artifact=str(artifact), status='pending'))
            return
        value = measured(artifact, index)
        value.update(stage=stage, scope=scope, status='complete'); cost_stages.append(value)
        cost_rows.append(dict(stage=stage, scope=scope, artifact=str(artifact),
            job_id=value.get('job_id'), producer_seconds=value.get('producer_elapsed_seconds'),
            scheduler_wall_seconds=value.get('scheduler_wall_seconds'),
            cpu_seconds=value.get('cpu_seconds'), gpu_stage_seconds=value.get('gpu_stage_seconds'),
            peak_sampled_rss_bytes=value.get('peak_sampled_rss_bytes')))
    for support, count in CASES:
        c = paths(support, count)
        # Distinct producer scopes: shared source preparation, layout chunks,
        # assembly, occupancy, proposals and final maps. Never sum ancestral timers.
        cost('reference_partition_and_initial_placement_gather', c['tag'], c['partition'])
        cost('reference_and_query_source_graph', c['tag'], c['graph'])
        for part in range(64):
            cost('cold_owner_chunk', c['tag'], c['folder']/'cold-chunks'/f'{part:03d}.json')
        for policy, name in zip(['cold', 'occupancy', 'b0005', 'b0010'], names(c)):
            fp = ROOT/'fits'/name/'fit.json'; fit = optional(fp)
            if fit:
                assert fit['reference_count'] == count and not fit['query_interactions']
                assert fit['query_rows_in_affinities'] == fit['query_rows_in_repulsion'] == 0
                bindings.append(bind(fp))
            dp = ROOT/'reports/density'/(name+'.json'); density = optional(dp)
            if density:
                assert density['reference_count'] == count and fit
                assert density['coordinates'] == fit['coordinates']
                bindings.append(bind(dp))
            cost('cold_assembly' if policy == 'cold' else 'occupancy_refinement' if policy == 'occupancy' else 'portfolio_finish', name, fp)
            if policy.startswith('b'):
                cost('portfolio_materialization', name, ROOT/'data/adaptive-reference-drafts'/name/'draft.json')
            row = dict(name=name, source_support_rows=support*1000000, reference_count=count,
                reference_population=c['role'], hierarchy='direct512', policy=policy,
                fit_complete=bool(fit), density_complete=bool(density),
                density_spearman=density['density']['0.001']['spearman'] if density else None,
                zero_map_radii=density['zero_map_radius_count'] if density else None,
                primary_score_complete=False, primary_tile_complete=False, completed_query_methods=[])
            for method in METHODS:
                sp = ROOT/'scores'/name/method/c['panel']/'summary.json'; score = optional(sp)
                if not score: continue
                assert score['source_support_rows'] == support*1000000 and score['reference_count'] == count
                assert score['transfer_registration'] == bind(EVALUATION) and score['query_count'] == 4096
                bindings.append(bind(sp)); row['completed_query_methods'].append(method)
                tp = ROOT/'tile-scores'/name/method/c['panel']/'summary.json'; tile = optional(tp)
                ep = ROOT/'reports/source-excess'/name/(method+'.json'); excess = optional(ep)
                if tile:
                    assert tile['global_score'] == bind(sp); bindings.append(bind(tp))
                if excess:
                    assert excess['score'] == bind(sp); bindings.append(bind(ep))
                for i, metric in enumerate(METRICS):
                    metric_rows.append(dict(source_support_rows=support*1000000, reference_count=count,
                        reference_population=c['role'], hierarchy='direct512', policy=policy, name=name,
                        query_method=method, metric=metric, global_mean=score['global_recall'][i],
                        tile_mean=tile['means'][i] if tile else None,
                        mean_tile_loading=tile['loaded_references']['mean'] if tile else None,
                        source_neighbor_coverage=tile['source_neighbor_coverage']['mean'] if tile else None,
                        reference_density_spearman=row['density_spearman'],
                        top15_source_distance_excess=excess['summary']['mean'] if excess else None,
                        score_report=str(sp)))
                if method == PRIMARY:
                    row.update(primary_score_complete=True, primary_global=score['global_recall'],
                        primary_tile_complete=bool(tile), primary_tile=tile['means'] if tile else None,
                        tile_loading=tile['loaded_references']['mean'] if tile else None,
                        tile_coverage=tile['source_neighbor_coverage']['mean'] if tile else None,
                        source_distance_excess=excess['summary']['mean'] if excess else None)
            roster.append(row)
            # The line producer emits both checkpoints; count only its final output.
            cost('query_preparation', name, ROOT/'data/reference-only-queries'/name/'complete.json')
            for method in ['micro_source10', 'queryfermi_source10', 'querygeometry_source15_r1', PRIMARY]:
                cost('query_'+method, name, ROOT/'placements'/name/method/'dev_queries.00000000-4096.json')
        for family, folder in [('metis', 'adaptive-reference'), ('pagerank', 'adaptive-pagerank')]:
            cost('shared_'+family+'_proposals', c['tag'], ROOT/'data'/folder/c['occupancy']/'complete.json')
        cost('shared_portfolio_selection', c['tag'], c['folder']/'portfolio-probe.json')
    # A single successful scheduler job cannot appear twice in the cost table.
    keys = [r['job_id'] for r in cost_rows if r['job_id']]
    assert len(keys) == len(set(keys))
    comparison = read(COMPARISONS); paired_rows = []; completed_pairs = []; pending_pairs = []
    for kind, key in [('retrieval', 'retrieval_comparisons'), ('density', 'density_comparisons')]:
        for c in comparison[key]:
            path = CONTRASTS/f"{kind}-{c['index']:02d}.json"; result = optional(path)
            if not result:
                pending_pairs.append(dict(kind=kind, index=c['index'], label=c['label'])); continue
            assert result['control'] == bind(c['control'])
            completed_pairs.append(bind(path))
            if kind == 'retrieval':
                assert len(result['budget_labels']) == 6
                for record in result['records']:
                    assert record['score'] == bind(c['candidates'][record['name']])
                    for i, metric in enumerate(METRICS):
                        paired_rows.append(dict(kind=kind, axis=c['axis'], label=c['label'], candidate=record['name'],
                            metric=metric, difference=record['differences'][i],
                            lower95=record['ci95'][i][0], upper95=record['ci95'][i][1], report=str(path)))
            else:
                assert result['registration'] == bind(COMPARISONS) and result['candidate'] == bind(c['candidate'])
                value = result['paired']; interval = value['interval95'][2]
                paired_rows.append(dict(kind=kind, axis=c['axis'], label=c['label'], candidate=c['candidate'],
                    metric='density_spearman', difference=value['estimates'][2],
                    lower95=interval[0] if interval else None, upper95=interval[1] if interval else None, report=str(path)))
    def number(value, percent=False):
        if value is None: return 'Pending'
        return f'{100*value:.3f}%' if percent else f'{value:.4f}'
    lines = ['# Matched support and reference-map transfer', '',
        f"{sum(r['fit_complete'] for r in roster)}/16 maps are fitted; {sum(r['primary_score_complete'] for r in roster)}/16 primary query panels and {sum(r['density_complete'] for r in roster)}/16 density reports are complete. {len(completed_pairs)}/76 registered contrast groups are complete.", '',
        'Each support comparison holds the direct-512 hierarchy recipe, reference population, reference policy and query rule fixed. One million heldout references and four million projection references are different populations; no scaling exponent is fitted between them. The original nested hierarchy results remain separate. These are reference-fitted maps with all 4,096 queries excluded from their fitting.', '',
        'The main table uses the predeclared two-sweep query rule. The CSV retains all five query methods, all six global and tile-restricted budgets, source-distance excess, coverage and reference density. FFR budgets use the full reference population, including when a tile restriction clips the loaded candidates.', '',
        '| Support | References / population | Policy | B15 | B250 | B2000 | FFR0.01% | FFR0.1% | FFR1% | Mean tile load | Density rho |',
        '| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in roster:
        values = r.get('primary_global', [None]*6)
        lines.append(f"| {r['source_support_rows']:,} | {r['reference_count']:,} {r['reference_population']} | {r['policy']} | "+
            ' | '.join(number(v, True) for v in values)+f" | {number(r.get('tile_loading'))} | {number(r['density_spearman'])} |")
    lines += ['',
        'Every registered contrast is retained. Retrieval intervals use paired identity-family draws; density intervals rerank paired source anchors. These are pointwise intervals conditional on the selected methods and fixed maps, and do not cover optimizer seeds or prior model selection. Pending contrasts do not imply zero effects.', '',
        'The cost CSV lists distinct successful producer jobs once: source preparation, cold-layout chunks, assembly, occupancy, shared portfolio proposals, map materialization and query stages. It does not add parent and child producer timers into an end-to-end total. Source-graph jobs contain both reference and query work; isolated new-query lookup time is unavailable. Inherited support learning, initial placement, reused source features and validation/evaluation costs remain separate. Batch work divided by query count would not be single-query latency.', '',
        '[All metrics](matched-support-reference-metrics.csv), [paired contrasts](matched-support-reference-contrasts.csv), [measured stage costs](matched-support-reference-costs.csv). Broader geometry, radius shape, collapse/fog, region agreement and cohort diagnostics remain linked through the [complete metric table](metric-comparison-v5-latest.csv). The separate [four-start composition](round19-query-multistart-compositions.md) keeps its own frozen roster and controls.', '']
    directory = ROOT/'delivery'; document = directory/'matched-support-reference.md'; document.write_text('\n'.join(lines))
    files = []
    for suffix, rows in [('metrics', metric_rows), ('contrasts', paired_rows), ('costs', cost_rows)]:
        p = directory/('matched-support-reference-'+suffix+'.csv'); table_csv(p, rows); files.append(bind(p))
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    report = ROOT/'reports/matched-support-reference-deliveries'/(stamp+'.json')
    immutable(report, dict(status='complete', observed_utc=now(), transfer=bind(TRANSFER), evaluation=bind(EVALUATION),
        comparisons=bind(COMPARISONS), roster=roster, metric_rows=metric_rows, paired_rows=paired_rows,
        pending_contrasts=pending_pairs, completed_contrasts=completed_pairs, cost_stages=cost_stages,
        source=bind(Path(__file__)), inputs=bindings, document=bind(document), csv=files,
        complete_end_to_end_training_and_insertion_costs=False, protected_roles_opened=False))
    write(ROOT/'reports/matched-support-reference-delivery-latest.json', dict(report=bind(report), document=bind(document), csv=files))
    print(json.dumps(dict(fits=sum(r['fit_complete'] for r in roster), primary_panels=sum(r['primary_score_complete'] for r in roster),
        density=sum(r['density_complete'] for r in roster), contrast_groups=len(completed_pairs),
        metric_rows=len(metric_rows), cost_stages=len(cost_rows), document=str(document))))


if __name__ == '__main__': run()
