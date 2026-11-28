"""A complete R25 roster, with shared reference fitting counted once."""
from .common import *
from . import reference_voxel_refit as experiment
from . import reference_voxel_evaluation as evaluation
import csv
import io


def optional(path):
    return read(path) if Path(path).exists() else None


def run():
    experiment.validate(); evaluation.validate()
    records = []; sources = []; cost = []; inputs = []; admissions = []
    for support, count in evaluation.CASES:
        c = experiment.paths(support, count); source = optional(c['source_report'])
        if source:
            assert source['registration'] == bind(experiment.MASTER) and source['status'] == 'complete'
            inputs.append(bind(c['source_report']))
            for arm in source['arms']:
                sources.append(dict(source_support_rows=support*1000000, reference_count=count,
                    reference_panel=c['panel'], **arm))
        admission_path = evaluation.BASE/(c['tag']+'-admitted.json')
        if admission_path.exists(): admissions.append(bind(admission_path))
        for arm in ['baseline', *experiment.ARMS]:
            a = evaluation.case(support, count, arm); f = optional(a['fit'])
            gate = optional(a['gate']); density = optional(evaluation.density_path(a))
            if gate:
                assert gate['registration'] == bind(evaluation.REG); inputs.append(bind(a['gate']))
            if density: inputs.append(bind(evaluation.density_path(a)))
            for method in evaluation.METHODS:
                sp = evaluation.score_path(a, method); s = optional(sp)
                tp = evaluation.tile_path(a, method); t = optional(tp)
                ex = ROOT/'reports/source-excess'/a['name']/(method+'.json'); excess = optional(ex)
                r = dict(source_support_rows=support*1000000, reference_count=count,
                    reference_panel=c['panel'], arm=arm, name=a['name'], query_method=method,
                    dimension=f['dimension'] if f else (3 if arm == 'voxel3d' else 2),
                    fitting_dimension=3 if arm in experiment.ARMS else 2,
                    fit_complete=f is not None, score_complete=s is not None,
                    tile_complete=t is not None, density_complete=density is not None,
                    source_screen_complete=source is not None,
                    query_gate_complete=gate is not None,
                    query_evaluated=gate.get('query_evaluated') if gate else None,
                    query_gate_passed=gate.get('query_gate_passed') if gate else None,
                    source_proxy_gain=None, source_gate_passed=None)
                if source and arm != 'baseline':
                    result = next(v for v in source['arms'] if v['arm'] == arm)
                    r.update(source_proxy_gain=result['full_population_gain'], source_gate_passed=result['source_gate_passed'])
                for label in ['B15', 'B250', 'B2000', 'FFR_0.01pct', 'FFR_0.1pct', 'FFR_1pct']:
                    r[label] = None; r['tile_'+label] = None
                if s:
                    assert s['status'] == 'complete' and s['identity']['query_role'] == 'dev_queries'
                    assert s['identity']['fit'] == bind(a['fit']) and s['reference_count'] == count
                    assert s['identity']['source_support_rows'] == support*1000000
                    if arm != 'baseline': assert s['evaluation_registration'] == bind(evaluation.REG)
                    labels = ['B15', 'B250', 'B2000', 'FFR_0.01pct', 'FFR_0.1pct', 'FFR_1pct']
                    r.update(dict(zip(labels, s['global_recall']))); inputs.append(bind(sp))
                    if t:
                        assert t['status'] == 'complete' and t['global_score'] == bind(sp)
                        r.update(dict(zip(['tile_'+x for x in labels], t['means'])))
                        r.update(tile_loading_mean=t['loaded_references']['mean'],
                            tile_source_coverage_mean=t['source_neighbor_coverage']['mean'])
                        inputs.append(bind(tp))
                r['density_spearman'] = density['density']['0.001']['spearman'] if density else None
                r['score_path'] = str(sp) if s else None
                r['source_excess_report'] = str(ex) if excess else None
                if excess: inputs.append(bind(ex))
                records.append(r)
    # Each scheduler job occurs once, even though one cold fit supplies two outputs.
    source_prefixes = tuple(experiment.paths(s, n)['tag'] for s, n in evaluation.CASES)
    for p in sorted((ROOT/'queue').glob('*.json')):
        item = read(p); spec = read(item['job']['path']); argv = spec['argv']
        if not any(MODULE+'.'+name in argv for name in ['reference_voxel_refit', 'reference_voxel_evaluation']) and not p.stem.startswith(('r25-', *source_prefixes)):
            continue
        jid = item['id']; receipt = ROOT/'jobs'/jid/'receipt.json'; state = ROOT/'jobs'/jid/'state.json'
        rc = optional(receipt); st = optional(state)
        cost.append(dict(id=jid, status='cancelled' if (ROOT/'queue-cancelled'/p.name).exists() else st.get('status', 'pending') if st else 'pending',
            is_fit=spec['is_fit'], gpu=spec['gpu'], declared_threads=spec['threads'],
            declared_memory_gib=spec['memory_gib'], declared_seconds=spec['seconds'],
            wall_seconds=rc.get('wall_seconds') if rc else None,
            charged_cpu_seconds=rc.get('charged_cpu_seconds') if rc else None,
            gpu_stage_seconds=rc.get('gpu_stage_seconds') if rc else None,
            peak_sampled_rss_bytes=rc.get('peak_sampled_rss_bytes') if rc else None,
            receipt=str(receipt) if rc else None, queue_item=str(p)))
    assert len({r['id'] for r in cost}) == len(cost)
    transfer = optional(evaluation.BASE/'transfer-admitted.json')
    def number(value, percent=False):
        return 'Pending' if value is None else f'{100*value:.3f}%' if percent else f'{value:.5f}'
    primary = [r for r in records if r['query_method'] == evaluation.PRIMARY]
    lines = ['# Reference charts in voxels and PCA planes', '',
        f"{sum(r['fit_complete'] for r in primary if r['arm'] != 'baseline')}/8 candidate output maps and {sum(r['score_complete'] for r in primary if r['arm'] != 'baseline')}/8 primary scores are complete. The roster includes the three conditional transfer cases; it does not imply that they have been admitted.", '',
        'One reference-only cold fit produces two outputs: a 3D voxel chart and its per-owner leading PCA plane. The matched native 2D cold fit remains the control. All use the same source-only graph and original owner memberships. The full pipelines use different N2/N3 coarse initializers, so this comparison does not isolate dimension alone.', '',
        'Both outputs receive the same source-residual and 64-step occupancy query rules after the source gate passes; occupancy is primary. References remain frozen during independent query placement. The initial source screen is actual 2M support with 1M heldout references. A passing primary query arm commits both outputs to the remaining support/reference cells.', '',
        '| Support | References | Population | Output | B15 | B250 | B2000 | FFR 0.01% | FFR 0.1% | FFR 1% | Density Spearman |',
        '| ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in primary:
        labels = ['B15', 'B250', 'B2000', 'FFR_0.01pct', 'FFR_0.1pct', 'FFR_1pct']
        lines.append(f"| {r['source_support_rows']:,} | {r['reference_count']:,} | {r['reference_panel']} | {r['arm']} | "+
            ' | '.join(number(r[k], True) for k in labels)+f" | {number(r['density_spearman'])} |")
    lines += ['', 'Source-only screens, weighted over all references:', '',
        '| Support | References | Output | Source-proxy gain | Source threshold passed |',
        '| ---: | ---: | --- | ---: | --- |']
    for r in sources:
        lines.append(f"| {r['source_support_rows']:,} | {r['reference_count']:,} | {r['arm']} | {100*r['full_population_gain']:+.4f} pp | {r['source_gate_passed']} |")
    lines += ['', 'The source proxy uses original-owner source15 targets. It is not the global independent-query score. The transfer gate is '+
        ('pending.' if transfer is None else ('open.' if transfer['transfer_admitted'] else 'closed.')), '',
        'Support doubling is compared within each fixed reference population, output and insertion rule. The heldout 1M and projection 4M populations are different and do not define a reference-count exponent. All six budgets, tile loading and source coverage remain in the CSV. Paired query and density intervals are retained in the individual comparison reports.', '',
        'The cost CSV counts each scheduler job once. PCA and 3D outputs share the reference fitting chunks. Initial support fitting, source graph construction and reused source-anchor preparation are prerequisites outside these incremental totals; the totals are not end-to-end insertion latency. Failed attempts remain included when receipts exist.', '',
        '[All metric rows](reference-voxel-metrics.csv) · [Unique incremental job costs](reference-voxel-costs.csv) · [Registered experiment](next-reference-voxel-screen.md) · [Metric definitions](metric-card.md)', '']
    doc = ROOT/'delivery/reference-voxel.md'; doc.write_text('\n'.join(lines))
    outputs = {}
    for name, rows in [('metrics', records), ('costs', cost)]:
        b = io.StringIO()
        if rows:
            w = csv.DictWriter(b, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            w.writeheader(); w.writerows(rows)
        p = ROOT/'delivery'/('reference-voxel-'+name+'.csv'); p.write_text(b.getvalue()); outputs[name] = bind(p)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = ROOT/'reports/reference-voxel-deliveries'/(stamp+'.json')
    immutable(out, dict(status='complete', source=bind(Path(__file__)), registration=bind(experiment.MASTER),
        evaluation_registration=bind(evaluation.REG), records=records, source_screens=sources,
        incremental_jobs=cost, input_reports=list({b['path']: b for b in inputs}.values()),
        admissions=admissions, transfer_admitted=transfer['transfer_admitted'] if transfer else None,
        document=bind(doc), csv=outputs, observed_utc=now()))
    write(ROOT/'reports/reference-voxel-delivery-latest.json', dict(report=bind(out), document=bind(doc), csv=outputs))
    print('R25 delivery:', len(sources), 'source output screens,', sum(r['score_complete'] for r in primary if r['arm'] != 'baseline'), 'primary scores', flush=True)


if __name__ == '__main__': run()
