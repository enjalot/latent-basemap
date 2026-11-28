"""Present the frozen exposure audit with all pending conditions retained."""
from .common import *
from .compute_exposure import REG
import csv
import io


def run():
    reg = read(REG); records = []; pending = []; bindings = []
    for c in reg['conditions']:
        path = Path(c['output'])
        if not path.exists():
            pending.append(c['key']); continue
        result = read(path)
        assert result['status'] == 'complete' and result['registration'] == bind(REG)
        assert result['condition'] == c
        exposure = result['exposure']; cost = result['measured_cost']
        record = dict(dataset=c['dataset'], method=c['method'], training_rows=c['rows'],
            kind=exposure['kind'], fit_seconds=cost['reported_fit_seconds'],
            scheduler_wall_seconds=cost['scheduler_wall_seconds'],
            scheduler_cpu_seconds=cost['scheduler_cpu_seconds'],
            scheduler_gpu_stage_seconds=cost['scheduler_gpu_stage_seconds'],
            directed_edges=exposure.get('directed_edges', exposure.get('fuzzy_directed_edges')),
            graph_weight_sum=exposure.get('graph_weight_sum'),
            configured_negative_rate=exposure.get('configured_negative_rate'),
            scheduled_positive_edge_activations=exposure.get('positive_edge_activations'),
            scheduled_negative_candidate_attempts=exposure.get('negative_candidate_attempts'),
            attempts_per_positive_activation=exposure.get('effective_attempts_per_positive'),
            scheduled_positive_activations_per_point=exposure.get('positive_activations_per_training_point'),
            scheduled_negative_attempts_per_point=exposure.get('negative_attempts_per_training_point'),
            fraction_of_nominal_edge_epochs=exposure.get('positive_activation_fraction_of_nominal_edge_epochs'),
            inactive_directed_edges=exposure.get('inactive_directed_edges'),
            successful_neural_updates=exposure.get('successful_positive_lr_updates'),
            neural_positive_pairs=exposure.get('positive_pairs'),
            neural_positive_pairs_per_point=exposure.get('positive_pairs_per_training_point'),
            report=str(path))
        records.append(record); bindings.append(bind(path))
    rows = sorted(records, key=lambda r: (r['dataset'], r['method'], r['training_rows']))
    ratios = []
    for dataset, method in sorted({(r['dataset'], r['method']) for r in rows}):
        by_scale = {r['training_rows']: r for r in rows if (r['dataset'], r['method']) == (dataset, method)}
        for small, large in [(524288, 2000000), (2000000, 4000000)]:
            if small not in by_scale or large not in by_scale: continue
            a, b = by_scale[small], by_scale[large]
            fields = ['fit_seconds', 'directed_edges']
            fields += (['successful_neural_updates', 'neural_positive_pairs', 'neural_positive_pairs_per_point']
                       if method.startswith('N') else ['scheduled_positive_edge_activations',
                       'scheduled_negative_candidate_attempts', 'scheduled_positive_activations_per_point',
                       'scheduled_negative_attempts_per_point'])
            ratios.append(dict(dataset=dataset, method=method, smaller_rows=small, larger_rows=large,
                ratios={key: b[key]/a[key] for key in fields}))
    lines = ['# Compute exposure across benchmark scales', '',
        f'{len(rows)}/76 independently reviewed fits have completed exposure audits; {len(pending)} are pending. Every condition remains in the frozen roster.', '',
        'For UMAP, these are scheduled positive-edge activations and attempted negative candidates, reconstructed from the saved pruned graph. The counter reproduces all event counts, terminal clocks and final coordinates of the instrumented pinned optimizer in four synthetic replays, covering rates 5/60 and dimensions 2/3. Preserving its compiled argument types was necessary; the failed first qualification remains recorded.', '',
        'A configured negative rate is not the number of realized attempts per positive activation. The modern optimizer multiplies negative intervals by 1.5, and both event clocks start after epoch zero. Weak edges can remain inactive at the final epoch. Candidate attempts include zero-distance/self draws; nonzero forces and coordinate updates cannot be recovered from final coordinates.', '',
        'Neural counts are successful positive-learning-rate updates and the positive pairs processed by those updates, taken from the accepted receipts. These are different work units from UMAP edge events. AMP skipped attempts and nonzero gradient counts are not stored in these receipts. Empty CSV cells mean unavailable or inapplicable, never zero.', '',
        'Fit timing includes method-specific preparation and, for UMAP, spectral initialization. Ratios are descriptive observations under recorded hardware contention. They are not isolated kernel throughput, a common compute budget, or a new scaling-law fit. Graph construction, projection, evaluation and query-time costs remain separate.', '',
        'UMAP event counts:', '',
        '| Dataset | Method | Support | Positive activations | Activations per point | Negative attempts | Attempts per activation | Fit minutes |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in rows:
        if r['method'].startswith('N'): continue
        lines.append(f"| {r['dataset']} | {r['method']} | {r['training_rows']:,} | "
            f"{r['scheduled_positive_edge_activations']:,} | {r['scheduled_positive_activations_per_point']:.2f} | "
            f"{r['scheduled_negative_candidate_attempts']:,} | {r['attempts_per_positive_activation']:.4f} | {r['fit_seconds']/60:.2f} |")
    lines += ['', 'Neural receipt counts:', '',
        '| Dataset | Method | Support | Successful updates | Positive pairs | Pairs per point | Fit minutes |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for r in rows:
        if not r['method'].startswith('N'): continue
        lines.append(f"| {r['dataset']} | {r['method']} | {r['training_rows']:,} | "
            f"{r['successful_neural_updates']:,} | {r['neural_positive_pairs']:,} | "
            f"{r['neural_positive_pairs_per_point']:.2f} | {r['fit_seconds']/60:.2f} |")
    fineweb = {(r['method'], r['training_rows']): r for r in rows if r['dataset'] == 'jina-fineweb-en'}
    if all((m, n) in fineweb for m in ['N2', 'U2-d', 'U2-n60'] for n in [524288, 2000000, 4000000]):
        small, large = fineweb['U2-d', 2000000], fineweb['U2-d', 4000000]
        delta = large['scheduled_positive_activations_per_point']/small['scheduled_positive_activations_per_point']-1
        lines += ['',
            f"Fineweb's UMAP scheduled positive activations per point are "+
            '/'.join(f"{fineweb['U2-d', n]['scheduled_positive_activations_per_point']:.2f}" for n in [524288, 2000000, 4000000])+
            f" at 512K/2M/4M ({100*delta:+.3f}% from 2M to 4M). Both negative-rate recipes have exactly the same positive-event totals at each scale. At 4M their attempted-negative/positive ratios are {fineweb['U2-d', 4000000]['attempts_per_positive_activation']:.5f} and {fineweb['U2-n60', 4000000]['attempts_per_positive_activation']:.5f}.", '',
            'Fineweb neural positive pairs per training point are '+
            '/'.join(f"{fineweb['N2', n]['neural_positive_pairs_per_point']:.2f}" for n in [524288, 2000000, 4000000])+
            '. These counts show no reduction of pair exposure per point at 4M. They do not explain the quality changes: spatial sampling, force scaling, evolving geometry and optimizer behavior still differ with scale.']
    lines += ['', 'The machine-readable report includes per-point exposure and adjacent-scale ratios for each dataset and method separately.', '',
        'Pending conditions: '+', '.join(pending) if pending else 'No pending conditions.', '']
    directory = ROOT/'delivery'; document = directory/'benchmark-compute-exposure.md'
    document.write_text('\n'.join(lines))
    output = io.StringIO()
    if rows:
        writer = csv.DictWriter(output, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    cp = directory/'benchmark-compute-exposure.csv'; cp.write_text(output.getvalue())
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    report = ROOT/'reports/benchmark-compute-exposure-deliveries'/(stamp+'.json')
    immutable(report, dict(status='complete', observed_utc=now(), registration=bind(REG),
        completed_fit_audits=len(rows), expected_fit_audits=76, records=rows, pending=pending,
        within_method_scale_ratios=ratios, input_reports=bindings, protected_roles_opened=False,
        source=bind(Path(__file__)), document=bind(document), csv=bind(cp)))
    write(ROOT/'reports/benchmark-compute-exposure-delivery-latest.json', dict(report=bind(report), document=bind(document), csv=bind(cp)))
    print('Compute-exposure delivery', len(rows), 'complete;', len(pending), 'pending', flush=True)


if __name__ == '__main__': run()
