"""Close R21 without opening query quality after both source screens fail."""
from .common import *
from . import leaf_refinement as experiment
from . import leaf_refinement_evaluation as evaluation
import csv


def run():
    rows = []; evidence = []; costs = []
    for n in [1000000, 4000000]:
        rp, _, out = experiment.paths(n); source = read(out); reg = read(rp)
        assert source['status'] == 'complete' and source['registration'] == bind(rp)
        assert source['master'] == bind(experiment.MASTER)
        assert not source['query_coordinates_read'] and not source['query_truth_read']
        receipts = []
        for i in range(len(reg['blocks'])):
            p = ROOT/'jobs'/f'r21-leaf-refinement-{n//1000000}m-block{i:03d}'/'receipt.json'
            d = read(p); assert d['status'] == 'complete'; receipts.append((p, d))
        costs.append(dict(reference_count=n, blocks=len(receipts),
            scheduler_wall_work_seconds=sum(d['wall_seconds'] for _, d in receipts),
            charged_cpu_seconds=sum(d['charged_cpu_seconds'] for _, d in receipts),
            maximum_per_block_sampled_rss_gib=max(d['peak_sampled_rss_bytes'] for _, d in receipts)/1024**3,
            receipts=[bind(p) for p, _ in receipts]))
        for arm in source['arms']:
            assert not arm['source_gate_passed']
            gate_path = evaluation.case(n, arm['updates'])['gate']; gate = read(gate_path)
            assert gate['status'] == 'complete' and not gate['query_evaluated'] and not gate['query_gate_passed']
            rows.append(dict(reference_count=n, source_support_rows=2000000, reference_panel=source['reference_population'],
                updates=arm['updates'], modified_references=source['modified_reference_count'],
                modified_reference_source_recall_before=arm['modified_reference_source_recall_before'],
                modified_reference_source_recall_after=arm['modified_reference_source_recall_after'],
                full_population_source_proxy_gain=arm['full_population_source_proxy_gain'],
                optimizer_and_packing_seconds=arm['optimizer_and_packing_seconds'], source_gate_passed=False,
                query_evaluated=False, source_report=str(out), query_closure=str(gate_path)))
            evidence.append(bind(gate_path))
        evidence.append(bind(out))
    closure = ROOT/'reports/round21-leaf-refinement-closed-v1.json'
    immutable(closure, dict(status='complete', registration=bind(experiment.MASTER),
        evaluation=bind(evaluation.REG), records=rows, costs=costs, evidence=evidence,
        all_source_gates_failed=True, no_refined_query_outcome_opened=True,
        both_registered_reference_scales_executed=True, actual_support_transfer_not_triggered=True,
        source=bind(Path(__file__)), completed_utc=now()))
    table = ROOT/'delivery/round21-leaf-refinement-screen.csv'
    with table.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    lines = ['# Full post-split refinement fails the source screen', '',
        'Both update budgets reduce the registered source-neighbor proxy at both reference scales. No refined-map query quality is evaluated, '
        'and no actual-support transfer is triggered. The independently committed 4M screen runs despite the 1M failure.', '',
        '| References | Updates per modified leaf | References modified | Full-population proxy difference | Source gate |',
        '|---:|---:|---:|---:|---|']
    for row in rows:
        lines.append(f"| {row['reference_count']:,} | {row['updates']} | {row['modified_references']:,} | "
                     f"{100*row['full_population_source_proxy_gain']:.4f} pp | Fail |")
    lines += ['', 'The positive admission threshold was 0.1 percentage points. This proxy measures original-root source15 recovery inside each '
        'fixed selected leaf, with excluded targets still counted as misses. It is not global query recall. Unsplit leaves remain bitwise fixed; '
        'all zero-update child exports replay the original map exactly, and no reference crosses a leaf boundary.', '',
        'Each dose starts independently from the same occupancy-refined parent coordinates, restored to the original cold-layout units and multiplied '
        'by the square root of child/root population. The unchanged heavy-tail Barnes–Hut optimizer is followed by the original isotropic packing. '
        'This tests that refinement and initialization together. It does not rule out safeguarded steps, another loss or another initialization.', '',
        '| References | Source blocks | Summed scheduler work | Charged CPU time | Largest sampled block RSS |',
        '|---:|---:|---:|---:|---:|']
    for c in costs:
        lines.append(f"| {c['reference_count']:,} | {c['blocks']} | {c['scheduler_wall_work_seconds']:.2f} s | "
                     f"{c['charged_cpu_seconds']:.2f} s | {c['maximum_per_block_sampled_rss_gib']:.3f} GiB |")
    lines += ['', 'The blocks overlap, so summed scheduler work is not campaign elapsed time. Each block shares setup and source scoring across '
        'the two independently optimized doses; its cost must not be charged twice. The CSV also retains optimizer-and-packing work per dose.', '',
        'The related idea is refinement after a hierarchy change in [Walshaw’s multilevel graph-drawing method](https://jgaa.info/index.php/jgaa/article/view/paper70). '
        'This adaptation preserves fixed tiles and does not implement that paper’s coarsening algorithm.', '',
        'The 1M panel uses heldout references and the 4M panel a projection prefix, both under 2M source support. They are separate populations, '
        'not a nested scaling curve or an actual 4M-support comparison.', '',
        '[All source outcomes](round21-leaf-refinement-screen.csv) · [Metric definitions](metric-card.md)', '']
    doc = ROOT/'delivery/round21-leaf-refinement-screen.md'; doc.write_text('\n'.join(lines))
    write(ROOT/'reports/round21-leaf-refinement-delivery-v1.json', dict(status='complete', closure=bind(closure),
        document=bind(doc), csv=bind(table), source=bind(Path(__file__)), completed_utc=now()))
    print(json.dumps(dict(closed=True, source_scales=[1000000, 4000000], query_maps=0,
        costs=[{k: v for k, v in c.items() if k != 'receipts'} for c in costs])))


if __name__ == '__main__': run()
