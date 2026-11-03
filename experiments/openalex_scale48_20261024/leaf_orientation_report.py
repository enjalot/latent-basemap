"""Close both R23 source screens and preserve their small gains and costs."""
from .common import *
from . import leaf_orientation as experiment
import csv


def run():
    rows = []; evidence = []; costs = []
    for n in [1000000, 4000000]:
        rp, _, out = experiment.paths(n); reg = read(rp); result = read(out)
        assert result['status'] == 'complete' and result['registration'] == bind(rp)
        assert result['master'] == bind(experiment.MASTER) and not result['source_gate_passed']
        assert not result['query_coordinates_read'] and not result['query_truth_read']
        assert result['two_minus_one_full_population_gain'] == 0
        receipts = []
        for i in range(len(reg['blocks'])):
            p = ROOT/'jobs'/f'r23-leaf-orientation-{n//1000000}m-block{i:03d}'/'receipt.json'
            d = read(p); assert d['status'] == 'complete'; receipts.append((p, d))
        costs.append(dict(reference_count=n, scheduler_wall_work_seconds=sum(d['wall_seconds'] for _, d in receipts),
            charged_cpu_seconds=sum(d['charged_cpu_seconds'] for _, d in receipts),
            maximum_per_block_sampled_rss_gib=max(d['peak_sampled_rss_bytes'] for _, d in receipts)/1024**3,
            receipts=[bind(p) for p, _ in receipts]))
        for arm in result['arms']:
            unchanged = arm['orientation_reference_counts'].get('0', 0)
            rows.append(dict(reference_count=n, source_support_rows=2000000, reference_panel=result['reference_population'],
                arm=arm['arm'], full_population_source_proxy_gain=arm['full_population_source_proxy_gain'],
                references_in_nonidentity_leaves=result['modified_reference_count']-unchanged,
                orientation_reference_counts=arm['orientation_reference_counts'],
                source_gate_passed=False, within_leaf_source_recall_preserved=True,
                source_report=str(out), query_evaluated=False))
        evidence.append(bind(out))
    closure = ROOT/'reports/round23-leaf-orientation-closed-v1.json'
    immutable(closure, dict(status='complete', registration=bind(experiment.MASTER), evidence=evidence,
        records=rows, costs=costs, both_primary_source_gates_failed=True,
        no_query_map_or_query_quality_evaluation=True, actual_support_transfer_not_triggered=True,
        source=bind(Path(__file__)), completed_utc=now()))
    table = ROOT/'delivery/round23-leaf-orientation-screen.csv'
    with table.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    lines = ['# Aligning child-tile interfaces adds too little', '',
        'Both reference scales fail the registered 0.1 percentage-point source threshold. The second sweep adds nothing to the first. '
        'No query map is evaluated and no actual-support transfer follows.', '',
        '| References | Sweeps | Full-population root source-recall gain | References in reflected leaves |',
        '| ---: | --- | ---: | ---: |']
    for r in rows:
        lines.append(f"| {r['reference_count']:,} | {r['arm']} | {100*r['full_population_source_proxy_gain']:.7f} pp | {r['references_in_nonidentity_leaves']:,} |")
    lines += ['',
        'Each leaf keeps its original rectangle, membership and within-leaf source15 recovery. The search chooses among identity and three '
        'axis reflections, scoring competition across the entire original root. It uses an ascending sweep followed by a descending sweep, '
        'strict improvements and incumbent tie retention. No orientation candidate fails the numerical bounds or within-leaf recall guard on these maps.', '',
        'Moving tens of thousands of references produces very few recovered root-neighbor relationships. This tests only discrete reflections of '
        'the existing child layouts. It does not rule out changing within-leaf distances, different partitions or a new root hierarchy.', '',
        '| References | Summed scheduler work | Charged CPU time | Largest sampled block RSS |',
        '| ---: | ---: | ---: | ---: |']
    for c in costs:
        lines.append(f"| {c['reference_count']:,} | {c['scheduler_wall_work_seconds']:.2f} s | {c['charged_cpu_seconds']:.2f} s | {c['maximum_per_block_sampled_rss_gib']:.3f} GiB |")
    lines += ['',
        'These overlapping block costs are work sums, not campaign elapsed time. No gradient optimizer is used.', '',
        'The related idea is sequential finite-label optimization from [Besag’s iterated conditional modes](https://www2.stat.duke.edu/homeweb/scs/Courses/Stat376/Papers/GibbsFieldEst/BesagDirtyPicsJRSSB1986.pdf). '
        'Here the objective is source-neighbor recovery, not a probabilistic image model. Two sweeps provide no global-optimality claim.', '',
        'Both scales were registered before selection. One million heldout and four million projection references are different populations under '
        'the same 2M source support, so these points do not define a reference-count scaling law.', '',
        '[All source outcomes](round23-leaf-orientation-screen.csv) · [Metric definitions](metric-card.md)', '']
    doc = ROOT/'delivery/round23-leaf-orientation-screen.md'; doc.write_text('\n'.join(lines))
    write(ROOT/'reports/round23-leaf-orientation-delivery-v1.json', dict(status='complete', closure=bind(closure),
        document=bind(doc), csv=bind(table), source=bind(Path(__file__)), completed_utc=now()))
    print(json.dumps(dict(closed=True, query_maps=0, costs=[{k: v for k, v in c.items() if k != 'receipts'} for c in costs])))


if __name__ == '__main__': run()
