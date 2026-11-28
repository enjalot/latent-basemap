"""Mutable delivery ledger for qualified CPU canonical scoring."""
from .common import *
from . import canonical_cpu_scores as adapter
import csv
import io
import importlib


def run():
    q=adapter.validate();active=adapter
    from . import canonical_cpu_scores_v2
    if canonical_cpu_scores_v2.REG.exists():active=canonical_cpu_scores_v2;active.validate()
    registration=read(active.REG);rows=[];inputs=[bind(active.QUAL),bind(active.REG)]
    for entry in registration['jobs']:
        spec=read(entry['job']['path']);folder=ROOT/'jobs'/spec['id'];receipt=folder/'receipt.json';output=Path(spec['expected_outputs'][0])
        execution=read(receipt) if receipt.exists() else None
        state=read(folder/'state.json') if (folder/'state.json').exists() else {}
        score=read(output) if output.exists() else None
        if score:
            producer=importlib.import_module(spec['argv'][2])
            assert score['execution_adapter']==bind(producer.__file__) and score['execution_qualification']==bind(producer.QUAL)
            assert not score['gpu_used'] and score['scalar_ranks_and_top15_passed'];inputs.append(bind(output))
        if execution:inputs.append(bind(receipt))
        dataset,method,role,panel=entry['arguments']
        rows.append(dict(dataset=dataset,method=method,query_role=role,panel=panel,status=state.get('status','pending'),
            score_complete=score is not None,wall_seconds=None if execution is None else execution['wall_seconds'],
            cpu_seconds=None if execution is None else execution['charged_cpu_seconds'],gpu_seconds=None if execution is None else execution['gpu_stage_seconds'],
            exact_scalar_witnesses_passed=False if score is None else score['scalar_ranks_and_top15_passed'],
            backend='conservative_box_counts' if spec['argv'][2].endswith('_v2') else 'tree_candidates_and_dense_chunks',
            hard_bound_seconds=spec['seconds'],output=str(output),job=spec['id']))
    complete=sum(v['status']=='complete' and v['score_complete'] for v in rows)
    buf=io.StringIO();writer=csv.DictWriter(buf,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    csv_path=ROOT/'delivery/canonical-cpu-scores.csv';csv_path.write_text(buf.getvalue())
    lines=['# CPU execution of canonical map scores','',f'Observed {now()}: {complete}/36 replacement panels complete.','',
        'These jobs score the existing full-width and PCA768 DINO maps against the unchanged public source truth. They preserve all 4,096 query identities, 1M/4M/12M reference populations, self exclusion, fractional ties, six budgets, source-distance excess and six full-reference scalar rank/top15 witnesses. No fitted coordinates or truth are recomputed by this switch.','',
        'Qualification replays 12 actual MiniLM panels: two map methods, both query roles and all three reference counts. On eight fixed queries per panel, strict/tied ranks, top15 identities and FP64 distances, all six recalls, coverage and actual/requested budgets exactly match saved GPU results. Existing spatial-tree oracle tests also pass. This verifies the execution path on witnesses; every complete production panel must additionally pass its own six full-reference scalar checks.','',
        'The faster conservative-box counter adds 160 exhaustive synthetic cases across 2D/3D, extreme FP32 scales, duplicate coordinates, nextafter boundaries and collapsed maps, with 1,920 box-enclosure checks. It replays 38 queries on each of the same 12 real panels, then all 4,096 queries against a complete 12M-reference saved GPU result. The full rank pass takes 31.11 seconds; the bounded full qualification takes 53.7 seconds. Every strict/tied count, top15 position and FP64 distance, and all six budget arrays match exactly. This is a measured execution improvement, not a map-quality improvement.','',
        'The original score producer changes in exactly four places: rank import, qualification location, core binding and backend receipt. Each artifact names the CPU execution. Six review jobs follow the actual mixed-backend receipts while retaining all 17 original review assertions, including source snapshots and complete six-budget arithmetic replay. The first admission attempt stopped before any mutation because those review dependencies needed translation; its source and refusal record are retained.','',
        'All 36 original GPU jobs were unstarted at the first CPU admission. The faster counter subsequently replaces 27 still-unstarted CPU jobs; nine started/completed jobs retain the earlier backend. Both use two threads and 12 GiB. The earlier jobs retain 1,200/3,600/7,200-second limits for 1M/4M/12M panels; the faster jobs use 300/600/900 seconds. These limits are not runtime forecasts. Fixed-heldout panels have priority, followed by training and union panels. All campaign compute, memory, storage and time caps remain fixed.','',
        '| Dataset | Map | Query role | Reference panel | Status | Wall seconds | CPU seconds |','|---|---|---|---|---|---:|---:|']
    for r in rows:
        wall='—' if r['wall_seconds'] is None else f"{r['wall_seconds']:.2f}";cpu='—' if r['cpu_seconds'] is None else f"{r['cpu_seconds']:.2f}"
        lines.append(f"| {r['dataset']} | {r['method']} | {r['query_role']} | {r['panel']} | {r['status']} | {wall} | {cpu} |")
    lines+=['','[Execution CSV](canonical-cpu-scores.csv) · [First rank qualification](../reports/canonical-cpu-scores-qualification-v1.json) · [Box qualification](../reports/cpu-box-rank-qualification-v1.json) · [Full 4096 × 12M replay](../reports/cpu-box-rank-full-qualification-v1.json) · [Current admission](../registrations/canonical-cpu-scores-v2.json) · [Review routing](../reports/canonical-cpu-score-review-qualification-v2.json) · [Benchmark matrix](benchmark-progress.md)','']
    doc=ROOT/'delivery/canonical-cpu-scores.md';doc.write_text('\n'.join(lines))
    write(ROOT/'reports/canonical-cpu-scores-delivery-latest.json',dict(status='complete' if complete==36 else 'partial',completed_panels=complete,expected_panels=36,
        rows=rows,inputs=inputs,document=bind(doc),table=bind(csv_path),source=bind(__file__),observed_utc=now()))
    print('CPU canonical scoring delivery',complete,'/36',flush=True)


if __name__=='__main__':run()
