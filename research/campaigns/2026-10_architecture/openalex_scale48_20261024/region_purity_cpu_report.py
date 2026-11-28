"""Mutable execution ledger for the same source-region diagnostic on CPUs."""
from .common import *
from . import region_purity_cpu as adapter
import csv
import io


def run():
    q=adapter.validate();r=read(adapter.REG);rows=[];bindings=[bind(adapter.QUAL),bind(adapter.REG)]
    for entry in r['jobs']:
        sp=read(entry['job']['path']);folder=ROOT/'jobs'/sp['id'];receipt=folder/'receipt.json';out=Path(sp['expected_outputs'][0])
        execution=read(receipt) if receipt.exists() else None;metric=read(out) if out.exists() else None
        if execution:bindings.append(bind(receipt))
        if metric:
            assert metric['execution_adapter']==bind(adapter.__file__) and metric['execution_qualification']==bind(adapter.QUAL)
            assert not metric['gpu_used'] and all(p['full_component_witnesses_passed'] for p in metric['panels']);bindings.append(bind(out))
        status=execution['status'] if execution else 'running' if (folder/'state.json').exists() else 'pending'
        rows.append(dict(dataset=entry['dataset'],role=entry['role'],status=status,metric_complete=metric is not None,
            wall_seconds=None if execution is None else execution['wall_seconds'],charged_cpu_seconds=None if execution is None else execution['charged_cpu_seconds'],
            gpu_stage_seconds=None if execution is None else execution['gpu_stage_seconds'],
            panels=0 if metric is None else len(metric['panels']),output=str(out),job=sp['id']))
    buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    table=ROOT/'delivery/region-purity-cpu-execution.csv';table.write_text(buf.getvalue());complete=sum(v['status']=='complete' and v['metric_complete'] for v in rows)
    lines=['# CPU execution of the source-region diagnostic','',f'Observed {now()}: {complete}/15 source producers complete. The two earlier GPU source producers remain unchanged.','',
        'The source-region diagnostic uses the same frozen256/1024-centroid codebooks,128 public queries, source-role populations and four candidate budgets across scales. It compares map-region agreement with source-region agreement; a ratio above one can indicate excess separation. CPU execution preserves the original source-universe function, FP64 arithmetic, component-distance handling of numerical boundaries, fractional ties and full-reference scalar witnesses. No new codebook or metric definition was introduced.','',
        'Qualification checks1024 actual source-row labels against direct components across all eight datasets, then replays128 query and257 reference labels at both granularities against each of two completed GPU producers. A synthetic million-row universe with duplicate vectors and centroids checks every source label and all eight query/four-budget agreements against direct components. Every real source producer still checks three complete-reference component witnesses. These checks establish the qualified metric path; they do not claim all CPU intermediate matrix entries are bitwise equal to GPU entries.','',
        'All15 replacements were never-started non-fit jobs. Their original queue items and specifications remain bound. Each CPU job has four threads,12GiB memory and a7200-second hard bound; the global24-thread,102GiB admission and880core-hour caps are unchanged. GPU truth and scoring retain their own reservations. The first qualifier passed its numerical checks but failed while including two completed GPU jobs in the replacement roster; that failed receipt and source are retained. The v2 qualifier excludes completed jobs.','',
        '| Dataset | Reference role | Execution | Complete source panels | Wall seconds | CPU seconds |','|---|---|---|---:|---:|---:|']
    for v in rows:
        wall='Pending' if v['wall_seconds'] is None else f"{v['wall_seconds']:.2f}";cpu='Pending' if v['charged_cpu_seconds'] is None else f"{v['charged_cpu_seconds']:.2f}"
        lines.append(f"| {v['dataset']} | {v['role']} | {v['status']} | {v['panels']} | {wall} | {cpu} |")
    lines+=['','These source completions enable the separately registered map comparisons. They do not by themselves mean every map comparison is finished. Union panels remain outside the original source-region extension. Source and map numerators, ratios, budgets and query uncertainty remain separate in the [metric definitions](metric-card.md).','',
        '[Execution CSV](region-purity-cpu-execution.csv) · [Qualification](../reports/region-purity-cpu-qualification-v1.json) · [Admission](../registrations/region-purity-cpu-execution-v1.json) · [Activation proof](../reports/region-purity-cpu-admission-v1.json)','']
    doc=ROOT/'delivery/region-purity-cpu-execution.md';doc.write_text('\n'.join(lines));out=ROOT/'reports/region-purity-cpu-delivery-latest.json'
    write(out,dict(status='complete' if complete==15 else 'partial',completed_producers=complete,expected_producers=15,rows=rows,inputs=bindings,
        document=bind(doc),table=bind(table),source=bind(__file__),observed_utc=now()))
    print('CPU source-region delivery',complete,'/15',flush=True)


if __name__=='__main__':run()
