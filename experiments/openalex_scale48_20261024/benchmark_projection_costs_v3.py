"""Display summed projection work separately from elapsed pipeline span."""
from .common import *
from . import benchmark_projection_costs_v2 as previous
import csv
import io


def run():
    reg=read(previous.REG);assert reg['source']==bind(previous.__file__)
    rows=[];lines=['# Canonical insertion costs','',
        'Insertion, producer and scheduler work below sum all distinct completed jobs. Elapsed span runs from the first preflight or adopted pilot to final assembly and includes queue waits. Concurrent pieces can make work exceed span; queue waits can make span exceed work. Assembly time alone is not the cost of the projection.',
        '', 'Forecasts retain their original role workloads and registration. Sixteen are prospective; the completed Fineweb U2-d comparison is retrospective. Batch, support size, geometry and contention can affect observed rates.',
        '', '| Dataset | Method | Rows | Constant prediction (min) | Support-power prediction (min) | Insertion work (min) | Scheduler work (min) | Elapsed span (min) |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in reg['records']:
        p=ROOT/'reports/benchmark-projection-cost-scaling'/(r['dataset']+'-'+r['method']+'.json')
        d=read(p) if p.exists() else None;o=d['observed'] if d else {};pred=r['prediction']['insertion_seconds']
        if d:assert d['status']=='complete' and d['forecast']==bind(previous.REG)
        pipeline='pipeline_span_seconds' in o
        span=o.get('pipeline_span_seconds',o.get('scheduler_wall_seconds'))
        row=dict(dataset=r['dataset'],method=r['method'],inserted_rows=sum(r['target_rows'].values()),
            target_batch=r['target_batch'],prospective=r['prospective'],status='complete' if d else 'pending',
            constant_per_row_prediction_seconds=pred['constant_per_row_seconds'],
            support_power_prediction_seconds=pred.get('two_support_power_seconds'),
            insertion_work_seconds=o.get('insertion_seconds'),producer_work_seconds=o.get('runner_elapsed_seconds'),
            scheduler_work_seconds=o.get('scheduler_wall_seconds'),elapsed_span_seconds=span,
            cpu_work_seconds=o.get('scheduler_cpu_seconds'),job_count=o.get('job_count',1 if d else None),
            assembly_only_seconds=o.get('assembly_elapsed_seconds'),max_individual_job_rss_bytes=o.get('scheduler_peak_rss_bytes'),
            timing_mode='concurrent_piece_pipeline' if pipeline else 'single_job' if d else 'pending',
            report_path=str(p),projection_path=r['target_projection'])
        rows.append(row);fmt=lambda x:'pending' if x is None else f'{x/60:.2f}'
        power=fmt(row['support_power_prediction_seconds']) if len(r['historical'])==2 else 'unavailable'
        lines.append(f"| {r['dataset']} | {r['method']} | {row['inserted_rows']:,} | {fmt(row['constant_per_row_prediction_seconds'])} | {power} | {fmt(row['insertion_work_seconds'])} | {fmt(row['scheduler_work_seconds'])} | {fmt(span)} |")
    lines[2:2]=[f"{sum(v['status']=='complete' for v in rows)}/{len(rows)} insertion conditions complete: {sum(v['timing_mode']=='concurrent_piece_pipeline' for v in rows)} use concurrent pieces and {sum(v['timing_mode']=='single_job' for v in rows)} use one job. These are execution modes, not different completion criteria.",'']
    lines+=['','Source search, fitting and scoring are separate costs. Maximum individual-job RSS does not measure concurrent aggregate memory. Wikipedia retains its valid 4M projection role; other targets use 8M projection rows, plus 1M heldout references and 4,096 development queries.',
        '', 'The two historical support sizes provide descriptive cost forecasts, without a timing confidence interval or universal complexity claim. [Machine-readable table](benchmark-projection-costs-v3.csv).','']
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ');report=ROOT/'reports/benchmark-projection-costs-v3'/(stamp+'.json')
    immutable(report,dict(status='complete',forecast=bind(previous.REG),records=rows,source=bind(Path(__file__)),observed_utc=now()))
    stream=io.StringIO();writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    cp=ROOT/'delivery/benchmark-projection-costs-v3.csv';cp.write_text(stream.getvalue())
    doc=ROOT/'delivery/benchmark-projection-costs-v3.md';doc.write_text('\n'.join(lines))
    write(ROOT/'reports/benchmark-projection-costs-v3-latest.json',dict(report=bind(report),csv=bind(cp),document=bind(doc)))
    print(json.dumps(dict(conditions=len(rows),complete=sum(r['status']=='complete' for r in rows),concurrent_piece_pipelines=sum(r['timing_mode']=='concurrent_piece_pipeline' for r in rows),single_job_completions=sum(r['timing_mode']=='single_job' for r in rows))))


if __name__=='__main__':run()
