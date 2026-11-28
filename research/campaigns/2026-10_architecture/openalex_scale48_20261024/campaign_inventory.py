"""Public-artifact campaign inventory; metadata only, no protected roles."""
from .common import *
from .scheduler import charged_cpu_seconds, memory_available, disk_used
from collections import Counter
import shutil
import time


def state(path):
    p = Path(path)
    if not p.exists():
        return 'pending'
    return read(p).get('status', 'present')


def run():
    observed = now()
    initial = read(ROOT/'reports/benchmark-matrix-initial-v1.json')
    cells = []
    for dataset in sorted(c['dataset'] for c in initial['conditions']):
        partial = dataset == 'minilm-wikipedia-en'
        methods = ['N2', 'U2-d', 'U2-n60']+(['N3', 'U3-d'] if dataset == 'openalex-denseon' else [])
        panels = ['ref-heldout', 'ref-train-4m']+([] if partial else ['3x-train-4m'])
        for method in methods:
            directory = ROOT/'benchmarks'/dataset/'4m'/method
            fp = directory/('fit_receipt.json' if method.startswith('N') else 'receipt.json')
            review = directory/'review.json'
            if dataset == 'openalex-denseon' and method == 'N2':
                fp = RANK/'correction/oa-4000000-N2-common-v3/fit_receipt.json'
                review = RANK/'reports/oa-4000000-N2-common-v3-review.json'
            scores = []
            for qr in ['dev_queries', 'train_512k']:
                for panel in panels:
                    p = ROOT/'benchmark-scores'/dataset/method/qr/panel/'summary.json'
                    s = state(p)
                    scores.append(dict(query_role=qr, reference_panel=panel, status=s,
                                       summary=str(p), recall=read(p)['global_recall'] if s == 'complete' else None))
            cells.append(dict(dataset=dataset, method=method, training_rows=4000000,
                original_full_union_feasible=not partial, fit_status=state(fp), fit_review_status=state(review),
                projection_status='included_in_neural_fit' if method.startswith('N') else state(directory/'projection/receipt.json'),
                expected_score_panels=len(scores), complete_score_panels=sum(s['status'] == 'complete' for s in scores),
                scores=scores))
    jobs = []
    cpu = gpu = 0.
    for p in (ROOT/'jobs').glob('*/receipt.json'):
        r = read(p)
        cpu += charged_cpu_seconds(r, p.parent)
        gpu += r.get('gpu_stage_seconds', 0.)
        jobs.append(dict(id=r['id'], status=r['status'], reason=r.get('reason'), ended_utc=r['ended_utc'],
                         wall_seconds=r['wall_seconds'], peak_rss_gib=r.get('peak_sampled_rss_bytes', 0)/1024**3,
                         peak_vram_gib=r.get('peak_sampled_vram_bytes', 0)/1024**3))
    queue = read(ROOT/'queue-status.json')
    # The controller replaces its polling snapshot with a small terminal receipt.
    # Live job detection remains independently verified by the v2 inventory.
    terminal = queue.get('status') == 'deadline_reached'
    if terminal:
        assert 'active' not in queue or not queue['active']
    else:
        assert 'active' in queue and 'blocked' in queue
    active = []
    for identifier in queue.get('active', []):
        s = read(ROOT/'jobs'/identifier/'state.json')
        active.append(dict(id=identifier, started_utc=s.get('started_utc'),
                           elapsed_seconds=time.time()-datetime.fromisoformat(s['started_utc']).timestamp(),
                           threads=s['spec']['threads'], reserved_memory_gib=s['spec']['memory_gib'], gpu=s['spec']['gpu']))
    result = dict(status='complete', observed_utc=observed, benchmark_conditions=cells,
        benchmark_totals=dict(conditions=len(cells), fit_complete=sum(c['fit_status'] == 'complete' for c in cells),
            fit_review_passed=sum(c['fit_review_status'] == 'passed' for c in cells),
            expected_public_score_panels=sum(c['expected_score_panels'] for c in cells),
            complete_public_score_panels=sum(c['complete_score_panels'] for c in cells)),
        active_jobs=active, completed_job_status_counts=dict(Counter(j['status'] for j in jobs)),
        recent_jobs=sorted(jobs, key=lambda j: j['ended_utc'])[-12:],
        blocked_reasons=dict(Counter(r['reason'] for r in queue.get('blocked', []))),
        queue_status=queue.get('status'),
        blocked_reasons_available=not terminal or 'blocked' in queue,
        measured_completed_cost=dict(charged_cpu_core_hours=cpu/3600, gpu_stage_hours=gpu/3600),
        resources=dict(available_memory_gib=memory_available()/1024**3,
                       data_free_gib=shutil.disk_usage(ROOT).free/1024**3, campaign_allocated_gib=disk_used(ROOT)/1024**3),
        metric_card=bind(ROOT/'delivery/metric-card.md'), source=bind(Path(__file__)),
        note='Metadata inventory, not a substitute for per-condition independent numerical reviews. Pending roles and the unavailable original Wikipedia union remain explicit.')
    tag=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    p=ROOT/'reports/campaign-inventories'/(tag+'.json')
    immutable(p, result)
    write(ROOT/'reports/campaign-inventory-latest.json', dict(inventory=bind(p), observed_utc=observed))
    print(json.dumps(dict(path=str(p), benchmarks=result['benchmark_totals'], active=active,
                          cost=result['measured_completed_cost'], resources=result['resources']), sort_keys=True), flush=True)


if __name__ == '__main__':
    run()
