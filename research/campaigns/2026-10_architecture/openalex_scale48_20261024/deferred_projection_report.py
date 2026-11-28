"""Disclose admitted frozen-support projection extensions still outside the budget."""
from .common import *
import csv
import io


def run():
    families=['support-projection-insert-','voxel2m-projection-insert-','voxel4m-projection-insert-']
    rows=[];roots=[];bindings=[]
    for qp in sorted((ROOT/'queue').glob('*.json')):
        if not any(qp.stem.startswith(prefix) for prefix in families):continue
        if (ROOT/'queue-cancelled'/qp.name).exists():continue
        queued=read(qp);spec=read(queued['job']['path']);assert spec['gpu'] and not spec['is_fit'] and spec['seconds']==2400
        name=spec['argv'][3];assert spec['argv'][-3:]==['proj_8m','0','8000000']
        folder=ROOT/'jobs'/spec['id'];receipt=folder/'receipt.json';output=Path(spec['expected_outputs'][0])
        if receipt.exists():status=read(receipt)['status']
        elif (folder/'state.json').exists():status=read(folder/'state.json')['status']
        else:status='not_started'
        prior=ROOT/'placements'/name/'world_bce256_f32/ref_heldout.00000000-1000000.json';r=read(prior)
        assert r['status']=='complete' and r['rows']==1000000 and r['training_only_support'] and not r['query_interactions']
        rows.append(dict(teacher=name,job=spec['id'],status=status,projection_rows=8000000,placement_complete=output.exists(),
            hard_bound_seconds=spec['seconds'],observed_1m_insertion_seconds=r['insertion_seconds'],
            simple8x_insertion_estimate_seconds=8*r['insertion_seconds'],output=str(output)))
        roots.append((spec['id'],set(spec['expected_outputs'])));bindings.extend([bind(qp),queued['job'],bind(prior)])
    assert len(rows)==10
    pending=[]
    for qp in (ROOT/'queue').glob('*.json'):
        if (ROOT/'queue-cancelled'/qp.name).exists():continue
        q=read(qp)
        if (ROOT/'jobs'/q['id']/'receipt.json').exists():continue
        spec=read(q['job']['path']);pending.append((q,spec))
    artifacts=set(p for _,outputs in roots for p in outputs);descendants=set(name for name,_ in roots)
    changed=True
    while changed:
        changed=False
        for q,spec in pending:
            if q['id'] in descendants:continue
            if artifacts.intersection(q['dependencies']):
                descendants.add(q['id']);artifacts.update(spec['expected_outputs']);artifacts.add(str(ROOT/'jobs'/q['id']/'receipt.json'));changed=True
    cost=sum(read(p).get('gpu_stage_seconds',0) for p in (ROOT/'jobs').glob('*/receipt.json'))/3600
    cap=read(ROOT/'campaign.json')['resources']['gpu_stage_hours_cap']
    complete=sum(r['placement_complete'] for r in rows);estimated=sum(r['simple8x_insertion_estimate_seconds'] for r in rows)/3600
    buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    cp=ROOT/'delivery/deferred-frozen-support-projections.csv';cp.write_text(buf.getvalue())
    lines=['# Frozen-support projection extensions left unevaluated','',
        f'Observed {now()}: {complete}/10 of these admitted 8M placement extensions are complete. Completed campaign GPU work is {cost:.4f} hours against the unchanged {cap:g}-hour cap; active work, if any, is additional. Each unstarted placement has a 2,400-second hard bound.','',
        'This is the earlier training-only layout family: six 2D teachers span 2M/4M support, 512/1,024 owners and cold/occupancy variants; four extruded 3D teachers span 2M/4M support and cold/occupancy variants. The maps are fixed while eight million new references are inserted independently using world_bce256_f32. Their completed 1M heldout insertion experiments remain valid.','',
        'These extensions are distinct from the completed reference-refitted 1M/2M/4M/8M ladder and the completed actual-support 2M/4M × 1M/4M query-search grid. The unavailable outputs are not replaced with those other experiments. Their 40 planned prefix score panels and prospective 8M checks therefore remain unevaluated, not failed quality gates.','',
        '| Teacher | Placement status | Observed insertion time for 1M (s) | Simple 8× estimate (s) |','|---|---|---:|---:|']
    for r in rows:lines.append(f"| {r['teacher']} | {r['status']} | {r['observed_1m_insertion_seconds']:.2f} | {r['simple8x_insertion_estimate_seconds']:.2f} |")
    lines+=['',f'The sum of simple 8× insertion estimates is {estimated:.3f} GPU hours before scoring and diagnostics. This is an engineering extrapolation from measured 1M work, not a measured 8M runtime or fitted scaling law. The explicit queue dependency graph currently places {len(descendants)} uncompleted jobs, including the ten roots, downstream of these placements. It may undercount implicit exports; the immutable queue/specification files retain the complete plan.','',
        'The original forecast barriers remain intact: the registered smaller prefixes must be scored and predictions frozen before their 8M outcomes are opened. No population substitution, partial-series pass or cap increase was used to complete this branch. A later campaign can resume the preserved jobs after allocating enough time and compute; both matched controls and all registered scale cells should remain in the roster.','',
        '[Placement ledger](deferred-frozen-support-projections.csv) · [Completed matched support/reference grid](matched-support-reference.md) · [Completed reference-refitted ladder](query-racing-reference-ladder.md) · [Canonical benchmark status](benchmark-progress.md)','']
    doc=ROOT/'delivery/deferred-frozen-support-projections.md';doc.write_text('\n'.join(lines))
    write(ROOT/'reports/deferred-frozen-support-projections-latest.json',dict(status='complete' if complete==10 else 'deferred_by_compute_budget',
        expected_placements=10,completed_placements=complete,planned_prefix_score_panels=40,rows=rows,
        explicit_pending_descendants=sorted(descendants),completed_gpu_hours=cost,gpu_cap_hours=cap,
        simple8x_insertion_estimate_hours=estimated,inputs=bindings,source=bind(__file__),document=bind(doc),csv=bind(cp),observed_utc=now()))
    print('Frozen-support8M placements',complete,'/10;',len(descendants),'explicit pending jobs',flush=True)


if __name__=='__main__':run()
