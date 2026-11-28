"""Keep the R48 source pilot separate from independent-query quality."""
from .common import *
from . import window_aware_query_pilot_v2 as experiment
import csv
import io


def run():
    experiment.validate();intent=read(experiment.original.INTENT);result=read(experiment.OUT) if experiment.OUT.exists() else None
    bindings=[bind(p) for p in [experiment.original.INTENT,experiment.AMENDMENT,experiment.QUAL,experiment.REG]]
    if result:bindings.append(bind(experiment.OUT));assert result['registration']==bind(experiment.REG)
    rows=[] if result is None else result['records'];costs=[]
    for p in sorted((ROOT/'jobs').glob('r48-window-aware-query-source-pilot*/receipt.json')):
        d=read(p);bindings.append(bind(p));costs.append(dict(id=p.parent.name,status=d['status'],wall_seconds=d['wall_seconds'],charged_cpu_seconds=d['charged_cpu_seconds'],receipt=str(p)))
    tables={}
    for name,records in [('source-pilot',rows),('costs',costs)]:
        b=io.StringIO();w=csv.DictWriter(b,fieldnames=list(dict.fromkeys(k for r in records for k in r)) or ['status']);w.writeheader();w.writerows(records)
        p=ROOT/'delivery'/('window-aware-query-'+name+'.csv');p.write_text(b.getvalue());tables[name]=bind(p)
    lines=['# Window-aware source neighbors for query placement','',f'Observed {now()}. This is an initial source-only screen on128 frozen public query rows at2M support/1M references.','',
        'The existing halving inserter scores fifteen source neighbors found inside the query’s owner. This experiment first searches the exact frozen fine075 loaded window for fifteen source neighbors, then allows the query coordinate to move only within its original owner. The new lookup reads source vectors and has its own measured cost. It is not parametric inference or a new benchmark truth.','',
        'The unusual connection is [Cai and Sarkis’s restricted additive Schwarz method (1999)](https://users.wpi.edu/~msarkis/papers/CS99.pdf), section2, Algorithm1. Their local solve uses overlapping input while restricting the applied correction to its original subdomain. Here that pattern motivates a broader source context and a confined query update. No linear-system convergence, PDE conservation or parallel speed claim transfers.','',
        '| Policy | Source positives | Map competitors | Extra search |','|---|---|---|---|',
        '| Frozen halving | Existing owner15 | Owner | None; exact starting control |',
        '| Owner15 extra2 | Existing owner15 | Owner | Two eight-direction sweeps |',
        '| Window15 owner negatives | Members of window15 inside owner | Owner | Same two sweeps |',
        '| Window15 window negatives | All window15 | Entire loaded window | Same two sweeps |',
        '| Guarded window15 | All window15 | Entire loaded window | Reuses preceding search; keeps result only if original owner15 proxy does not decrease |','',
        'All searches use the frozen halving coordinate as their center, the same inherited owner map15 scale as their trust radius, and the original owner bounds. Exact ties keep the previous position. The guard reuses the entire window search; its exclusive timer measures only added guard work, not the complete candidate cost.','',
        'Window source neighbors use FP64 cosine distance over the original vectors, with stable reference-ID tie breaking to choose exactly fifteen. This is an inference rule. Independent evaluation must retain the canonical fractional source/map tie treatment and original global truth. Source blocks contain1024 references; independent, reversed and spawned requests replay.','',
        'The source gate requires at least.005 mean window-source B15 gain over equal extra owner search, with owner-source B15 mean change at least−.005. Only the full-window and guarded policies can admit the full4096-query initial replication. That replication must then pass separate global B15 gains of.001 over both frozen halving and equal extra search, positive paired lower bounds, all other five global lower bounds≥−.002 and the fixed-window B15 lower guard. All policies transfer together only after those independent-query gates.','',
        'Pilot state: '+('queued; no result yet.' if result is None else 'source screen passes; full initial replication is eligible, and independent-query quality remains unmeasured.' if result['full_initial_replication_admitted'] else 'closed by the unchanged source gates; no full-query or scale admission.'),'']
    if rows:
        lines+=['| Policy | Owner-source B15 | Window-source B15 | Window gain vs equal search | Owner change vs equal search | Changed queries | Source gate |','|---|---:|---:|---:|---:|---:|---|']
        for r in rows:
            gate='Control / diagnostic' if not r['eligible'] else 'Pass' if r['source_gate_passed'] else 'Fail'
            lines.append(f"| {r['arm']} | {r['mean_owner_source_B15']:.6f} | {r['mean_window_source_B15']:.6f} | {r['window_source_difference_vs_equal_search']:+.6f} | {r['owner_source_difference_vs_equal_search']:+.6f} | {r['changed_queries']} | {gate} |")
        w=result['lookup_work']
        lines+=['',f"The128 queries read {result['new_source_vectors_read']:,} source vectors. Fetching consumed {w['fetch_cpu']:.3f} CPU seconds; cosine distances {w['distance_cpu']:.3f}; source selection {w['selection_cpu']:.3f}. These are shared lookup totals for the new policies, not an inherited cost charged to the owner-only control. The extra three request replays are counted in complete-job costs. Reference fitting, parent routing and original query placement remain separate.",'']
    lines+=['The first qualified attempt stopped on a self-tie assertion before publishing a pilot result. Differently sized BLAS matrix-vector products rounded an identical reference/positive projection differently. A synthetic witness reproduced a1.11e−16 discrepancy. The versioned correction replaces exactly two projection expressions with the same explicit two-term FP64 dot product; all other proposal statements, exact scoring checks, owner bounds, policies and thresholds remain. The assertion was retained. The failed attempt and its cost stay in the ledger.','',
        'The original qualification includes24 independent cosine checks,36 literal source-objective checks,128 existing owner-proxy replays and isolated worker checks. The correction adds448 projection/scoring checks across variable positive counts,18 constrained search cases and another set of serial/reversed/spawned worker replays. No independently scored quality outcome selected the repair.','',
        'Source proxies are not global recall. Every arm has the same loaded window and original reference coordinates, so source coverage, loading, requests and reference density/geometry remain unchanged. Full evaluation, if admitted, must report all six budgets, inverse-budget and cohort tails, source-distance excess and total lookup/search costs.','',
        '[Source pilot records](window-aware-query-source-pilot.csv) · [Complete-job costs](window-aware-query-costs.csv) · [Frozen intent](../registrations/round48-window-aware-query-intent-v1.json) · [Projection amendment](../registrations/round48-window-aware-query-projection-amendment-v2.json) · [Corrected qualification](../reports/window-aware-query-pilot-qualification-v2.json) · [Parent composition](query-window-fusion.md)','']
    p=ROOT/'delivery/window-aware-query.md';p.write_text('\n'.join(lines))
    write(ROOT/'reports/window-aware-query-delivery-latest.json',dict(status='complete',source=bind(__file__),inputs=bindings,
        pilot_complete=result is not None,source_replication_eligible=None if result is None else result['full_initial_replication_admitted'],tables=tables,document=bind(p),observed_utc=now()))
    print('R48 source pilot report','complete' if result else 'pending',flush=True)


if __name__=='__main__':run()
