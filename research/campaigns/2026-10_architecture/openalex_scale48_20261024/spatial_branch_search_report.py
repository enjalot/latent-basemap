"""Read-only delivery for the spatial search experiment and its source gate."""
from .common import *
from . import spatial_branch_search_pilot as study
import csv
import io


def run():
    intent=read(study.INTENT);bindings=[bind(study.INTENT)]
    result=read(study.OUT) if study.OUT.exists() else None
    if result:bindings.append(bind(study.OUT))
    if study.MASTER.exists():bindings.append(bind(study.MASTER))
    lines=['# Spatial branch search inside fixed tiles','',f'Observed {now()}.', '',
        'R30 improved independent query insertion by allocating search among dispersed starts. This experiment adds a different search geometry after its eight-to-four racing result, preserving the original reference map and every owner.', '',
        'The related idea is optimistic rectangle traversal from [Roussopoulos, Kelley and Vincent (1995)](https://sigmodrecord.org/publications/sigmodRecord/9506/pdfs/568271.223794.pdf). The inverse-placement objective and affine rank bound here are new adaptations. This is not the paper\'s R-tree/MINMAXDIST algorithm and inherits no complexity guarantee.', '',
        'For each of fifteen source-positive points, select up to64 distinct nearby owner references. The difference between squared distances to a competitor and to the positive is affine in the query coordinate. Its maximum over a rectangle is therefore computed at a corner. If at least15 competitors are strictly closer throughout that rectangle, the positive cannot enter its top15. Counting the positives that have not been ruled out gives an optimistic source-proxy bound.', '',
        'Branch128 and branch512 visit rectangles by descending bound, then relative area, with deterministic ties. Each visit evaluates the midpoint and bisects the longest normalized side. Breadth512 follows the same binary subdivision without bound pruning. Every arm retains the inherited racing coordinate on objective ties. Search spans the original owner rectangle and may exceed the earlier per-start trust circles; it never crosses an owner wall.', '',
        'Qualification covers affine extrema,5880 dense-grid bound witnesses, duplicates, scaling/translation, exact scorer replay, budget prefixes, unsplittable floating rectangles, independent reversed requests, and the complete synthetic spawned pipeline. The floating-point guard is tested conservatively; the remaining proxy gap is not a formal interval-arithmetic or true-neighbor retrieval certificate.', '',
        'The source-only pilot uses256 fixed public-development positions0,16,...,4080. Racing is recomputed from its original initializer and must replay bit-for-bit. The four timing orders each occur64times. Each branch builds its own index inside its timer. Branch CPU is incremental after racing; shared source lookup and prior queryline preparation are excluded and must be accounted separately.', '',
        'A branch must gain at least.005 mean source proxy, improve at least2% of queries, add no more CPU than racing itself, and project the shared4096-query four-arm run to at most900seconds including25% headroom with four workers. Any pass admits allfour arms to a bounded full source screen. Only a source-passing branch can authorize independent-query evaluation. The breadth control cannot authorize transfer.', '',
        'The independent-query gate then requires B15 gain at least.001 with positive paired lower bound over racing, other five lower bounds and tileB15 lower bound at least−.002, unchanged ownership and the same incremental CPU bound. A pass admits allfour arms at allthree remaining matched support/reference cells; no8M extension. Protected/test numerical outcomes remain closed.', '']
    metrics=[]
    if result:
        gates={v['arm']:v for v in result['candidates']}
        lines+=['## Source pilot','',f"All {result['query_count']} queries are retained. Full source panel admitted: **{result['full_query_panel_admitted']}**. The four-arm projected full wall time is {result['projected_shared_full_wall_seconds']:.2f} seconds.",'',
            '| Arm | Source proxy | Gain | Queries improved | CPU seconds | CPU / racing | Gate |',
            '|---|---:|---:|---:|---:|---:|---|']
        for arm,m in result['metrics'].items():
            g=gates.get(arm);passed=None if g is None else g['pilot_gate_passed']
            metrics.append(dict(arm=arm,**{k:v for k,v in m.items() if not isinstance(v,(list,dict))},pilot_gate_passed=passed,
                failed_guards='' if g is None else ', '.join(k for k,v in g['gate_components'].items() if not v)))
            lines.append(f"| {arm} | {m['mean_source_proxy']:.6f} | {m['mean_proxy_gain']:+.6f} | {100*m['fraction_queries_improved']:.2f}% | {m['CPU_seconds']:.4f} | {m['CPU_ratio_to_replayed_racing']:.3f} | {passed} |")
        lines+=['','The retained array contains every coordinate, source proxy, timer and search counter. NaN counter entries mean not applicable, with null summaries; no query is discarded. The pilot uses source anchors only and establishes no independent-query recall or FFR improvement.','']
    else:lines+=['The pilot is queued. No new actual branch outcome is available yet.','']
    costs=[]
    for p in sorted((ROOT/'jobs').glob('r36-*/receipt.json')):
        j=read(p);bindings.append(bind(p));costs.append(dict(job=p.parent.name,status=j['status'],wall_seconds=j['wall_seconds'],
            charged_cpu_seconds=j['charged_cpu_seconds'],gpu_stage_seconds=j['gpu_stage_seconds']))
    tables={}
    for label,rows in [('metrics',metrics),('costs',costs)]:
        buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=list(dict.fromkeys(k for r in rows for k in r)) or ['status']);w.writeheader();w.writerows(rows)
        p=ROOT/'delivery'/f'spatial-branch-search-{label}.csv';p.write_text(buf.getvalue());tables[label]=bind(p)
    lines+=['[Pilot metrics](spatial-branch-search-metrics.csv) · [Charged costs](spatial-branch-search-costs.csv) · [Parent racing experiment](query-racing.md) · [Metric definitions](metric-card.md)','',
        'Reference density, shape, corrected tissue and ownership are identical to the bound parent map. Any later evaluation must retain allsix budgets, paired effects, tails/cohorts, source-distance excess, inverse candidate budgets, tile loading/coverage, movement and compute. Public-development uncertainty does not correct for adaptive selection, multiple comparisons, optimizer seeds or dataset variation.','']
    doc=ROOT/'delivery/spatial-branch-search.md';doc.write_text('\n'.join(lines))
    write(ROOT/'reports/spatial-branch-search-delivery-latest.json',dict(status='complete',source=bind(Path(__file__)),inputs=bindings,
        pilot_available=result is not None,tables=tables,document=bind(doc),observed_utc=now()))
    print('R36 source delivery; pilot available:',result is not None,flush=True)


if __name__=='__main__':run()
