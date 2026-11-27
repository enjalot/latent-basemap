"""Source-only ray-search delivery, preserving every failed candidate."""
from .common import *
from . import source_directed_ray_pilot as study
import csv
import io


def run():
    result=read(study.OUT) if study.OUT.exists() else None
    bindings=[bind(study.INTENT),bind(study.MASTER),bind(study.QUAL)]
    if result:bindings.append(bind(study.OUT))
    lines=['# Source-directed rank-region search','',f'Observed {now()}.','',
        'This source-only follow-up to the spatial pilot directs segment searches toward the fifteen source-positive sites and adds a small diverse beam to explore objective plateaus. References and original owners are unchanged. Every final coordinate retains the racing parent on exact objective ties.','',
        'The geometric motivation is the star-shaped k-neighbor environment in [Chang, Har-Peled and Raichel (2015), section4.1.1](https://sarielhp.org/research/papers/14/beer/beer.pdf): moving toward a site cannot increase its count of strictly closer competitors in exact arithmetic. This observation motivates directions, not a global optimizer. The beam heuristic is our adaptation; the paper\'s Pareto model and complexity results do not apply to this experiment.','',
        'Site-greedy2 performs two sequential passes toward all fifteen sites. Site-beam4 expands all fifteen segments from each of at most four states for two levels, selecting states by exact proxy, then spatial separation in normalized owner coordinates, then original proposal order. It can move between tied-score intermediate states. Fixed16x2 performs two full-owner sixteen-angle line sweeps as an extra-search control. Their domains and work are not equal.','',
        'Every segment uses the existing affine rank-event sweep, retains up to32 interval proposals plus its exact endpoint, and accepts by the existing exact tie-aware scorer. Qualification checks90segments/23130dense witnesses, monotone per-site strict ranks, duplicate and translated/scaled cases, endpoint behavior, deterministic unique diverse beams, independent request replay, ownership, full-score replay and work limits. A complete tie plateau retains the original final coordinate.','',
        'The256-query pilot fixes positions0,16,...,4080 and rotates allfour arms equally. Racing is recomputed bit-for-bit. Candidate timers are additional search after racing, including independent index construction. Shared source lookup and earlier queryline preparation are separate costs. A site candidate needs mean source-proxy gain at least.005, at least2% improved queries, incremental CPU at most racing CPU, projected shared full-panel wall at most900seconds and zero owner violations. The fixed-angle control cannot authorize transfer.','',
        'Any pilot pass would admit the complete4096-query source panel under the same quality/cost guards. Independent B15 gain of.001 with positive lower interval, allother budget and tileB15 lower guards of−.002, ownership and cost checks would then precede the remaining matched2M/4M cells. No8M extension is registered.','']
    rows=[]
    if result:
        gates={v['arm']:v for v in result['candidates']}
        lines+=['## Pilot results','',f"Full source panel admitted: **{result['full_query_panel_admitted']}**. Projected shared full-panel wall: {result['projected_shared_full_wall_seconds']:.3f}seconds.",'',
            '| Arm | Source proxy | Gain | Improved queries | Added CPU seconds | CPU / racing | Failed guards |',
            '|---|---:|---:|---:|---:|---:|---|']
        for arm,m in result['metrics'].items():
            g=gates.get(arm);fail='' if g is None else ', '.join(k for k,v in g['gate_components'].items() if not v)
            rows.append(dict(arm=arm,**{k:v for k,v in m.items() if not isinstance(v,(dict,list))},
                gate_passed=None if g is None else g['pilot_gate_passed'],failed_guards=fail))
            lines.append(f"| {arm} | {m['mean_source_proxy']:.6f} | {m['mean_proxy_gain']:+.6f} | {100*m['fraction_queries_improved']:.2f}% | {m['CPU_seconds']:.4f} | {m['CPU_ratio_to_replayed_racing']:.4f} | {fail or 'Control'} |")
        if not result['full_query_panel_admitted']:
            lines+=['','Both site candidates miss the original mean source-gain threshold. The experiment closes at this pilot; no full query panel, independent retrieval evaluation or4M extension is admitted. The inexpensive source screen is not a measured B15/FFR result on independent neighbors.','']
    costs=[]
    for p in sorted((ROOT/'jobs').glob('r37-*/receipt.json')):
        j=read(p);bindings.append(bind(p));costs.append(dict(job=p.parent.name,status=j['status'],wall_seconds=j['wall_seconds'],charged_cpu_seconds=j['charged_cpu_seconds']))
    tables={}
    for label,records in [('metrics',rows),('costs',costs)]:
        buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=list(dict.fromkeys(k for r in records for k in r)) or ['status']);w.writeheader();w.writerows(records)
        p=ROOT/'delivery'/f'source-directed-ray-{label}.csv';p.write_text(buf.getvalue());tables[label]=bind(p)
    lines+=['[Pilot metrics](source-directed-ray-metrics.csv) · [Charged jobs](source-directed-ray-costs.csv) · [Spatial pilot](spatial-branch-search.md) · [Parent racing evaluation](query-racing.md)','',
        'The registration filename retains a copied round36 prefix, but its bound intent is explicitly round37 and its jobs are r37. The immutable artifact and producer are preserved; this naming defect changes no method, threshold, input or result.','',
        'All256rows, every failed guard, coordinate, counter and timer remain available. Reference density, shape and corrected tissue remain inherited from the parent. Protected/test numerical outcomes remain closed. This adaptive public-development screen has no correction for selection, multiplicity, seeds or dataset variation.','']
    doc=ROOT/'delivery/source-directed-ray-search.md';doc.write_text('\n'.join(lines))
    write(ROOT/'reports/source-directed-ray-delivery-latest.json',dict(status='complete',source=bind(Path(__file__)),inputs=bindings,
        tables=tables,document=bind(doc),pilot_available=result is not None,observed_utc=now()))
    print('R37 source-only delivery refreshed.',flush=True)


if __name__=='__main__':run()
