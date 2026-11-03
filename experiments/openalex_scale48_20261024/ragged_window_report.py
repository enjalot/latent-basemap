"""Close and describe the frozen R20 source-only screen."""
from .common import *
from .ragged_window_probe import MASTER,paths
import csv


def run():
    registration=read(MASTER);results=[];inputs=[];structure=[]
    for case in registration['cases']:
        n=case['reference_count'];rp,out=paths(n);probe=read(out)
        assert probe['status']=='complete' and probe['registration']==bind(rp) and probe['master']==bind(MASTER)
        assert not probe['query_coordinates_read'] and not probe['query_truth_read']
        assert not any(r['proxy_admission_passed'] for r in probe['records'])
        inputs.append(bind(out));stats={}
        for family,b in probe['statistics'].items():
            assert bind(b['path'])==b;stats[family]=read(b['path'])['records']
        for family in ['metis','pagerank','ragged_metis2','ragged_pagerank3']:
            for depth in [0,1,2,3]:
                nodes=[node for r in stats[family] for node in r['nodes'] if node['depth']==depth]
                if not nodes:continue
                structure.append(dict(reference_count=n,family=family,depth=depth,nodes=len(nodes),
                    attempted=sum('split_accepted' in x for x in nodes),accepted=sum(x.get('split_accepted',False) for x in nodes)))
        for row in probe['records']:
            leaves=[]
            for item in row['selected']:
                record=stats[item['family']][item['parent']]
                option=record['options'][item['original_option']]
                leaves.extend(record['nodes'][j] for j in option['leaves'])
            assert sum(x['population'] for x in leaves)==n
            results.append(dict(reference_count=n,source_support_rows=2000000,mode=row['mode'],arm=row['arm'],
                loss_budget=row['budget'],additional_source_loading_reduction_percent=100*row['additional_relative_loading_reduction'],
                source_gate_passed=row['proxy_admission_passed'],source_loading=row['portfolio_reference_weighted_loading'],
                selected_leaves=len(leaves),selected_depth3_leaves=sum(x['depth']==3 for x in leaves),
                source_elapsed_seconds=probe['elapsed_seconds']))
    closure=ROOT/'reports/round20-ragged-prefix-closed-v1.json'
    immutable(closure,dict(status='complete',registration=bind(MASTER),source_probes=inputs,
        no_query_evaluation_at_either_reference_scale=True,four_million_source_screen_executed=True,
        every_positive_source_arm_fails_frozen_one_percent_gate=True,no_new_query_fit_or_global_quality_claim=True,
        records=results,structure=structure,source=bind(Path(__file__)),completed_utc=now()))
    table=ROOT/'delivery/round20-ragged-prefix-screen.csv'
    with table.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]));writer.writeheader();writer.writerows(results)
    lines=['# Variable-length neighbor prefixes and a third hierarchy level','',
        'Neither reference scale passes the frozen 1% additional source-loading gate. No query maps or global quality scores follow this round. The 1M and 4M source screens take 47.97 and 196.65 seconds respectively.','',
        '| References | Variant | Source loss budget | Additional loading reduction | Selected leaves | Depth3 leaves | Gate |',
        '|---:|---|---:|---:|---:|---:|---|']
    for r in results:
        lines.append(f'| {r["reference_count"]:,} | {r["mode"]} | {100*r["loss_budget"]:.2f} pp | {r["additional_source_loading_reduction_percent"]:.4f}% | {r["selected_leaves"]} | {r["selected_depth3_leaves"]} | Fail |')
    lines+=['',
        '`ragged2` compares the four-family control with the addition of variable-prefix METIS and PageRank at depth2. `ragged3` adds a third level to the same PageRank tree and compares against the stronger ragged2 control. The zero-loss-budget rows are descriptive and cannot advance. These are reference-weighted source proxies, not measured query loading or global recall.', '',
        'The storage change preserves every row’s available ordered prefix. Padding never counts as a neighbor; all original exact-neighbor, coverage, tail, minimum population and loss-budget requirements remain. The synthetic qualifier demonstrates a split recovered solely by retaining previously discarded candidates. Real-data improvement under the frozen budget remains small.', '',
        '| References | Family | Second splits accepted / attempted |',
        '|---:|---|---:|']
    for r in structure:
        if r['depth']==1:lines.append(f'| {r["reference_count"]:,} | {r["family"]} | {r["accepted"]}/{r["attempted"]} |')
    lines+=['',
        'The PageRank depth2 options are an exact subset of its depth3 tree, so that depth comparison holds the shallower tree fixed. METIS retains its original traversal-based seed rule; additional accepted nodes can change later sibling seeds. Its real-data node counts are therefore not an isolated seed-controlled estimate of the storage effect.', '',
        'The populations differ: 1M heldout references and a 4M projection prefix, both under the same 2M source support. Both screens were committed before outcomes. This is not a nested-population scaling law or an actual 4M-support benchmark.', '',
        'The related idea comes from [LAMMPS neighbor-list storage](https://docs.lammps.org/Developer_par_neigh.html). This implementation uses masked buffers, not its paged allocator, Verlet skins, ghosts or migration. Original tile ownership remains fixed.', '',
        '[Source audit](hierarchy-prefix-audit.md) · [Full CSV](round20-ragged-prefix-screen.csv)', '',
        f'Evidence: `{closure}`.','']
    doc=ROOT/'delivery/round20-ragged-prefix-screen.md';doc.write_text('\n'.join(lines))
    write(ROOT/'reports/round20-ragged-prefix-delivery-v1.json',dict(status='complete',closure=bind(closure),
        document=bind(doc),csv=bind(table),source=bind(Path(__file__)),completed_utc=now()))
    print(json.dumps(dict(closed=True,query_maps=0,source_scales=[1000000,4000000],structure=[r for r in structure if r['depth']==1])))


if __name__=='__main__':run()
