"""Read-only audit of exact-prefix availability in the existing hierarchies."""
from .common import *
import numpy as np


def coverage_only(detail):
    return len(detail) == 2 and all(r['population'] >= 256 and r['mean'] >= .9 and
        r['bottom_decile_mean'] >= .5 for r in detail)


def run():
    rows=[]; bindings=[]
    for n,suffix in [(1000000,''),(4000000,'-4m')]:
        base_path=ROOT/'registrations'/f'round07-source-portfolio{suffix}-v1.json'
        base=read(base_path); statistics=dict(base['statistics']);bindings.append(bind(base_path))
        for family,stem,number in [('triangle','motif',10),('flow','flow',13)]:
            path=ROOT/'reports'/f'round{number:02d}-{stem}-window-probe{suffix}-v1.json'
            d=read(path);statistics[family]=d['statistics'][family];bindings.append(bind(path))
        for family,b in statistics.items():
            assert bind(b['path'])==b;stats=read(b['path']);bindings.append(b)
            assert stats['parent_fit']==base['parent']
            for depth in [0,1,2]:
                nodes=[(r['parent'],j,node) for r in stats['records'] for j,node in enumerate(r['nodes']) if node['depth']==depth]
                rejected=[];accepted=0;attempted=0
                for parent,j,node in nodes:
                    if 'split_accepted' not in node:continue
                    attempted+=1;accepted+=bool(node['split_accepted'])
                    if node['split_accepted']:continue
                    candidates=[node['split_diagnostics']] if 'split_diagnostics' in node else []
                    if 'pagerank_sweep' in node:
                        candidates=[c['coverage'] for c in node['pagerank_sweep']['attempted']]
                    possible=[d for d in candidates if coverage_only(d) and any(r['minimum_available']<15 for r in d)]
                    if possible:rejected.append(dict(parent=parent,node=j,population=node['population'],
                        stored_uniform_prefix_width=node['prefix_width'],coverage_passing_candidates=len(possible),
                        first_candidate=possible[0]))
                rows.append(dict(reference_count=n,source_support_rows=2000000,family=family,depth=depth,
                    nodes=len(nodes),rows=sum(node['population'] for _,_,node in nodes),attempted_nodes=attempted,
                    accepted_nodes=accepted,coverage_passing_but_availability_rejected_nodes=len(rejected),
                    availability_only_witnesses=rejected,
                    prefix_width_quantiles=np.quantile([node['prefix_width'] for _,_,node in nodes],[0,.1,.5,.9,1]).tolist() if nodes else [],
                    at_least_two_minimum_children=sum(node['population']>=512 for _,_,node in nodes)))
    out=ROOT/'reports/hierarchy-prefix-audit-v1.json'
    immutable(out,dict(status='complete',records=rows,inputs=bindings,
        core=bind(Path(__file__).with_name('adaptive_reference_core.py')),
        diagnostic_core=bind(REPO/'experiments/openalex_windows_20261024/joint_adaptive_core.py'),
        finding='restrict_prefix retains the minimum available length across every row in a child, discarding additional valid ordered neighbors from other rows. Later availability gates therefore use this shortened cache.',
        limitation='A coverage-passing but availability-rejected candidate is not proof that ragged storage would make it admissible: a genuinely short row may still fail. No gates are relaxed and no new geometry is produced here.',
        protected_roles_opened=False,source=bind(Path(__file__)),completed_utc=now()))
    doc=ROOT/'delivery/hierarchy-prefix-audit.md'
    lines=['# Hierarchy neighbor-prefix audit','',
        'The current child cache truncates every row to the shortest surviving neighbor list in that child. It preserves exact nearest-neighbor prefixes, but discards additional valid candidates from other rows. A later split can fail the availability guard even when its mean and tail neighbor retention are sufficient.','',
        '| References | Family | Depth | Attempted nodes | Accepted | Coverage passes but availability fails | Median cached width |',
        '|---:|---|---:|---:|---:|---:|---:|']
    for r in rows:
        if r['depth']==2:continue
        lines.append(f'| {r["reference_count"]:,} | {r["family"]} | {r["depth"]} | {r["attempted_nodes"]} | {r["accepted_nodes"]} | {r["coverage_passing_but_availability_rejected_nodes"]} | {r["prefix_width_quantiles"][2]:g} |')
    lines+=['','These counts identify a candidate-cache limitation, not a demonstrated quality gain. Preserving variable-length exact prefixes may recover some admissible splits; genuinely insufficient rows must still fail. All original retention, tail, minimum population and exact-neighbor requirements remain necessary.','',
        'The two reference populations use the same 2M source support but differ in role: heldout1M versus projection-prefix4M. They do not form a nested reference-density scaling comparison.','',f'Evidence: `{out}`.','']
    doc.write_text('\n'.join(lines))
    print(json.dumps([{k:r[k] for k in ['reference_count','family','depth','attempted_nodes','accepted_nodes','coverage_passing_but_availability_rejected_nodes']} for r in rows if r['depth']==1]))


if __name__=='__main__':run()
