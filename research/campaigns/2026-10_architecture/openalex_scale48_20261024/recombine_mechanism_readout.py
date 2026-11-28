"""Count used versus merely proposed R14 cut mechanisms from saved tree metadata."""
from .common import *
from collections import Counter


def active_splits(nodes,leaves):
    leaves=set(leaves);visited_leaves=[];active=[]
    def visit(i):
        if i in leaves:visited_leaves.append(i);return
        assert nodes[i]['children'] and len(nodes[i]['children'])==2
        active.append(i)
        for child in nodes[i]['children']:visit(child)
    visit(0);assert set(visited_leaves)==leaves and len(visited_leaves)==len(leaves)
    assert len(active)+1==len(leaves)
    return active


def run():
    toy=[dict(children=[1,2]),dict(children=[3,4]),dict(children=None),dict(children=None),dict(children=None)]
    assert active_splits(toy,[0])==[] and active_splits(toy,[1,2])==[0]
    assert active_splits(toy,[2,3,4])==[0,1]
    contract=ROOT/'registrations/round14-recombination-mechanism-readout-v1.json';reg=read(contract)
    probe=ROOT/'reports/round14-recombine-window-probe-v1.json';result=read(probe)
    assert result['status']=='complete' and result['registration']==reg['source_registration']
    assert not result['query_truth_read'] and not result['query_coordinates_read']
    b=result['statistics']['recombine'];assert bind(b['path'])==b
    records=read(b['path'])['records'];assert [r['parent'] for r in records]==list(range(512))
    all_cuts=Counter();atoms=Counter()
    for record in records:
        for node in record['nodes']:
            detail=node.get('recombination')
            if detail is None:continue
            all_cuts['attempted_nodes']+=1
            if 'quotient' in detail:atoms[str(detail['quotient']['atom_count'])]+=1
            if detail['accepted']:
                all_cuts['accepted_parent' if detail['selected']['inherited_parent'] else 'accepted_novel']+=1
            else:all_cuts['rejected_nodes']+=1
    arms=[]
    for arm in result['records']:
        counts=Counter();family=Counter()
        for selection in arm['selected']:
            family[selection['family']]+=1
            if selection['family']!='recombine':continue
            record=records[selection['parent']];option=record['options'][selection['original_option']]
            cuts=active_splits(record['nodes'],option['leaves'])
            counts['selected_recombine_leaves']+=len(option['leaves'])
            counts['selected_recombine_split_nodes']+=len(cuts)
            for index in cuts:
                detail=record['nodes'][index]['recombination'];assert detail['accepted']
                counts['active_parent' if detail['selected']['inherited_parent'] else 'active_novel']+=1
        assert sum(family.values())==512
        arms.append(dict(arm=arm['arm'],additional_relative_loading_reduction=arm['additional_relative_loading_reduction'],
            source_gate_passed=arm['proxy_admission_passed'],selected_owner_families=dict(family),counts=dict(counts)))
    out=ROOT/'reports/round14-recombination-mechanism-readout-v1.json'
    immutable(out,dict(status='complete',contract=bind(contract),source_screen=bind(probe),statistics=b,
        all_proposed_cuts=dict(all_cuts),atom_count_distribution=dict(atoms),arms=arms,
        active_tree_walk_analytic_fixtures_passed=True,
        interpretation='Novel means the selected cut is neither input partition up to label complementation. Counts describe used ancestors of chosen leaves, not every unused proposal. They do not isolate causal benefit; a parent-only ablation would be needed for attribution. The interpretation contract was saved after the source output existed but before its results or node records were read.',
        source=bind(Path(__file__)),completed_utc=now()))
    lines=['# Binary partition recombination screen','',
        'R14 fails the 1% additional source-loading gate at both nonzero budgets, so it receives no query evaluation or 4M transfer.',
        '',f"Across all proposed trees, {all_cuts['accepted_novel']} accepted cuts are new regroupings and {all_cuts['accepted_parent']} reproduce one input partition. These are proposal counts, not used-map counts.",
        '', '| Source-loss arm | Additional loading reduction | Owners choosing recombination family | Used new cuts | Used parent cuts |',
        '| --- | ---: | ---: | ---: | ---: |']
    for arm in arms:
        lines.append(f"| {arm['arm']} | {100*arm['additional_relative_loading_reduction']:.4f}% | {arm['selected_owner_families'].get('recombine',0)} | {arm['counts'].get('active_novel',0)} | {arm['counts'].get('active_parent',0)} |")
    lines+=['', 'The family combines METIS and PageRank binary label intersections into at most four atoms, enumerates their seven or fewer nontrivial bipartitions, and retains the existing retention, packing and source-rank-loss rules. The motivating [graph-partition recombination paper](https://arxiv.org/abs/1110.0477) uses a connected overlay and multilevel refinement; neither is implemented here.',
        '', 'The family can also switch between existing parent cuts at different depths. Counts alone cannot attribute a gain to new regroupings. All values concern the source proxy; independent-query quality was not measured for this failed screen.','']
    path=ROOT/'delivery/round14-recombination-screen.md';path.write_text('\n'.join(lines))
    print(json.dumps(dict(all_proposed_cuts=dict(all_cuts),atom_counts=dict(atoms),arms=arms)))


if __name__=='__main__':run()
