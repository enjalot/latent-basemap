"""One additional adaptive level, chosen only from captured source neighborhoods."""
from .common import *
from .atlas_partition_v2 import graph, metis
from .joint_diffusion_cut import choose
from .joint_adaptive_core import diagnostics, filtered
import numpy as np
import copy
import sys
import time


def run(panel,arm):
    start = time.monotonic()
    rp = ROOT/'registrations/round51-v1.json'; reg = read(rp)
    if panel == 'projection-8000000':
        selection=read(ROOT/'registrations/round51-large-selection-v1.json')
        assert selection['launch_large'] and selection['arm']==arm
    qualification = ROOT/'reports/round46-qualification-v1.json'
    q = read(qualification)
    assert q['status'] == 'passed' and q['core'] == bind(Path(__file__).with_name('joint_adaptive_core.py'))
    parent_path = ROOT/'fits'/reg['parents'][panel]/'fit.json'
    fit = read(parent_path)
    p = read(fit['partition']['path']); g = read(fit['local_graph']['path'])
    assert bind(fit['partition']['path']) == fit['partition']
    assert g['partition'] == fit['partition']
    original_owner = np.load(p['owner']['path'])
    owner = np.empty_like(original_owner)
    world = np.load(fit['coordinates']['path'], mmap_mode='r')
    local = np.load(fit['local']['path'], mmap_mode='r')
    nodes = copy.deepcopy(p['geometry']['nodes'])
    leaves = {int(n['leaf_owner']): i for i,n in enumerate(nodes) if n['leaf_owner'] is not None}
    name = reg['partitions'][panel][arm]
    out = ROOT/'partitions'/name
    assert not out.exists() or not any(out.iterdir()), 'only empty pre-data failed-attempt directories may be reused'
    out.mkdir(exist_ok=True)
    graphs = ROOT/'data/local-graphs'/name
    assert not graphs.exists() or not any(graphs.iterdir())
    graphs.mkdir(exist_ok=True)
    lower, upper, parent_labels, selected_parents, records, tasks = [], [], [], [], [], []
    for binding in g['files']:
        assert bind(binding['path']) == binding
        a = np.load(binding['path']); rows = a['rows']; ix = a['indices']
        parent = int(original_owner[rows[0]])
        assert (original_owner[rows] == parent).all()
        if arm=='metis': labels,cut=metis(graph(ix[:,1:16]),2,seed=20261024+parent)
        else:
            assert arm=='diffusion'
            labels,cut,_=choose(ix,parent,reg['split_rule'])
        accept, diagnostic = diagnostics(ix, labels, **reg['split_rule'])
        records.append(dict(parent=parent, accepted=accept, cut=cut, children=diagnostic))
        node_ix = leaves[parent]; node = nodes[node_ix]
        lo, hi = np.array(node['lo']), np.array(node['hi'])
        if accept:
            selected_parents.append(parent)
            axis = int(np.argmax(hi-lo))
            # Orient the two source groups using their current map centroids.
            if world[rows[labels == 0], axis].mean() > world[rows[labels == 1], axis].mean():
                labels = 1-labels
            fraction = float((labels == 0).mean())
            threshold = float(lo[axis]+fraction*(hi[axis]-lo[axis]))
            child_nodes = []
            for side in range(2):
                take, neighbors = filtered(ix, labels, side)
                child_lo, child_hi = lo.copy(), hi.copy()
                if side == 0: child_hi[axis] = threshold
                else: child_lo[axis] = threshold
                label = len(lower); lower.append(child_lo); upper.append(child_hi); parent_labels.append(parent)
                owner[rows[take]] = label
                child_nodes.append(len(nodes))
                nodes.append(dict(lo=child_lo.tolist(), hi=child_hi.tolist(), parent=node_ix,
                    depth=node['depth']+1, population=len(take), leaf_owner=label))
                path = graphs/f'leaf{label:04d}.npz'
                np.savez(path, rows=rows[take], indices=neighbors)
                tasks.append(dict(arm='refined', graph=bind(path), factor=float(np.sqrt(len(take)/len(rows))),
                    seed=42+parent, owner=label, parent=parent))
            node.update(leaf_owner=None, axis=axis, threshold=threshold, children=child_nodes)
            tasks.append(dict(arm='coarse', graph=binding, factor=1., seed=42+parent, owner=parent, parent=parent))
        else:
            label = len(lower); lower.append(lo); upper.append(hi); parent_labels.append(parent)
            owner[rows] = label; node['leaf_owner'] = label
        if parent % 64 == 0: print('ADAPTIVE JOINT PARTITION', panel, parent, len(selected_parents), flush=True)
    assert len(records) == p['realized_leaves']
    count = np.bincount(owner)
    for node in reversed(nodes):
        if node['leaf_owner'] is not None: node['population'] = int(count[node['leaf_owner']])
        else: node['population'] = sum(nodes[c]['population'] for c in node['children'])
    for fn,value in [('owner.i32.npy',owner),('lower.f64.npy',np.asarray(lower)),('upper.f64.npy',np.asarray(upper)),
                     ('parent_owner.i32.npy',np.asarray(parent_labels,np.int32))]: np.save(out/fn,value)
    part = dict(p, name=name, method='adaptive_joint_source_bisection', realized_leaves=len(lower),
        owner=bind(out/'owner.i32.npy'), lower=bind(out/'lower.f64.npy'), upper=bind(out/'upper.f64.npy'),
        parent_owner=bind(out/'parent_owner.i32.npy'), geometry=dict(p['geometry'], nodes=nodes),
        parent_fit=bind(parent_path), selected_parents=selected_parents, split_diagnostics=records,
        selection='Captured source90 only; evaluation truth and recall never used.',
        source=bind(Path(__file__)), registration=bind(rp), completed_utc=now())
    assert np.array_equal(np.asarray(parent_labels)[owner], original_owner)
    from .train import pack
    initial, _ = pack(local, part, owner)
    from .scale_geometry import Rectangles
    old_route = Rectangles(p).route(initial)[0]
    assert (old_route[:,0] == 0).all() and np.array_equal(old_route[:,1], original_owner)
    # Rectangular child areas exactly cover their immutable parent footprints.
    area = np.prod(np.asarray(upper)-np.asarray(lower),axis=1)
    old_area = np.prod(np.load(p['upper']['path'])-np.load(p['lower']['path']),axis=1)
    np.testing.assert_allclose(np.bincount(parent_labels,weights=area),old_area,rtol=1e-12,atol=1e-12)
    np.save(out/'initial.f64.npy',initial);part['initial']=bind(out/'initial.f64.npy')
    n=p['reference_count'];refs=np.bincount(owner[:n],minlength=len(lower))
    oldrefs=np.bincount(original_owner[:n],minlength=p['realized_leaves'])
    part['query_loaded_references']=dict(mean=float(refs[owner[n:]].mean()),
        parent_mean=float(oldrefs[original_owner[n:]].mean()),
        ratio=float(refs[owner[n:]].mean()/oldrefs[original_owner[n:]].mean()))
    write(out/'partition.json',part)
    write(graphs/'complete.json',dict(status='complete',partition=bind(out/'partition.json'),tasks=tasks,
        source_graph=fit['local_graph'], selected_parents=selected_parents,
        exact15_inherited_prefix=True, all_original_ancestor_owners_replayed=True,
        child_area_conservation=True, qualification=bind(qualification),source=bind(Path(__file__)),
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('ADAPTIVE JOINT COMPLETE',panel,len(selected_parents),part['query_loaded_references'],flush=True)


if __name__ == '__main__': run(*sys.argv[1:])
