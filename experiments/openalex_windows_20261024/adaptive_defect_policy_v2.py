"""Choose coarse or fine display blocks from train-only measured layout quality."""
from .common import *
from .adaptive_defect_core import prune_tree
from .scale_place_v2 import context
from .scale_geometry import Rectangles
from .scale_score_gpu import placed
import numpy as np
import time
import sys


def run(arm):
    start = time.monotonic()
    rp = ROOT/'registrations/round38-v1.json'
    reg = read(rp)
    assert arm in reg['arms']
    qp = ROOT/'reports/round38-defect-qualification-v1.json'
    q = read(qp)
    assert q['status'] == 'passed' and q['core'] == bind(Path(__file__).with_name('adaptive_defect_core.py'))
    manifest, pfp, pfit, pp, pgeo, pb, _, pw, po = context(reg['parent'])
    _, cfp, cfit, cp, cgeo, cb, _, cw, co = context(reg['child'])
    coarse = np.load(pp['owner']['path'])
    fine = np.load(cp['owner']['path'])
    ancestor = np.load(cp['ancestor']['path'])
    np.testing.assert_array_equal(ancestor[fine], coarse)
    score_bindings, recall = [], []
    for name, fitpath in [(reg['parent'], pfp), (reg['child'], cfp)]:
        path = ROOT/'data/adaptive-defect'/name/'complete.json'
        data = read(path)
        assert data['fit'] == bind(fitpath) and bind(data['recall']['path']) == data['recall']
        score_bindings.append(bind(path))
        recall.append(np.load(data['recall']['path']))
    graph = manifest['source_graph']['indices']
    assert bind(graph['path']) == graph
    knn = np.load(graph['path'], mmap_mode='r')[:, :15]
    counts = np.bincount(coarse)
    before = np.bincount(coarse, weights=(coarse[knn] == coarse[:, None]).sum(axis=1))
    after = np.bincount(coarse, weights=(fine[knn] == fine[:, None]).sum(axis=1))
    retention = after/np.maximum(before, 1)
    gain = np.bincount(coarse, weights=recall[1]-recall[0])/counts
    children = np.bincount(ancestor, minlength=len(counts))
    keep = (children > 1) & (retention >= .90) & (gain >= reg['arms'][arm])
    for i, node in enumerate(pp['geometry']['nodes']):
        assert node['lo'] == cp['geometry']['nodes'][i]['lo']
        assert node['hi'] == cp['geometry']['nodes'][i]['hi']
        if node['leaf_owner'] is None:
            assert node['children'] == cp['geometry']['nodes'][i]['children']
    mapping, lo, hi, new_ancestor, nodes = prune_tree(pp['geometry']['nodes'], cp['geometry']['nodes'], ancestor, keep)
    owner = mapping[fine]
    np.testing.assert_array_equal(new_ancestor[owner], coarse)
    source_population = np.bincount(fine)
    selected_population = np.bincount(owner)
    for node in reversed(nodes):
        label = node['leaf_owner']
        if label is not None:
            population = int(source_population[mapping == label].sum())
            assert population == selected_population[label]
        else:
            population = sum(nodes[c]['population'] for c in node['children'])
        if 'population' in node:
            assert node['population'] == population
        node['population'] = population
    assert nodes[0]['population'] == len(owner)

    name = reg['names'][arm]
    out = ROOT/'partitions'/name
    out.mkdir()
    files = {'owner.i32.npy': owner, 'lower.f64.npy': lo, 'upper.f64.npy': hi,
             'ancestor.i32.npy': new_ancestor, 'keep_fine.bool.npy': keep, 'fine_to_selected.i32.npy': mapping}
    for filename, value in files.items():
        np.save(out/filename, value)
    decision = [dict(parent=i, points=int(counts[i]), original_children=int(children[i]),
        retained_source_edges=float(retention[i]), training_recall_difference=float(gain[i]),
        keep_children=bool(keep[i])) for i in range(len(counts))]
    ncounts = np.bincount(owner)
    p = dict(status='complete', name=name, dataset='openalex-denseon', training_rows=2000000,
        parent=bind(pfp), parent_partition=pfit['partition'], fine_teacher=bind(cfp), fine_partition=cfit['partition'],
        method='adaptive_defect', dimension=2, realized_leaves=len(ncounts), requested_leaves=None,
        owner=bind(out/'owner.i32.npy'), lower=bind(out/'lower.f64.npy'), upper=bind(out/'upper.f64.npy'),
        ancestor=bind(out/'ancestor.i32.npy'), keep_fine=bind(out/'keep_fine.bool.npy'),
        fine_to_selected=bind(out/'fine_to_selected.i32.npy'), decisions=decision,
        geometry=dict(nodes=nodes, cell_type='Inherited coarse or fine rectangles, selected per original parent',
            original_coarse_owners_preserved=True, new_coarse_atlas=False),
        training_point_weighted_owner_population=float(np.sum(ncounts.astype(np.float64)**2)/len(owner)),
        training_graph_coverage=float((owner[knn] == owner[:, None]).mean()),
        selection_roles=['train_2m'], policy='Preserve>=90% originalparent internal source edges and measured mean owner-restricted trainingB15 change>=registeredfloor.',
        training_statistics=score_bindings, training_source_graph=manifest['source_graph'],
        original_coarse_owners_preserved=True, source=bind(Path(__file__)), registration=bind(rp), completed_utc=now())
    pf = out/'partition.json'
    write(pf, p)
    geo = Rectangles(p)
    coarse_folder = out/'coarse'
    coarse_folder.mkdir()
    roles, audits, role_labels = {}, {}, {}
    for role in ('train_2m', 'dev_queries', 'ref_heldout', 'proj_8m'):
        a = np.load(pb['roles'][role]['path'], mmap_mode='r')
        b = np.load(cb['roles'][role]['path'], mmap_mode='r')
        old = pgeo.route(a)[0]
        child = cgeo.route(b)[0]
        assert not old[:, 0].any() and not child[:, 0].any()
        np.testing.assert_array_equal(ancestor[child[:, 1]], old[:, 1])
        mixed = np.where(keep[old[:, 1], None], b, a).astype(np.float32)
        routed = geo.route(mixed)[0]
        np.testing.assert_array_equal(routed[:, 1], mapping[child[:, 1]])
        np.testing.assert_array_equal(new_ancestor[routed[:, 1]], old[:, 1])
        audit = pgeo.audit(a, mixed)
        assert audit['finite'] and audit['ownership_violations'] == audit['outside_original_bounds'] == 0
        path = coarse_folder/(role+'.npy')
        np.save(path, mixed)
        roles[role] = dict(coordinates=bind(path), rows=len(mixed))
        audits[role] = audit
        role_labels[role] = routed[:, 1].copy()
    coarse_path = out/'coarse-parent.json'
    write(coarse_path, dict(status='complete', roles=roles, original_parent=pfit['coarse_parent'],
        original_fine_parent=cfit['coarse_parent'], partition=bind(pf), original_owner_audits=audits,
        registration=bind(rp), source=bind(Path(__file__)), completed_utc=now()))
    world = np.where(keep[coarse, None], cw, pw).astype(np.float32)
    audit = geo.audit(np.load(roles['train_2m']['coordinates']['path'], mmap_mode='r'), world)
    assert audit['finite'] and audit['ownership_violations'] == audit['outside_original_bounds'] == 0
    np.testing.assert_array_equal(world[keep[coarse]], cw[keep[coarse]])
    np.testing.assert_array_equal(world[~keep[coarse]], pw[~keep[coarse]])
    loading = {}
    for panel, labels in [('heldout-1000000', role_labels['ref_heldout']), ('projection-8000000', role_labels['proj_8m']),
                           ('mixed-10000000', np.r_[role_labels['train_2m'], role_labels['proj_8m']])]:
        population = np.bincount(labels, minlength=len(ncounts))
        loaded = population[role_labels['dev_queries']]
        loading[panel] = dict(mean=float(loaded.mean()), quantiles=np.quantile(loaded, [0, .05, .5, .95, 1]).tolist())
    fitout = ROOT/'fits'/name
    fitout.mkdir()
    np.save(fitout/'coordinates.f32.npy', world)
    write(fitout/'fit.json', dict(status='complete', name=name, training_rows=2000000, dimension=2,
        coordinates=bind(fitout/'coordinates.f32.npy'), partition=bind(pf), coarse_parent=bind(coarse_path),
        parent=bind(pfp), fine_parent=bind(cfp), engine='train_only_adaptive_display_policy', optimization_steps=0,
        every_coordinate_copied_bitwise_from_selected_display_level=True, containment=audit,
        coarse_parents_refined=int(keep.sum()), coarse_parents_stopped=int((~keep).sum()),
        reference_loading=loading, selection_roles=['train_2m'], protected_roles_opened=False,
        qualification=bind(qp), registration=bind(rp), source=bind(Path(__file__)),
        elapsed_seconds=time.monotonic()-start, completed_utc=now()))
    print('ADAPTIVE DISPLAY POLICY', arm, len(ncounts), int(keep.sum()), loading, time.monotonic()-start, flush=True)


def compose(arm, method, role, first='0', count='4096'):
    start = time.monotonic()
    first, count = int(first), int(count)
    rp = ROOT/'registrations/round38-v1.json'
    reg = read(rp)
    assert arm in reg['arms'] and method in ('mean1', 'micro_source10')
    assert role in ('dev_queries', 'ref_heldout', 'proj_8m')
    name = reg['names'][arm]
    manifest, fp, fit, p, geo, parent, base, tc, owner = context(name)
    _, pfp, pfit, pp, pgeo, pb, _, _, _ = context(reg['parent'])
    keep = np.load(p['keep_fine']['path'])
    rb = np.load(parent['roles'][role]['path'], mmap_mode='r')
    original = np.load(pb['roles'][role]['path'], mmap_mode='r')
    a, ab = placed(reg['parent'], method, role, len(rb))
    b, bb = placed(reg['child'], method, role, len(rb))
    assert first+count <= len(rb)
    def insert(rows):
        original_owner = pgeo.route(original[rows])[0]
        assert not original_owner[:, 0].any()
        choose = keep[original_owner[:, 1]]
        return np.where(choose[:, None], b[rows], a[rows])
    out = ROOT/'placements'/name/method
    out.mkdir(parents=True, exist_ok=True)
    path = out/f'{role}.{first:08d}-{count}.npy'
    assert not path.exists()
    value = insert(np.arange(first, first+count))
    audit = geo.audit(rb[first:first+count], value)
    assert audit['finite'] and audit['ownership_violations'] == audit['outside_original_bounds'] == 0
    witness = np.unique([first, first+count//2, first+count-1])
    for rows in [witness, witness[::-1], *[np.array([r]) for r in witness]]:
        np.testing.assert_array_equal(insert(rows), value[rows-first])
    if method == 'mean1':
        from .scale_place_v2 import anchor_mean
        anchors = np.load(manifest['anchors'][role]['neighbors']['path'], mmap_mode='r')
        expected, _ = anchor_mean(rb[witness], anchors[witness], tc, owner, geo, 1)
        np.testing.assert_array_equal(expected, value[witness-first])
    np.save(path, value)
    np.testing.assert_array_equal(np.load(path, mmap_mode='r'), value)
    write(path.with_suffix('.json'), dict(status='complete', fit=bind(fp), partition=fit['partition'],
        role=role, first=first, rows=count, method=method, coordinates=bind(path),
        parent_coordinates=parent['roles'][role], original_placements=ab, fine_placements=bb,
        containment=audit, bitwise_independent_requests=True, independent_request_witnesses=witness.tolist(),
        coordinate_copy_only=True, training_only_support=True, query_interactions=False,
        nearest_anchor_recomputed_for_selected_policy=method == 'mean1',
        selection_roles=['train_2m'], protected_roles_opened=False, source=bind(Path(__file__)),
        registration=bind(rp), elapsed_seconds=time.monotonic()-start, completed_utc=now()))
    print('ADAPTIVE POLICY PLACEMENT', arm, method, role, first, count, flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'compose':
        compose(*sys.argv[2:])
    else:
        run(sys.argv[1])
