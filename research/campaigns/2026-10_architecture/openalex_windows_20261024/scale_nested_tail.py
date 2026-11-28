"""Coverage-gated graph children inside the frozen actual2M atlas."""
from .common import *
from .nested_tail import refine
from .scale_place_v2 import context
from .scale_geometry import Rectangles
import numpy as np
import sys
import time


def priority():
    start = time.monotonic()
    reg = read(ROOT/'registrations/round31-v1.json')
    manifest, fp, fit, p, geo, parent, base, world, routed = context(reg['parent'])
    owner = np.load(p['owner']['path'])
    knn = np.load(manifest['source_graph']['indices']['path'], mmap_mode='r')[:, :15]
    from scipy.spatial import cKDTree
    tree = cKDTree(world)
    residual = np.empty(len(world), np.float64)
    for first in range(0, len(world), 8192):
        stop = min(first+8192, len(world))
        _, near = tree.query(world[first:stop], k=17, workers=4)
        row = np.arange(first, stop)
        pick = np.argsort(near == row[:, None], axis=1, kind='stable')[:, :15]
        near = np.take_along_axis(near, pick, axis=1)
        truth = knn[first:stop]
        inside = owner[truth] == owner[row, None]
        residual[first:stop] = (inside & ~(truth[:, :, None] == near[:, None, :]).any(axis=2)).sum(axis=1)/15
    out = ROOT/'data/scale2m/nested-priority'
    out.mkdir()
    np.save(out/'residual.f64.npy', residual)
    write(out/'complete.json', dict(status='complete', residual=bind(out/'residual.f64.npy'),
        fit=bind(fp), source_graph=manifest['source_graph'],
        role='Training-only refinement priority; cKDTree distance ties may choose a subset and are not a retrieval metric.',
        source=bind(Path(__file__)), registration=bind(ROOT/'registrations/round31-v1.json'),
        elapsed_seconds=time.monotonic()-start, completed_utc=now()))
    print('SCALE NESTED PRIORITY', time.monotonic()-start, flush=True)


def run(policy):
    start = time.monotonic()
    rp = ROOT/'registrations/round31-v1.json'
    reg = read(rp)
    assert policy in reg['policies']
    tail_floor = int(policy)/100
    qualification = read(ROOT/'reports/round31-tail-qualification-v1.json')
    assert qualification['status'] == 'passed' and qualification['core'] == bind(Path(__file__).with_name('nested_tail.py'))
    manifest, fp, fit, p, geo, parent, base, world, routed = context(reg['parent'])
    coarse = np.load(p['owner']['path'])
    knn = np.asarray(np.load(manifest['source_graph']['indices']['path'], mmap_mode='r')[:, :15])
    priority_path = ROOT/'data/scale2m/nested-priority/complete.json'
    pr = read(priority_path)
    assert pr['fit'] == bind(fp) and bind(pr['residual']['path']) == pr['residual']
    residual = np.load(pr['residual']['path'])
    owner, lo, hi, ancestor, geometry = refine(world, knn, coarse, p['geometry'], residual,
        'uniform', .90, budget=512, minimum=512, tail_floor=tail_floor)
    plo, phi = np.load(p['lower']['path']), np.load(p['upper']['path'])
    assert np.all(lo >= plo[ancestor]) and np.all(hi <= phi[ancestor])
    coverage = (owner[knn] == owner[:, None]).mean(axis=1)
    counts = np.bincount(owner)
    name = reg['parent']+f'-nested_tail{policy}-r90-b512'
    out = ROOT/'partitions'/name
    out.mkdir()
    for key, value in [('owner.i32.npy', owner), ('lower.f64.npy', lo), ('upper.f64.npy', hi), ('ancestor.i32.npy', ancestor)]:
        np.save(out/key, value)
    record = dict(status='complete', name=name, dataset='openalex-denseon', training_rows=2000000,
        parent=bind(fp), parent_partition=fit['partition'], method='nested_tail', dimension=2,
        requested_leaves=512, realized_leaves=len(counts),
        owner=bind(out/'owner.i32.npy'), lower=bind(out/'lower.f64.npy'), upper=bind(out/'upper.f64.npy'),
        ancestor=bind(out/'ancestor.i32.npy'), geometry=geometry,
        training_source_graph=manifest['source_graph'], priority=bind(priority_path), tail_floor=tail_floor,
        training_graph_coverage=dict(mean=float(coverage.mean()), quantiles=np.quantile(coverage, [0, .05, .5, .95, 1]).tolist()),
        training_point_weighted_owner_population=float(np.sum(counts.astype(np.float64)**2)/len(owner)),
        occupancy_quantiles=np.quantile(counts, [0, .05, .5, .95, 1]).tolist(),
        selection_roles=['train_2m'], original_coarse_owners_preserved=True,
        source=bind(Path(__file__)), registration=bind(rp), elapsed_seconds=time.monotonic()-start, completed_utc=now())
    write(out/'partition.json', record)
    print('SCALE NESTED GEOMETRY', policy, len(counts), coverage.mean(), record['training_point_weighted_owner_population'], flush=True)


def select():
    rp = ROOT/'registrations/round31-v1.json'
    reg = read(rp)
    records = []
    for policy in reg['policies']:
        path = ROOT/'partitions'/(reg['parent']+f'-nested_tail{policy}-r90-b512')/'partition.json'
        p = read(path)
        records.append(dict(policy=policy, partition=bind(path), name=p['name'],
            coverage=p['training_graph_coverage']['mean'], population=p['training_point_weighted_owner_population'],
            leaves=p['realized_leaves'], tail_floor=p['tail_floor']))
    _, _, _, parent_partition, _, _, _, _, _ = context(reg['parent'])
    original_counts = np.bincount(np.load(parent_partition['owner']['path']))
    original_load = float(np.sum(original_counts.astype(np.float64)**2)/original_counts.sum())
    eligible = [r for r in records if r['coverage'] >= .70 and r['leaves'] > 256 and r['population'] <= .80*original_load]
    chosen = min(eligible, key=lambda r: (-r['tail_floor'], r['population'])) if eligible else None
    immutable(ROOT/'registrations/round31-geometry-selection-v1.json', dict(status='selected' if chosen else 'stopped',
        chosen=chosen, candidates=records, original_population=original_load, rule='Highest tail floor among candidates with coverage>=.70 and point-weighted population<=.80of original; minimum population breaks ties. Training geometry only.',
        registration=bind(rp), created_utc=now()))
    print('SCALE NESTED SELECTED', chosen, flush=True)


def constrained_vote(anchors, owner, ancestor, query_parent):
    children = owner[anchors]
    allowed = ancestor[children] == query_parent[:, None]
    assert allowed.any(axis=1).all()
    matches = (children[:, :, None] == children[:, None, :]).sum(axis=2)
    return children[np.arange(len(children)), np.argmax(np.where(allowed, matches, -1), axis=1)]


def route():
    start = time.monotonic()
    selection = read(ROOT/'registrations/round31-geometry-selection-v1.json')
    assert selection['status'] == 'selected'
    pf = Path(selection['chosen']['partition']['path'])
    p = read(pf)
    reg = read(ROOT/'registrations/round31-v1.json')
    manifest, fp, fit, previous, oldgeo, parent, base, world, original = context(reg['parent'])
    owner = np.load(p['owner']['path'])
    ancestor = np.load(p['ancestor']['path'])
    counts = np.bincount(ancestor)
    unchanged = counts[ancestor[owner]] == 1
    lo, hi = np.load(p['lower']['path']), np.load(p['upper']['path'])
    from .train import pack
    coarse, transforms = pack(world, p, owner)
    coarse = coarse.astype(np.float32)
    coarse[unchanged] = world[unchanged]
    geo = Rectangles(p)
    new, _, _ = geo.route(coarse)
    np.testing.assert_array_equal(new[:, 1], owner)
    assert not new[:, 0].any()
    np.testing.assert_array_equal(ancestor[owner], original[:, 1])
    audit = oldgeo.audit(base, coarse)
    assert audit['finite'] and audit['ownership_violations'] == audit['outside_original_bounds'] == 0
    out = pf.parent/'coarse'
    out.mkdir()
    np.save(out/'train_2m.npy', coarse)
    roles = dict(train_2m=dict(coordinates=bind(out/'train_2m.npy'), rows=len(coarse)))
    scales = np.array([t['scale'] for t in transforms])
    lc = np.array([t['local_center'] for t in transforms])
    wc = np.array([t['world_center'] for t in transforms])
    audits = {}
    for role in ('dev_queries', 'ref_heldout', 'proj_8m'):
        rb = np.load(parent['roles'][role]['path'], mmap_mode='r')
        ab = manifest['anchors'][role]['neighbors']
        assert bind(ab['path']) == ab
        anchors = np.load(ab['path'], mmap_mode='r')
        path = out/f'{role}.npy'
        values = np.lib.format.open_memmap(path, mode='w+', dtype='<f4', shape=rb.shape)
        labels = np.lib.format.open_memmap(out/f'{role}.owners.npy', mode='w+', dtype='<i4', shape=(len(rb),))
        retained = 0.
        for first in range(0, len(rb), 16384):
            take = slice(first, min(first+16384, len(rb)))
            old = oldgeo.route(rb[take])[0]
            assert not old[:, 0].any()
            aa = np.asarray(anchors[take])
            label = constrained_vote(aa, owner, ancestor, old[:, 1])
            np.testing.assert_array_equal(constrained_vote(aa[::-1], owner, ancestor, old[::-1, 1]), label[::-1])
            mapped = wc[label]+(rb[take].astype(np.float64)-lc[label])*scales[label, None]
            mapped = np.maximum(lo[label]+.01*(hi[label]-lo[label]), np.minimum(hi[label]-.01*(hi[label]-lo[label]), mapped)).astype(np.float32)
            same = counts[old[:, 1]] == 1
            mapped[same] = rb[take][same]
            new = geo.route(mapped)[0]
            np.testing.assert_array_equal(new[:, 1], label)
            np.testing.assert_array_equal(ancestor[label], old[:, 1])
            audit = oldgeo.audit(rb[take], mapped)
            assert audit['finite'] and audit['ownership_violations'] == audit['outside_original_bounds'] == 0
            values[take], labels[take] = mapped, label
            retained += float((owner[aa] == label[:, None]).sum()/15)
        values.flush(); labels.flush()
        roles[role] = dict(coordinates=bind(path), owners=bind(out/f'{role}.owners.npy'), rows=len(rb), anchors=ab)
        audits[role] = dict(retained_exact_training_anchor_fraction=retained/len(rb), original_parent_owners_exact=True,
            child_route_replay_exact=True, independent_child_votes=True)
    write(pf.parent/'coarse-parent.json', dict(status='complete', name=p['name']+'-coarse-parent', partition=bind(pf),
        corrected_parent=parent['receipt'], roles=roles, transforms=transforms, routing_audits=audits,
        training_only_owner_fit=True, independent_query_owner_votes=True, original_parent_owners_preserved=True,
        routing='Majority of exactsource15 traininganchor childowners constrained to the already-frozen original parent; ties select nearest retained anchor group.',
        note='The initial child coordinates provide frozen routing and identity fallback. Child teacher geometry is evaluated separately.',
        protected_roles_opened=False, source=bind(Path(__file__)), registration=bind(ROOT/'registrations/round31-v1.json'),
        elapsed_seconds=time.monotonic()-start, completed_utc=now()))
    print('SCALE NESTED ROUTING READY', p['name'], audits['dev_queries'], flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'priority':
        priority()
    elif sys.argv[1] == 'select':
        select()
    elif sys.argv[1] == 'route':
        route()
    else:
        run(sys.argv[1])
