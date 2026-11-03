"""New initial child routing with the same frozen teacher and coarse owners."""
from .common import *
from .diffusion_router_core import histogram, choose
from .scale_place_v2 import context
import numpy as np
import time
import sys


def prepare():
    start = time.monotonic()
    rp = ROOT/'registrations/round34-v1.json'
    reg = read(rp)
    qp = ROOT/'reports/round34-router-qualification-v1.json'
    q = read(qp)
    assert q['status'] == 'passed' and q['core'] == bind(Path(__file__).with_name('diffusion_router_core.py'))
    manifest, fp, fit, p, geo, parent, base, tc, routed = context(reg['parent'])
    owner = np.load(p['owner']['path'])
    np.testing.assert_array_equal(owner, routed[:, 1])
    graph = manifest['source_graph']['indices']
    assert bind(graph['path']) == graph
    neighbors = np.load(graph['path'], mmap_mode='r')[:, :15]
    out = ROOT/'data/diffusion-router'
    out.mkdir()
    path = out/'histogram.u8.npy'
    values = np.lib.format.open_memmap(path, mode='w+', dtype='u1', shape=(len(owner), p['realized_leaves']))
    for first in range(0, len(owner), 16384):
        last = min(first+16384, len(owner))
        values[first:last] = histogram(neighbors[first:last], owner, p['realized_leaves'])
    values.flush()
    witness = np.array([0, 999999, 1999999])
    np.testing.assert_array_equal(histogram(neighbors[witness], owner, p['realized_leaves']), values[witness])
    write(out/'complete.json', dict(status='complete', histogram=bind(path), parent=bind(fp), partition=fit['partition'],
        source_graph=manifest['source_graph'], training_only_support=True, protected_roles_opened=False,
        row_mass_exactly15=True, source=bind(Path(__file__)), core=bind(Path(__file__).with_name('diffusion_router_core.py')),
        qualification=bind(qp), registration=bind(rp), elapsed_seconds=time.monotonic()-start, completed_utc=now()))
    print('DIFFUSION HISTOGRAM READY', time.monotonic()-start, flush=True)


def run(arm):
    start = time.monotonic()
    rp = ROOT/'registrations/round34-v1.json'
    reg = read(rp)
    assert arm in reg['arms']
    strength = reg['arms'][arm]
    manifest, fp, fit, p, geo, parent, base, tc, routed = context(reg['parent'])
    prep = ROOT/'data/diffusion-router/complete.json'
    data = read(prep)
    assert data['parent'] == bind(fp) and bind(data['histogram']['path']) == data['histogram']
    hist = np.load(data['histogram']['path'], mmap_mode='r')
    owner = np.load(p['owner']['path'])
    ancestor = np.load(p['ancestor']['path'])
    lower, upper = np.load(p['lower']['path']), np.load(p['upper']['path'])
    sentinel = ((lower+upper)/2).astype(np.float32)
    np.testing.assert_array_equal(geo.route(sentinel)[0][:, 1], np.arange(len(lower)))
    name = reg['parent']+'-router'+arm
    pd = ROOT/'partitions'/name
    pd.mkdir()
    partition = dict(p, name=name, method='nested_graph_diffusion_initial_router',
        parent_partition=fit['partition'], training_geometry_unchanged=True, initial_external_child_router=arm,
        old_external_child_owners_preserved=False, original_coarse_owners_preserved=True,
        source=bind(Path(__file__)), registration=bind(rp), completed_utc=now())
    pf = pd/'partition.json'
    write(pf, partition)
    out = pd/'routing'
    out.mkdir()
    roles = {'train_2m': dict(coordinates=parent['roles']['train_2m'], rows=len(owner))}
    audits = {}
    for role in ('dev_queries', 'ref_heldout', 'proj_8m'):
        rb = np.load(parent['roles'][role]['path'], mmap_mode='r')
        ab = manifest['anchors'][role]['neighbors']
        assert bind(ab['path']) == ab
        anchors = np.load(ab['path'], mmap_mode='r')
        path = out/(role+'.npy')
        values = np.lib.format.open_memmap(path, mode='w+', dtype='<f4', shape=(len(rb), 2))
        labels = np.lib.format.open_memmap(out/(role+'.owners.npy'), mode='w+', dtype='<i4', shape=(len(rb),))
        changed, retained = 0, 0
        def route(rows):
            old = geo.route(rb[rows])[0]
            assert not old[:, 0].any()
            coarse = ancestor[old[:, 1]]
            aa = np.asarray(anchors[rows])
            baseline = choose(aa, owner, ancestor, coarse, hist, 0)
            np.testing.assert_array_equal(baseline, old[:, 1])
            new = choose(aa, owner, ancestor, coarse, hist, strength)
            np.testing.assert_array_equal(ancestor[new], coarse)
            return new, old[:, 1], int((owner[aa] == new[:, None]).sum())
        for first in range(0, len(rb), 4096):
            rows = np.arange(first, min(first+4096, len(rb)))
            new, old, count = route(rows)
            labels[rows], values[rows] = new, sentinel[new]
            changed += int((new != old).sum())
            retained += count
        labels.flush(); values.flush()
        witness = np.unique([0, len(rb)//2, len(rb)-1])
        for rows in [witness, witness[::-1], *[np.array([r]) for r in witness]]:
            np.testing.assert_array_equal(route(rows)[0], labels[rows])
        np.testing.assert_array_equal(geo.route(values)[0][:, 1], labels)
        roles[role] = dict(coordinates=bind(path), owners=bind(out/(role+'.owners.npy')), rows=len(rb), anchors=ab)
        audits[role] = dict(changed_child_owners=changed, changed_fraction=changed/len(rb),
            retained_source_anchor_fraction=retained/(15*len(rb)), original_coarse_owners_exact=True,
            baseline_constrained_majority_replayed_all_rows=True, single_and_permuted_requests_bitwise=True)
        print('DIFFUSION ROUTE', arm, role, audits[role], flush=True)
    cp = pd/'coarse-parent.json'
    write(cp, dict(status='complete', name=name+'-routing', partition=bind(pf), roles=roles,
        original_parent=parent['receipt'], training_only_router_fit=True, independent_requests=True,
        routing_audits=audits, original_coarse_owners_preserved=True, initial_child_owners_frozen_before_placement=True,
        coordinates_are_routing_sentinels_except_training=True,
        routing='Score each candidate child by15*direct_anchor_votes+strength*one-step_source-neighbor_votes. Strength1and4 correspond to50%and80% diffusion. Restrict candidates to direct anchor children inside the frozen original coarse owner. Nearest direct anchor breaks ties. Child-center sentinels encode routing only.',
        source=bind(Path(__file__)), preparation=bind(prep), registration=bind(rp), completed_utc=now()))
    folder = ROOT/'fits'/name
    folder.mkdir()
    write(folder/'fit.json', dict(status='complete', name=name, parent=bind(fp), partition=bind(pf),
        coordinates=fit['coordinates'], local=fit['local'], transforms=fit['transforms'], coarse_parent=bind(cp),
        engine='frozen_teacher_with_diffused_initial_child_routing', training_rows=2000000, dimension=2,
        optimizer_updates=0, training_coordinates_unchanged=True, training_geometry_unchanged=True,
        original_coarse_owners_preserved=True, initial_child_router=arm, routing_audits=audits,
        protected_roles_opened=False, selection_roles=['train_2m'], source=bind(Path(__file__)),
        registration=bind(rp), elapsed_seconds=time.monotonic()-start, completed_utc=now()))
    print('DIFFUSION MODEL READY', name, time.monotonic()-start, flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'prepare':
        prepare()
    else:
        run(sys.argv[1])
