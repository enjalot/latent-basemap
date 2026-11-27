"""Matched source owners extruded into 3D, with reviewed current N3 parents."""
from .common import *
from .public_source import Source
from experiments.openalex_windows_20261024.scale_geometry import Rectangles
from experiments.openalex_windows_20261024.scale_atlas import vote_owner
from experiments.openalex_windows_20261024.train import pack
import copy
import numpy as np
import sys
import time


def parent_record(m):
    source = Source('openalex-denseon')
    if m == 2000000:
        fp = RANK/'correction/oa-2000000-N3-common-v3/fit_receipt.json'
        review = RANK/'reports/oa-2000000-N3-common-v3-review.json'
    else:
        assert m == 4000000
        fp = ROOT/'benchmarks/openalex-denseon/4m/N3/fit_receipt.json'
        review = fp.with_name('review.json')
    fit, checked = read(fp), read(review)
    assert fit['status'] == 'complete' and checked['status'] == 'passed'
    assert not checked['failures'] and checked['fit_receipt'] == bind(fp)
    assert sha(fit['model_path']) == fit['model_sha256']
    roles = {}
    extension = None
    train = f'train_{m//1000000}m'
    for role, alias in [(train, 'train'), ('dev_queries', 'dev_queries'),
                        ('ref_heldout', 'ref_heldout'), ('proj_8m', 'projection')]:
        if m == 2000000 and role == 'proj_8m':
            ep = PRIOR/'fits/openalex-denseon-2000000-N3-s42-parent/fit_receipt.json'
            extended = read(ep)
            assert extended['status'] == 'complete' and extended['parent_training_reused']
            assert extended['new_fit_seconds'] == 0
            assert extended['model_sha256'] == fit['model_sha256']
            assert sha(extended['model_path']) == fit['model_sha256']
            rec = extended['inference_roles'][role]
            ids_binding = rec['stable_ids_prefix_of']
            assert bind(ids_binding['path']) == ids_binding
            ids = np.load(ids_binding['path'], mmap_mode='r')
            extension = bind(ep)
        else:
            rec = fit['inference_roles'][alias]
            assert sha(rec['ids_path']) == rec['ids_sha256']
            ids = np.load(rec['ids_path'], mmap_mode='r')
        current_ids = source.arrays(role)[1]
        np.testing.assert_array_equal(ids, current_ids)
        binding = rec['coordinates']
        assert sha(binding['path']) == binding['sha256']
        assert np.load(binding['path'], mmap_mode='r').shape == (len(current_ids), 3)
        roles[role] = bind(binding['path'])
    source.close()
    return dict(receipt=bind(fp), review=bind(review), projection_extension=extension,
                roles=roles, model_sha256=fit['model_sha256'],
                updates=fit['realized_positive_lr_updates'], binding=fit['binding'])


def run(m):
    start = time.monotonic()
    m = int(m)
    rp = ROOT/'registrations/support-voxels-v1.json'
    reg = read(rp)
    assert [m, 512] in reg['conditions']
    qp = ROOT/'reports/support-voxel-qualification-v1.json'
    qualification = read(qp)
    assert qualification['status'] == 'passed'
    parent = parent_record(m)
    oldpf = ROOT/'partitions'/f'support{m//1000000}m-N2-metis512-s42/partition.json'
    original = read(oldpf)
    assert original['training_rows'] == m and original['dimension'] == 2
    for key in ['owner', 'lower', 'upper']:
        assert bind(original[key]['path']) == original[key]
    p = copy.deepcopy(original)
    name = f'support{m//1000000}m-N3-metis512extruded-s42'
    out = ROOT/'partitions'/name
    out.mkdir()
    lo2, hi2 = np.load(original['lower']['path']), np.load(original['upper']['path'])
    height = float(np.median(np.sqrt(np.prod(hi2-lo2, axis=1))))
    lo = np.column_stack((lo2, np.full(len(lo2), -height/2)))
    hi = np.column_stack((hi2, np.full(len(lo2), height/2)))
    np.save(out/'lower.f64.npy', lo)
    np.save(out/'upper.f64.npy', hi)
    p.update(name=name, dimension=3, parent=parent['receipt'],
             lower=bind(out/'lower.f64.npy'), upper=bind(out/'upper.f64.npy'),
             same_source_owners_as=bind(oldpf), registration=bind(rp),
             qualification=bind(qp), source=bind(Path(__file__)), completed_utc=now())
    for node in p['geometry']['nodes']:
        node['lo'].append(-height/2)
        node['hi'].append(height/2)
    p['geometry'].update(cell_type='Rectangular voxels with matched XY ownership and shared Z extent.',
                         extrusion_height=height)
    write(out/'partition.json', p)
    owner = np.load(p['owner']['path'])
    np.testing.assert_allclose(np.prod(hi-lo, axis=1)/np.prod(hi-lo, axis=1).sum(),
                               np.bincount(owner)/len(owner), atol=1e-13, rtol=1e-13)
    oldgp = ROOT/'data/local-graphs'/original['name']/'complete.json'
    graph = read(oldgp)
    assert graph['status'] == 'complete' and graph['partition'] == bind(oldpf)
    gp = ROOT/'data/local-graphs'/name/'complete.json'
    write(gp, {**graph, 'partition': bind(out/'partition.json'), 'reused_from': bind(oldgp),
               'owner_identity_equal': True, 'source': bind(Path(__file__)), 'completed_utc': now()})
    train = f'train_{m//1000000}m'
    coarse, transforms = pack(np.load(parent['roles'][train]['path']), p, owner)
    coarse = coarse.astype(np.float32)
    geo = Rectangles(p)
    routed = geo.route(coarse)[0]
    np.testing.assert_array_equal(routed[:, 1], owner)
    assert not routed[:, 0].any()
    cp = out/'coarse'
    cp.mkdir()
    np.save(cp/(train+'.npy'), coarse)
    write(out/'coarse-training.json', dict(status='complete', partition=bind(out/'partition.json'),
        corrected_parent=parent['receipt'], coordinates=bind(cp/(train+'.npy')), transforms=transforms,
        source=bind(Path(__file__)), completed_utc=now()))
    scale = np.array([t['scale'] for t in transforms])
    lc = np.array([t['local_center'] for t in transforms])
    wc = np.array([t['world_center'] for t in transforms])
    roles = {train: dict(coordinates=bind(cp/(train+'.npy')), rows=m)}
    audits = {}
    old_coarse = read(oldpf.parent/'coarse-parent.json')
    for role in ['dev_queries', 'ref_heldout', 'proj_8m']:
        ap = (ROOT/'anchors-4m' if m == 4000000 else PRIOR/'anchors-2m')/'openalex-denseon'/f'{role}.json'
        ar = read(ap)
        assert ar['status'] == 'complete' and ar['source_anchor_training_rows'] == m
        ab = ar['neighbors']
        assert bind(ab['path']) == ab
        anchors = np.load(ab['path'], mmap_mode='r')
        base = np.load(parent['roles'][role]['path'], mmap_mode='r')
        assert len(base) == len(anchors)
        values = np.lib.format.open_memmap(cp/(role+'.npy'), mode='w+', dtype='<f4', shape=base.shape)
        labels = np.lib.format.open_memmap(cp/(role+'.owners.npy'), mode='w+', dtype='<i4', shape=(len(base),))
        retained = 0
        for first in range(0, len(base), 16384):
            sl = slice(first, min(first+16384, len(base)))
            ao = owner[anchors[sl]]
            label = vote_owner(ao)
            np.testing.assert_array_equal(vote_owner(ao[::-1]), label[::-1])
            mapped = wc[label]+(np.asarray(base[sl], np.float64)-lc[label])*scale[label, None]
            mapped = np.clip(mapped, lo[label]+.01*(hi[label]-lo[label]),
                             hi[label]-.01*(hi[label]-lo[label])).astype(np.float32)
            routed = geo.route(mapped)[0]
            np.testing.assert_array_equal(routed[:, 1], label)
            assert not routed[:, 0].any()
            values[sl], labels[sl] = mapped, label
            retained += int((ao == label[:, None]).sum())
        values.flush()
        labels.flush()
        np.testing.assert_array_equal(labels, np.load(old_coarse['roles'][role]['owners']['path']))
        roles[role] = dict(coordinates=bind(cp/(role+'.npy')), owners=bind(cp/(role+'.owners.npy')),
                           rows=len(base), anchors=ab)
        audits[role] = dict(retained_training_anchor_fraction=retained/(15*len(base)),
                            independent_voting=True, owner_identity_equal_to_2d=True, route_replay_exact=True)
    write(out/'coarse-parent.json', dict(status='complete', partition=bind(out/'partition.json'),
        corrected_parent=parent['receipt'], roles=roles, transforms=transforms, routing_audits=audits,
        training_only_owner_fit=True, independent_query_owner_votes=True, protected_roles_opened=False,
        source=bind(Path(__file__)), registration=bind(rp), elapsed_seconds=time.monotonic()-start,
        completed_utc=now()))
    write(ROOT/'data/support-voxels'/str(m)/'complete.json', dict(status='complete',
        parent=parent, partition=bind(out/'partition.json'), coarse_parent=bind(out/'coarse-parent.json'),
        local_graph=bind(gp), matched_2d_owners=True, source=bind(Path(__file__)), completed_utc=now()))
    print('SUPPORT VOXELS READY', m, time.monotonic()-start, flush=True)


if __name__ == '__main__':
    run(*sys.argv[1:])
