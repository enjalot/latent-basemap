"""Reuse a deterministic fit only after all numerical inputs match exactly."""
from .common import *
import numpy as np
import sys


def run(source_partition, target_partition, engine='tsne15_heavy', seed='42'):
    source_name = f'{source_partition}-{engine}-s{seed}'
    target_name = f'{target_partition}-{engine}-s{seed}'
    sf = ROOT/'fits'/source_name/'fit.json'
    fit = read(sf)
    pp = ROOT/'partitions'/target_partition/'partition.json'
    a, b = read(fit['partition']['path']), read(pp)
    assert fit['status'] == 'complete' and fit['engine'] == engine and fit['seed'] == int(seed)
    assert a['parent'] == b['parent'] and a['dimension'] == b['dimension']
    assert a['method'] == b['method'] and a['geometry']['nodes'] == b['geometry']['nodes']
    for key in ('owner', 'lower', 'upper'):
        assert bind(a[key]['path']) == a[key] and bind(b[key]['path']) == b[key]
        np.testing.assert_array_equal(np.load(a[key]['path']), np.load(b[key]['path']))
    ga = read(fit['local_graph']['path'])
    gp = ROOT/'data/local-graphs'/target_partition/'complete.json'
    gb = read(gp)
    assert ga['status'] == gb['status'] == 'complete' and len(ga['files']) == len(gb['files'])
    for ra, rb in zip(ga['files'], gb['files']):
        xa, xb = np.load(ra['path']), np.load(rb['path'])
        assert xa.files == xb.files
        for key in xa.files:
            np.testing.assert_array_equal(xa[key], xb[key])
    from .train import pack
    world, transforms = pack(np.load(fit['local']['path']), b, np.load(b['owner']['path']))
    np.testing.assert_array_equal(world, np.load(fit['coordinates']['path']))
    assert transforms == fit['transforms']
    output = ROOT/'fits'/target_name/'fit.json'
    assert not output.exists()
    write(output, {**fit, 'name': target_name, 'partition': bind(pp), 'local_graph': bind(gp),
        'execution_kind': 'exact_input_duplicate_reuse', 'reused_fit': bind(sf),
        'independent_replicate': False, 'worker_seconds': 0, 'elapsed_seconds': 0,
        'reuse_checks': 'Owner IDs, bounds, geometry nodes, source vectors, initialization parent, all exact local graph arrays, packed coordinates and transforms match',
        'source': bind(Path(__file__)), 'registration': bind(ROOT/'registrations/round8-identical-input-reuse-v1.json'),
        'completed_utc': now()})
    print('EXACT DUPLICATE REUSED', target_name, flush=True)


if __name__ == '__main__':
    run(*sys.argv[1:])
