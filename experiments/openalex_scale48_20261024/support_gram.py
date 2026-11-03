"""Canonical request-independent source stencils for local reconstruction."""
from .common import *
from experiments.openalex_windows_20261024.prepare import setup
import numpy as np
import sys
import time

from experiments.openalex_windows_20261024.gram_features import gram, WIDTH, TRI


def run(role, first='0', count='4096'):
    torch = setup()
    start = time.monotonic()
    first, count = int(first), int(count)
    regp = ROOT/'registrations/support-insertion-v1.json'
    assert read(regp)['status'] == 'registered'
    assert read(WINDOW/'reports/round9-qualification-v1.json')['status'] == 'passed'
    assert role in ('dev_queries', 'ref_heldout', 'proj_8m') and count <= 1000000
    manifest = read(ROOT/'data/support-atlas/manifest.json')
    gb=manifest['graphs']['4000000']['gather_receipt']
    assert bind(gb['path'])==gb
    gather = read(gb['path'])
    from experiments.benchmark_20261019.parametric_fit import NormalizedRole
    from .public_source import Source
    x = NormalizedRole({}, dict(vectors=gather['output']['path'], rows=4000000))
    source = Source('openalex-denseon')
    probes = np.linspace(0, 3999999, 128, dtype=np.int64)
    np.testing.assert_array_equal(x[probes], source.vectors('train_4m', probes, normalize=True))
    ar=read(ROOT/'anchors-4m/openalex-denseon'/f'{role}.json')
    assert ar['status']=='complete' and ar['source_anchor_training_rows']==4000000
    binding = ar['neighbors']
    assert bind(binding['path']) == binding
    anchors = np.load(binding['path'], mmap_mode='r')
    source_rows, ids, _, idp = source.arrays(role)
    assert first+count <= len(anchors)
    order = np.argsort(source_rows[first:first+count], kind='stable')+first
    out = ROOT/'data/anchor-features-4m'
    out.mkdir(parents=True,exist_ok=True)
    path = out/f'{role}.{first:08d}-{count}.gram120.f32.npy'
    assert not path.exists()
    values = np.lib.format.open_memmap(path, mode='w+', dtype='<f4', shape=(count, len(TRI[0])))
    def evaluate(rows):
        q = source.vectors(role, rows, normalize=True)
        xx = x[np.asarray(anchors[rows], np.int64).ravel()].reshape(len(rows), 15, 768)
        return gram(torch, q, xx)
    for i in range(0, count, WIDTH):
        rows = order[i:i+WIDTH]
        values[rows-first] = evaluate(rows)
        if i % 262144 == 0:
            print('SOURCE GRAMS', role, first+i, first+count, flush=True)
    values.flush()
    witness = np.unique([first, first+count//2, first+count-1])
    a = evaluate(witness)
    np.testing.assert_array_equal(a, values[witness-first])
    np.testing.assert_array_equal(evaluate(witness[::-1]), a[::-1])
    for i, row in enumerate(witness):
        np.testing.assert_array_equal(evaluate(np.array([row]))[0], a[i])
    np.testing.assert_array_equal(np.load(path, mmap_mode='r'), values)
    write(path.with_suffix('.json'), dict(status='complete', role=role, first=first, rows=count,
        gram=bind(path), packed_triangle='numpy.tril_indices(15), diagonal included', anchors=binding,
        source_training_gather=gb, role_manifest=source.record['role_manifest'],
        stable_ids_prefix_of=bind(idp), independent_requests_bitwise=True, witness_role_indices=witness.tolist(),
        arithmetic='FP32 centered normalized source vectors and CUDA batched Gram; fixed batch256 with padding, TF32 off',
        core=bind(REPO/'experiments/openalex_windows_20261024/gram_features.py'), qualification=bind(WINDOW/'reports/round9-qualification-v1.json'),
        elapsed_seconds=time.monotonic()-start, registration=bind(regp), source=bind(Path(__file__)),
        protected_roles_opened=False, completed_utc=now()))
    source.close()
    print('SOURCE GRAMS READY', role, first, count, time.monotonic()-start, flush=True)


if __name__ == '__main__':
    run(*sys.argv[1:])
