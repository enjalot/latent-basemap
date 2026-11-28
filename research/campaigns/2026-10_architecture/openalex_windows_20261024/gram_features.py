"""Canonical request-independent source stencils for local reconstruction."""
from .common import *
from .prepare import setup
import numpy as np
import sys
import time

WIDTH = 256
TRI = np.tril_indices(15)


def gram(torch, query, anchors):
    """A fixed CUDA shape prevents batch-size-dependent dot-product kernels."""
    assert len(query) <= WIDTH and anchors.shape == (len(query), 15, 768)
    z = np.zeros((WIDTH, 15, 768), np.float32)
    z[:len(query)] = anchors-query[:, None, :]
    with torch.inference_mode():
        tz = torch.from_numpy(z).cuda()
        value = torch.bmm(tz, tz.transpose(1, 2)).cpu().numpy()[:len(query)]
    return value[:, TRI[0], TRI[1]]


def qualify():
    torch = setup()
    rng = np.random.default_rng(20261024)
    x = rng.normal(size=(9, 15, 768)).astype(np.float32)
    q = rng.normal(size=(9, 768)).astype(np.float32)
    x /= np.linalg.norm(x, axis=2, keepdims=True)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    x[0] = q[0]
    a = gram(torch, q, x)
    np.testing.assert_array_equal(gram(torch, q[::-1].copy(), x[::-1].copy()), a[::-1])
    for i in range(len(q)):
        np.testing.assert_array_equal(gram(torch, q[i:i+1], x[i:i+1])[0], a[i])
    z = (x-q[:, None, :]).astype(np.float64)
    expected = np.einsum('bid,bjd->bij', z, z)
    error = float(np.max(abs(a-expected[:, TRI[0], TRI[1]])))
    assert error < 2e-6
    from .weighted_place import qualify_weights
    detail = qualify_weights()
    out = ROOT/'reports/round9-qualification-v1.json'
    assert not out.exists()
    write(out, dict(status='passed', fixed_cuda_shape=[WIDTH, 15, 768],
        requests_bitwise_independent=True, fp64_gram_max_error=error, weight_fixtures=detail,
        source=bind(Path(__file__)), weight_source=bind(Path(__file__).with_name('weighted_place.py')),
        registration=bind(ROOT/'registrations/round9-v1.json'), completed_utc=now()))


def run(role, first='0', count='4096'):
    torch = setup()
    start = time.monotonic()
    first, count = int(first), int(count)
    regp = ROOT/'registrations/round9-v1.json'
    assert read(ROOT/'reports/round9-qualification-v1.json')['status'] == 'passed'
    assert role in ('dev_queries', 'ref_heldout', 'proj_8m') and count <= 1000000
    manifest = read(ROOT/'data/scale2m/manifest.json')
    gather = read(manifest['gather_receipt']['path'])
    from experiments.benchmark_20261019.parametric_fit import NormalizedRole
    from experiments.tile_zoom_round2_20261022.sources import Source
    x = NormalizedRole({}, dict(vectors=gather['output']['path'], rows=2000000))
    source = Source('openalex-denseon')
    probes = np.linspace(0, 1999999, 128, dtype=np.int64)
    np.testing.assert_array_equal(x[probes], source.vectors('train_2m', probes, normalize=True))
    binding = manifest['anchors'][role]['neighbors']
    assert bind(binding['path']) == binding
    anchors = np.load(binding['path'], mmap_mode='r')
    source_rows, ids, _, idp = source.arrays(role)
    assert first+count <= len(anchors)
    order = np.argsort(source_rows[first:first+count], kind='stable')+first
    out = ROOT/'data/anchor-features'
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
        source_training_gather=manifest['gather_receipt'], role_manifest=manifest['role_manifest'],
        stable_ids_prefix_of=bind(idp), independent_requests_bitwise=True, witness_role_indices=witness.tolist(),
        arithmetic='FP32 centered normalized source vectors and CUDA batched Gram; fixed batch256 with padding, TF32 off',
        elapsed_seconds=time.monotonic()-start, registration=bind(regp), source=bind(Path(__file__)),
        protected_roles_opened=False, completed_utc=now()))
    source.close()
    print('SOURCE GRAMS READY', role, first, count, time.monotonic()-start, flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'qualify':
        qualify()
    else:
        run(*sys.argv[1:])
