"""Frozen-owner Gaussian and source-stencil barycentric insertion."""
from .common import *
from .scale_place_v2 import context, pair_sum
import numpy as np
import sys
import time

TRI = np.tril_indices(15)


def gaussian(distances, mask, perplexity):
    d = np.asarray(distances, np.float64)
    active = mask.any(axis=1)
    d = np.where(mask, d, np.inf)
    minimum = np.min(d, axis=1)
    d = np.where(mask, d-np.where(active, minimum, 0)[:, None], 0)
    target = np.log(np.maximum(1, np.minimum(mask.sum(axis=1), perplexity)))
    def at(beta):
        w = np.exp(-beta[:, None]*d)*mask
        total = pair_sum(w).clip(1e-300)
        p = w/total[:, None]
        entropy = np.log(total)+beta*pair_sum(p*d)
        return p, entropy
    hi = np.ones(len(mask), np.float64)
    for _ in range(40):
        _, h = at(hi)
        hi = np.where(h > target, hi*2, hi)
    lo = np.zeros_like(hi)
    for _ in range(48):
        mid = (lo+hi)*.5
        _, h = at(mid)
        lo = np.where(h > target, mid, lo)
        hi = np.where(h > target, hi, mid)
    return at((lo+hi)*.5)[0]


def reconstruction(packed, mask, ridge, positive):
    n = len(mask)
    c = np.zeros((n, 15, 15), np.float64)
    c[:, TRI[0], TRI[1]] = packed
    c[:, TRI[1], TRI[0]] = packed
    c *= mask[:, :, None]*mask[:, None, :]
    diagonal = np.arange(15)
    trace = pair_sum(c[:, diagonal, diagonal])
    lam = np.maximum(1e-8, ridge*trace/np.maximum(1, mask.sum(axis=1)))
    c[:, diagonal, diagonal] += np.where(mask, lam[:, None], 1)
    u = np.linalg.solve(c, mask.astype(np.float64)[..., None])[..., 0]
    denominator = pair_sum(u)
    active = mask.any(axis=1)
    assert (denominator[active] > 0).all() and np.isfinite(u).all()
    w = u/np.where(active, denominator, 1)[:, None]
    if positive:
        # This is a clipped reconstruction heuristic, not a constrained-QP solve.
        w = np.maximum(w, 0)
        w /= np.maximum(pair_sum(w), 1e-300)[:, None]
    assert not np.any(w[~mask])
    np.testing.assert_allclose(pair_sum(w)[active], 1, rtol=0, atol=2e-13)
    return w


def qualify_weights():
    rng = np.random.default_rng(20261024)
    z = rng.normal(size=(21, 15, 9))
    z[0] = 0
    c = np.einsum('bid,bjd->bij', z, z)
    packed = c[:, TRI[0], TRI[1]]
    mask = rng.random((21, 15)) > .25
    mask[0] = False
    mask[1] = False
    mask[1, 4] = True
    for ridge in (.001, .1):
        for pos in (False, True):
            a = reconstruction(packed, mask, ridge, pos)
            np.testing.assert_array_equal(reconstruction(packed[::-1], mask[::-1], ridge, pos), a[::-1])
            for i in range(len(mask)):
                np.testing.assert_array_equal(reconstruction(packed[i:i+1], mask[i:i+1], ridge, pos)[0], a[i])
            assert a[1, 4] == 1 and not a[0].any()
            if not pos:
                for row in range(1, len(mask)):
                    use = np.flatnonzero(mask[row])
                    cc = c[row][np.ix_(use, use)].copy()
                    lam = max(1e-8, ridge*np.trace(cc)/len(use))
                    cc += np.eye(len(use))*lam
                    u = np.linalg.solve(cc, np.ones(len(use)))
                    np.testing.assert_allclose(a[row, use], u/u.sum(), rtol=0, atol=2e-11)
                    uniform = np.full(len(use), 1/len(use))
                    assert a[row, use]@cc@a[row, use] <= uniform@cc@uniform+1e-10
    distances = rng.uniform(0, 1, size=(21, 15))
    for perplexity in (5, 10):
        a = gaussian(distances, mask, perplexity)
        np.testing.assert_array_equal(gaussian(distances[::-1], mask[::-1], perplexity), a[::-1])
        for i in range(len(mask)):
            np.testing.assert_array_equal(gaussian(distances[i:i+1], mask[i:i+1], perplexity)[0], a[i])
        entropy = -pair_sum(a*np.log(np.maximum(a, 1e-300)))
        target = np.log(np.maximum(1, np.minimum(mask.sum(axis=1), perplexity)))
        np.testing.assert_allclose(entropy, target, rtol=0, atol=1e-10)
    equal = gaussian(np.ones((1, 15)), np.ones((1, 15), bool), 5)
    np.testing.assert_array_equal(equal, np.full((1, 15), 1/15))
    return dict(synthetic_stencils=21, zero_and_single_anchor_passed=True,
        independent_requests_bitwise=True, reduced_scalar_system_agrees=True,
        regularized_reconstruction_no_worse_than_uniform=True, gaussian_entropy_and_equal_ties_passed=True)


def run(name, method, role, first='0', count='4096'):
    start = time.monotonic()
    first, count = int(first), int(count)
    regp = ROOT/'registrations/round9-v1.json'
    reg = read(regp)
    assert method in reg['methods']
    assert read(ROOT/'reports/round9-qualification-v1.json')['status'] == 'passed'
    manifest, fp, fit, p, geo, parent, base, tc, owner = context(name)
    rb = np.load(parent['roles'][role]['path'], mmap_mode='r')
    ab = manifest['anchors'][role]['neighbors']
    assert bind(ab['path']) == ab
    anchors = np.load(ab['path'], mmap_mode='r')
    assert role in ('dev_queries', 'ref_heldout', 'proj_8m') and first+count <= len(rb)
    suffix = 'distances.f32' if method.startswith('gauss') else 'gram120.f32'
    feature_path = ROOT/'data/anchor-features'/f'{role}.{first:08d}-{count}.{suffix}.json'
    feature = read(feature_path)
    assert feature['anchors'] == ab and feature['independent_requests_bitwise']
    fb = feature['distances' if method.startswith('gauss') else 'gram']
    assert bind(fb['path']) == fb
    values = np.load(fb['path'], mmap_mode='r')
    out = ROOT/'placements'/name/method
    out.mkdir(parents=True, exist_ok=True)
    path = out/f'{role}.{first:08d}-{count}.npy'
    assert not path.exists()
    output = np.lib.format.open_memmap(path, mode='w+', dtype='<f4', shape=(count, p['dimension']))
    def insert(relative):
        rows = first+relative
        qo, lo, hi = geo.route(rb[rows])
        aa = anchors[rows]
        mask = np.all(owner[aa] == qo[:, None, :], axis=2)
        if method.startswith('gauss'):
            w = gaussian(values[relative], mask, int(method[5:]))
        else:
            _, strength, kind = method.split('_')
            w = reconstruction(values[relative], mask, float(strength), kind == 'positive')
        raw = pair_sum(np.asarray(tc[aa], np.float64)*w[:, :, None])
        active = mask.any(axis=1)
        raw = np.where(active[:, None], raw, rb[rows])
        clipped = np.any((raw < lo) | (raw > hi), axis=1)
        result = np.clip(raw, lo, hi).astype(np.float32)
        return result, dict(fallback=int((~active).sum()), clipped=int(clipped.sum()),
                           negative_weight_rows=int((w < 0).any(axis=1).sum()), coverage=float(mask.mean()))
    totals = dict(fallback=0, clipped=0, negative_weight_rows=0, coverage=0.)
    for i in range(0, count, 2048):
        take = np.arange(i, min(i+2048, count))
        result, detail = insert(take)
        output[take] = result
        for key in totals:
            totals[key] += detail[key]*(len(take) if key == 'coverage' else 1)
        if i % 262144 == 0:
            print('WEIGHTED INSERT', name, method, role, first+i, first+count, flush=True)
    output.flush()
    witness = np.unique([0, count//2, count-1])
    np.testing.assert_array_equal(insert(witness)[0], output[witness])
    np.testing.assert_array_equal(insert(witness[::-1])[0], output[witness[::-1]])
    for row in witness:
        np.testing.assert_array_equal(insert(np.array([row]))[0][0], output[row])
    audit = geo.audit(rb[first:first+count], output)
    assert audit['finite'] and audit['ownership_violations'] == audit['outside_original_bounds'] == 0
    np.testing.assert_array_equal(np.load(path, mmap_mode='r'), output)
    write(path.with_suffix('.json'), dict(status='complete', fit=bind(fp), partition=fit['partition'],
        role=role, first=first, rows=count, method=method, coordinates=bind(path), parent_coordinates=parent['roles'][role],
        anchors=ab, source_features=bind(feature_path), containment=audit,
        bitwise_independent_requests=True, independent_request_witnesses=witness.tolist(),
        identity_fallback_rows=totals['fallback'], clipped_rows=totals['clipped'],
        negative_weight_rows=totals['negative_weight_rows'], retained_source_anchor_fraction=totals['coverage']/count,
        training_only_support=True, query_interactions=False, source=bind(Path(__file__)), registration=bind(regp),
        elapsed_seconds=time.monotonic()-start, completed_utc=now()))
    print('WEIGHTED INSERT COMPLETE', name, method, role, time.monotonic()-start, flush=True)


if __name__ == '__main__':
    run(*sys.argv[1:])
