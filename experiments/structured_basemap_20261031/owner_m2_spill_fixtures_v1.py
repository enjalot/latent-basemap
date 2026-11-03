"""Finite scalar/event checks for M2 overlap; engineering errors remain repairable."""
from pathlib import Path
import hashlib
import math
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import checked, read, write
from .m2_spill_geometry_v1 import center_norms, primary, scores, threshold
from .m2_spill_events_v1 import event
from .owner_m2_events_v1 import words


def ordered(values):
    total = 0.
    for value in values:
        total = total + value
    return total


def scalar_scores(h, books, norms, owner):
    first, second, residual = [], [], []
    for a in range(16):
        r1 = [float(h[j]) - float(books[0, a, j]) for j in range(16)]
        first.append(ordered(x * x for x in r1))
        rr = [[r1[j] - float(books[1, b, j]) for j in range(16)] for b in range(16)]
        second.append([ordered(x * x for x in r) for r in rr])
        residual.append(rr)
    original = residual[owner // 16][owner % 16]
    denominator = second[owner // 16][owner % 16]
    result = np.empty((3, 256), np.float64)
    for a in range(16):
        for b in range(16):
            terms = [0.]
            terms += [(first[a] - first[u]) / (2 * norms[0, a, u])
                      for u in range(16) if norms[0, a, u] > 0]
            terms += [(second[a][b] - second[a][v]) / (2 * norms[1, b, v])
                      for v in range(16) if norms[1, b, v] > 0]
            dot = ordered(original[j] * residual[a][b][j] for j in range(16))
            penalty = 0. if denominator == 0 else (dot * dot) / denominator
            result[:, 16 * a + b] = [max(terms), second[a][b] + penalty, second[a][b]]
    return result


def scalar_words(counter):
    c0, c1, c2, c3 = map(int, counter)
    k0, k1 = 42, 0
    mask = 2**32 - 1
    for _ in range(10):
        a, b = c0 * 0xD2511F53, c2 * 0xCD9E8D57
        c0, c1, c2, c3 = ((b >> 32) ^ c1 ^ k0) & mask, b & mask, ((a >> 32) ^ c3 ^ k1) & mask, a & mask
        k0, k1 = (k0 + 0x9E3779B9) & mask, (k1 + 0xBB67AE85) & mask
    return c0, c1, c2, c3


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    (out / 'retained').mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    guard = threadpool_limits(1)
    try:
        prepared = read(spec['preparation_result'])['result']
        source = read(checked(prepared['source']))['result']
        def array(binding): return np.load(checked(binding), allow_pickle=False)
        books = array(prepared['books'])
        norms = array(prepared['center_norms'])
        cases = 0
        for role in ('train', 'calibration'):
            h = array(prepared['normalized'][role]['h'])[:8]
            owner, gamma = primary(h, books, norms)
            for row in range(len(h)):
                if not np.array_equal(scores(h[row], books, norms, owner[row]),
                                      scalar_scores(h[row], books, norms, int(owner[row]))):
                    raise AssertionError('Compiled auxiliary scores differ from ordered Python scalar reference')
                cases += 1
        toy = np.zeros((2, 16, 16), np.float32)
        for c in range(1, 16): toy[0, c, c - 1] = 2.
        hh = np.zeros((4, 16), np.float32)
        hh[1, 0] = 1.
        hh[2, 0] = np.nextafter(np.float32(1), np.float32(0))
        hh[3, 0] = np.nextafter(np.float32(1), np.float32(2))
        nn = center_norms(toy)
        owner, gamma = primary(hh, toy, nn)
        if owner.tolist() != [0, 0, 0, 16] or gamma[1] != 0:
            raise AssertionError('Zero/duplicate-center/near-tie primary law changed')
        for row in range(len(hh)):
            if not np.array_equal(scores(hh[row], toy, nn, owner[row]), scalar_scores(hh[row], toy, nn, int(owner[row]))):
                raise AssertionError('Synthetic facet/residual scalar arithmetic differs')
        empty_owner, empty_gamma = primary(hh[:1], np.zeros_like(toy), np.zeros_like(nn))
        if empty_owner[0] != 0 or not np.isposinf(empty_gamma[0]):
            raise AssertionError('No-distinct-competitor sentinel changed')
        if threshold(np.zeros(8))['enabled'] or threshold(np.full(8, np.inf))['enabled']:
            raise AssertionError('Threshold split a complete margin block')
        if threshold(np.arange(8, dtype=np.float64))['tau'] != 1.:
            raise AssertionError('Largest complete permitted margin block differs')
        counters = [(0, 0, 0, 0), (1, 1023, 10, 0), (2**31, 7, 2, 1), (65535, 1023, 1, 9999)]
        for counter in counters:
            if tuple(map(int, words(*counter))) != scalar_words(counter):
                raise AssertionError('Philox differs from independent integer scalar reference')
        a, b = (array(source['graph'][k]) for k in ('a', 'b'))
        stream = {}
        for arm, table in prepared['tables'].items():
            arrays = {key: array(value) for key, value in table['arrays'].items()}
            member = arrays['membership']
            stream[arm] = {}
            for update in (0, 1, 65535, 2**31):
                packed = event(update, a, b, *(arrays[k] for k in
                    ('edge_index', 'view', 'cdf', 'membership', 'postings', 'offsets', 'inverse')))
                left, right, view, edges, selected, attempts = packed
                if np.any(left == right): raise AssertionError('Self pair in event')
                for rows in (left, right):
                    if not np.all((member[rows, 0] == view) | (member[rows, 1] == view)):
                        raise AssertionError('Event endpoint outside sampled view')
                if not np.array_equal(np.minimum(left[:1024], right[:1024]), a[edges]) or not np.array_equal(np.maximum(left[:1024], right[:1024]), b[edges]):
                    raise AssertionError('Positive occurrence does not match original edge')
                for slot in range(16):
                    ww = scalar_words((update, slot, 0, 0))
                    uniform = (((ww[0] << 32) | ww[1]) >> 11) / 2**53
                    value = min(uniform * arrays['cdf'][-1], np.nextafter(arrays['cdf'][-1], 0.))
                    expected = np.searchsorted(arrays['cdf'], value, side='right')
                    if selected[slot] != expected:
                        raise AssertionError('CDF selection differs from scalar variate')
                digest = hashlib.sha256(left.tobytes() + right.tobytes() + view.tobytes()).hexdigest()
                replay = event(update, a, b, *(arrays[k] for k in
                    ('edge_index', 'view', 'cdf', 'membership', 'postings', 'offsets', 'inverse')))
                if any(not np.array_equal(x, y) for x, y in zip(packed, replay)):
                    raise AssertionError('Counter replay changed exact event')
                stream[arm][str(update)] = dict(sha256=digest, negative_attempts=int(attempts))
        write(out / 'result.json', dict(status='complete', result=dict(scientific=spec['scientific'],
            scalar_real_cases=cases, synthetic_cases=5, threshold_checks=3,
            philox_scalar_counters=counters, event_stream_digests=stream,
            scope='Finite arithmetic/event validity only, no head fit/quality or universal-input certificate. Engineering mismatch is repairable, not family rejection.'),
            elapsed_seconds=time.monotonic() - start))
    except BaseException as exc:
        write(out / 'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(),
            scientific_rejection=False, elapsed_seconds=time.monotonic() - start))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
