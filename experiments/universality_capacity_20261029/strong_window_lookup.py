"""H28: static coordinate lookup in the dense-support persistent windows."""
from .common import *
from . import window_spatial_lookup as kernel
import numpy as np
import scipy
import resource
import sys
import time

REG = ROOT/'registrations/hierarchy-strong-window-lookup-v1.json'
QUAL = ROOT/'reports/hierarchy-strong-window-lookup-qualification-v1.json'
ENROLLED = ROOT/'audits/hierarchy-strong-window-lookup-enrollment-v1.json'
EXPERIMENT = 'UC-B2-H28-strong-window-lookup-v1'
CELLS = (('coarse16', 1000000, 16), ('fine64', 1000000, 64), ('fine64', 4000000, 64))
BUDGETS = (15, 250, 2000)
BATCHES = (1, 32, 256, 1024)


def directory(ds):
    return ROOT/'hierarchy'/ds/'strong-window-lookup-v1'


def registry():
    r = read(REG)
    for b in r['sources']:
        checked(b)
    return r


def array_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def qualify():
    start = time.monotonic()
    registry()
    rng = np.random.default_rng(301028)
    cases = []
    for windows in (16, 64):
        n = windows*128
        owner = np.arange(n) % windows
        qo = np.arange(windows*2) % windows
        for kind in ('random', 'duplicates', 'all_tied', 'near_ulp'):
            z = rng.normal(size=(n, 3))
            q = rng.normal(size=(windows*2, 3))
            if kind == 'duplicates':
                z[:windows*32] = 0
                q[:windows] = 0
            if kind == 'all_tied':
                z[:] = 0
                q[:] = 0
            if kind == 'near_ulp':
                z[:] = 0
                z[:, 0] = 1.
                z[::2, 0] = np.nextafter(1., 2.)
                z[::3, 0] = np.nextafter(1., 0.)
                q[:] = 0
            ids = rng.permutation(n).astype(np.int64)*17+109
            before = [array_sha(x) for x in (z, ids, owner)]
            index = kernel.WindowIndex(z, ids, owner)
            for k in (1, 15, 64):
                got, counts = index.lookup(q, qo, k)
                assert np.array_equal(got, kernel.dense(index, q, qo, k))
                ix = np.r_[len(q)-1:-1:-1, 0, 7, 7]
                reordered, _ = index.lookup(q[ix], qo[ix], k)
                singleton, _ = index.lookup(q[:1], qo[:1], k)
                assert np.array_equal(reordered, got[ix]) and np.array_equal(singleton, got[:1])
                cases.append(dict(windows=windows, kind=kind, dimensions=3, k=k,
                    queries=len(q), full_dense_exact=True, request_order_exact=True,
                    maximum_cutoff_candidates=int(counts.max())))
            assert before == [array_sha(x) for x in (z, ids, owner)]
    immutable(QUAL, dict(status='passed', registration=bind(REG), cases=cases,
        scipy_version=scipy.__version__, numpy_version=np.__version__,
        contract='Assigned-window Euclidean coordinate neighbors with explicit FP64 distances and stable-ID cutoff ties. Query IDs disjoint from reference IDs; no self-exclusion contract.',
        limits='Bounded numerical fixtures, not proof for arbitrary coordinates. Every real cell additionally checks all represented calibration owners against the complete dense eligible-window oracle at all three budgets.',
        elapsed_seconds=time.monotonic()-start, completed_utc=now()))


def run(ds):
    start = time.monotonic()
    r = registry()
    out = directory(ds)
    out.mkdir(parents=True, exist_ok=True)
    if not QUAL.exists() or read(QUAL).get('status') != 'passed':
        immutable(out/'lookup.json', dict(status='complete', scientific_status='unresolved',
            registration=bind(REG), dataset=ds, cells=[], unavailable=['Qualification did not pass'],
            completed_utc=now()))
        return
    inp = r['inputs'][ds]
    tick = time.monotonic()
    # Exact identities and roles are validated before any measured lookup.
    for b in inp.values():
        checked(b)
    identity_seconds = time.monotonic()-tick
    with np.load(checked(inp['roles'])) as roles:
        ri = np.asarray(roles['reference_ids'], np.int64)
        qi = np.asarray(roles['query_ids'], np.int64)
    with np.load(checked(inp['fine_state'])) as state:
        ro = state['reference_owner']
        qo = state['query_owner']
    assert len(ri) == len(ro) == 4000000 and len(qi) == len(qo) == 5120
    cal = np.arange(4096, 5120)
    assert not np.isin(qi[cal], ri).any()
    assert np.unique(ro).tolist() == list(range(64))
    rows = []
    missing = []
    loads = []
    for geometry in ('coarse16', 'fine64'):
        tick = time.monotonic()
        path = Path(inp[geometry+'_arrays']['path'])
        with np.load(path) as arrays:
            rm = arrays['reference_dense']
            qm = arrays['queries_dense'][cal]
        load_seconds = time.monotonic()-tick
        assert rm.shape == ((1000000 if geometry == 'coarse16' else 4000000), 3)
        assert qm.shape == (1024, 3)
        loads.append(dict(geometry=geometry, arrays=inp[geometry+'_arrays'],
            archive_read_decompress_coordinate_seconds=load_seconds,
            compressed_bytes=path.stat().st_size,
            scope='One load shared by this geometry\'s population cells; also includes unused NPZ member header traversal. Identity hashing is separate.'))
        for name, n, windows in CELLS:
            if name != geometry:
                continue
            if time.monotonic()-start > 780:
                missing.append(dict(geometry=name, references=n, reason='Less than120s of original900s bound remains before index construction'))
                continue
            reference_owner = ro[:n]//4 if windows == 16 else ro[:n]
            query_owner = qo[cal]//4 if windows == 16 else qo[cal]
            owner_counts = np.bincount(reference_owner, minlength=windows)
            assert owner_counts.min() >= max(BUDGETS)
            coordinate_hash = array_sha(rm[:n])
            query_hash = array_sha(qm)
            tick = time.monotonic()
            index = kernel.WindowIndex(rm[:n], ri[:n], reference_owner)
            build_seconds = time.monotonic()-tick
            represented = np.unique(query_owner)
            witness = np.asarray([np.flatnonzero(query_owner == label)[0] for label in represented])
            checks = []
            tick = time.monotonic()
            for k in BUDGETS:
                got, _ = index.lookup(qm[witness], query_owner[witness], k)
                expected = kernel.dense(index, qm[witness], query_owner[witness], k)
                assert np.array_equal(got, expected)
                checks.append(dict(k=k, full_dense_exact=True, queries=len(witness),
                    calibration_positions=witness.tolist(), owner_windows=represented.tolist(),
                    positions_sha256=array_sha(got)))
            oracle_seconds = time.monotonic()-tick
            observations = []
            expected_hashes = {}

            def observe(k, batch, repeat):
                tick = time.monotonic()
                positions, counts = index.lookup(qm[:batch], query_owner[:batch], k)
                seconds = time.monotonic()-tick
                digest = array_sha(positions)
                key = (k, batch)
                if key in expected_hashes:
                    assert digest == expected_hashes[key]
                else:
                    expected_hashes[key] = digest
                observations.append(dict(k=k, batch=batch, repeat=repeat, seconds=seconds,
                    queries_per_second=batch/seconds, cutoff_candidates_mean=float(counts.mean()),
                    cutoff_candidates_max=int(counts.max()), positions_sha256=digest))
                return seconds

            pilot_seconds = observe(2000, 1024, 0)
            forecast = 3*pilot_seconds*35+60
            remaining = 900-(time.monotonic()-start)
            admitted = forecast < remaining
            if admitted:
                for k in BUDGETS:
                    for batch in BATCHES:
                        for repeat in range(3):
                            if (k, batch, repeat) != (2000, 1024, 0):
                                observe(k, batch, repeat)
            else:
                missing.append(dict(geometry=name, references=n, reason='Ordered timing observations failed the registered runtime forecast'))
            assert coordinate_hash == array_sha(rm[:n]) and query_hash == array_sha(qm)
            rows.append(dict(geometry=name, windows=windows, dimensions=3, references=n,
                timing_status='complete' if admitted else 'resource_limited',
                index_build_seconds=build_seconds, oracle_seconds=oracle_seconds,
                oracle_checks=checks, missing_calibration_owners=sorted(set(range(windows))-set(represented.tolist())),
                cost_gate=dict(pilot_seconds=pilot_seconds, forecast_remaining_seconds=forecast,
                    remaining_seconds=remaining, admitted=admitted,
                    formula='3*actual1024queryB2000pilot*35remainingobservations+60; pilot counts as first of three ordered observations'),
                observations=observations, reference_owner_counts=owner_counts.tolist(),
                coordinate_bytes=int(rm[:n].nbytes), index_float64_coordinate_bytes=int(index.z.nbytes),
                owner_partition_positions_bytes=n*8,
                coordinate_sha256=coordinate_hash, query_coordinate_sha256=query_hash,
                reference_ids_sha256=array_sha(ri[:n]), calibration_ids_sha256=array_sha(qi[cal]),
                coordinates_unchanged=True))
            write(out/'live.json', dict(status='running', cells_completed=len(rows),
                last_geometry=name, last_references=n, elapsed_seconds=time.monotonic()-start, updated_utc=now()))
            del index
        del rm, qm
    immutable(out/'lookup.json', dict(status='complete', scientific_status='partial' if missing else 'complete',
        registration=bind(REG), dataset=ds, qualification=bind(QUAL), cells=rows, unavailable=missing,
        load_records=loads, input_identity_verification_seconds=identity_seconds,
        scipy_version=scipy.__version__, numpy_version=np.__version__,
        process_peak_rss_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024),
        elapsed_seconds=time.monotonic()-start, completed_utc=now(),
        validity='All represented16/64calibration-owner complete dense checks at15/250/2000; immutable coordinates and IDs; query/reference IDs disjoint. Same qualified cKDTree bytecode and stable-ID boundary handling as H14.',
        mechanism='Static indexing separates coordinate lookup cost from high-dimensional point placement. Matched16/64 at1M; fine64 only at4M. Different point configurations and window occupancies contribute to measured differences.',
        utility='Index build, shared archive/decompression, warm1/32/256/1024 requests at15/250/2000 outputs, cumulative peakRSS and explicit payload sizes. No quality ranking or family gate added.',
        timing_scope='Fresh process and shared-host ordered timings, not isolated hardware cold-start, independent replications, causal speedups or latency percentiles. Encoder/PCA/root lookup/insertion, network, rendering and clicked-reference self-exclusion excluded. H24 whole insertion costs remain separately reported.',
        memory_scope='PeakRSS includes imports and loaded arrays and is a cumulative maximum. Explicit coordinate/position bytes omit tree-node/Python overhead and index duplicate storage; they are not total index size.',
        limits='Only existing1M and4M clean coordinate caches,1024calibration queries and one fit per cell. No full69.7M index estimate, streaming insertion-index update, 2D comparison or confirmation. Coarse4Mcache already retired, so no matchedpartition timing at4M.',
        promotion='Not assessed'))


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
