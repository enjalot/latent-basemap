"""Fixed-concurrency replay of the qualified cold solver across nested scales."""
from .common import *
import multiprocessing as mp
import numpy as np
import sys
import time


REG = ROOT/'registrations/reference-cold-timing-v1.json'
REPORT = ROOT/'reports/reference-cold-timing-v1.json'


def warmup():
    from threadpoolctl import threadpool_limits
    from .reference_core import cold_layout
    # Import, compile and exercise the exact solver before any timed call.
    rng = np.random.default_rng(491)
    x = rng.normal(size=(64, 2))
    neighbors = (np.arange(64)[:, None]+np.arange(16)[None, :]) % 64
    with threadpool_limits(limits=1):
        cold_layout(x, neighbors, 42)


def replay(spec):
    from .reference_core import cold_layout, filter_references
    from threadpoolctl import threadpool_limits, threadpool_info
    assert bind(Path(__file__).with_name('reference_core.py')) == spec['core']
    for key in ['graph', 'initial', 'expected_local']:
        assert bind(spec[key]['path']) == spec[key]
    with np.load(spec['graph']['path']) as a:
        rows, neighbors = filter_references(a['rows'], a['indices'], spec['reference_count'])
    world = np.asarray(np.load(spec['initial']['path'], mmap_mode='r')[rows], np.float64)
    expected = np.asarray(np.load(spec['expected_local']['path'], mmap_mode='r')[rows])
    assert len(rows) == spec['leaf_population']
    before = read(ROOT/'queue-status.json')
    with threadpool_limits(limits=1):
        pools = threadpool_info()
        assert all(p['num_threads'] == 1 for p in pools)
        wall0, cpu0 = time.perf_counter(), time.process_time()
        value = cold_layout(world, neighbors, spec['seed'])
        cpu, wall = time.process_time()-cpu0, time.perf_counter()-wall0
    np.testing.assert_array_equal(value, expected)
    return dict(case=spec['case'], owner=spec['owner'], reference_count=spec['reference_count'],
        leaf_population=len(rows), repeat=spec['repeat'], seed=spec['seed'],
        cpu_seconds=cpu, wall_seconds=wall, cpu_wall_ratio=cpu/wall,
        bitwise_original_replay=True, graph=spec['graph'], initial=spec['initial'],
        expected_local=spec['expected_local'], pid=os.getpid(), cpu_affinity=sorted(os.sched_getaffinity(0)),
        threadpools=[dict(internal_api=p['internal_api'], num_threads=p['num_threads'],
                         version=p.get('version')) for p in pools],
        concurrent_jobs=before['active'], completed_utc=now())


def summarize(records, seed):
    owners = sorted(set(r['owner'] for r in records))
    sizes = sorted(set(r['reference_count'] for r in records))
    cells = []
    for owner in owners:
        for size in sizes:
            rr = [r for r in records if r['owner'] == owner and r['reference_count'] == size]
            assert len(rr) == 2 and len(set(r['leaf_population'] for r in rr)) == 1
            cells.append(dict(owner=owner, reference_count=size, leaf_population=rr[0]['leaf_population'],
                median_cpu_seconds=float(np.median([r['cpu_seconds'] for r in rr])),
                median_wall_seconds=float(np.median([r['wall_seconds'] for r in rr])),
                relative_cpu_repeat_range=float(np.ptp([r['cpu_seconds'] for r in rr]) /
                                               np.mean([r['cpu_seconds'] for r in rr]))))
    def exponent(selected):
        xx, yy = [], []
        for owner in selected:
            cc = sorted([c for c in cells if c['owner'] == owner], key=lambda c: c['reference_count'])
            x = np.log([c['leaf_population'] for c in cc])
            y = np.log([c['median_cpu_seconds'] for c in cc])
            xx.extend(x-x.mean()); yy.extend(y-y.mean())
        x, y = np.asarray(xx), np.asarray(yy)
        return float(x@y/(x@x))
    rng = np.random.default_rng(seed)
    boot = np.array([exponent(rng.choice(owners, len(owners), replace=True)) for _ in range(2000)])
    models = []
    fitted_exponent = exponent(owners)
    for kind in ['n', 'n_log_n', 'power']:
        residuals = []
        for owner in owners:
            cc = [c for c in cells if c['owner'] == owner]
            n = np.array([c['leaf_population'] for c in cc], np.float64)
            y = np.log([c['median_cpu_seconds'] for c in cc])
            shape = np.log(n) if kind == 'n' else np.log(n*np.log(n)) if kind == 'n_log_n' else fitted_exponent*np.log(n)
            residuals.extend(y-(y-shape).mean()-shape)
        models.append(dict(model=kind, fitted_owner_intercepts=len(owners),
                           in_sample_log_cpu_rmse=float(np.sqrt(np.mean(np.square(residuals))))))
    return dict(cells=cells, within_owner_cpu_power_exponent=fitted_exponent,
        owner_resampling_descriptive_95_interval=np.quantile(boot, [.025, .975]).tolist(), models=models,
        per_owner_exponents=[dict(owner=o, exponent=exponent([o])) for o in owners],
        interpretation='Descriptive finite-range timing of the same qualified1000-update solver on5population-selected owners. CPUtime excludes input loading, import/warmup, packing and query placement. Two concurrent single-thread workers throughout; walltime and other active jobs retained. Five purposively selected owners do not justify a population confidence interval or universal complexity law.')


def run():
    reg = read(REG)
    assert reg['source'] == bind(Path(__file__))
    assert read(reg['qualification']['path'])['status'] == 'passed'
    assert bind(reg['qualification']['path']) == reg['qualification']
    out = ROOT/'data/reference-cold-timing-v1'
    out.mkdir(parents=True, exist_ok=True)
    immutable(out/'contract.json', dict(registration=bind(REG)))
    records, pending = [], []
    for spec in reg['cases']:
        fp = out/(spec['case']+'.json')
        if fp.exists():
            r = read(fp)
            assert r['registration'] == bind(REG)
            records.append(r)
        else:
            pending.append(spec)
    start = time.monotonic()
    with mp.get_context('spawn').Pool(reg['workers'], initializer=warmup) as pool:
        for record in pool.imap_unordered(replay, pending, chunksize=1):
            record['registration'] = bind(REG)
            immutable(out/(record['case']+'.json'), record)
            records.append(record)
            print('COLD TIMING', record['case'], record['leaf_population'],
                  round(record['cpu_seconds'], 3), round(record['wall_seconds'], 3), flush=True)
    assert len(records) == len(reg['cases']) and all(r['bitwise_original_replay'] for r in records)
    write(REPORT, dict(status='complete', registration=bind(REG), source=bind(Path(__file__)),
        records=sorted(records, key=lambda r: r['case']), analysis=summarize(records, reg['seed']),
        elapsed_seconds=time.monotonic()-start, all_originals_replayed_bitwise=True, completed_utc=now()))


if __name__ == '__main__':
    run()
