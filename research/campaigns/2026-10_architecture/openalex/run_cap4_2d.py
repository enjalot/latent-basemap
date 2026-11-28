"""Generate and score two cap4 maps inside one CPU-only window."""
import signal
from threadpoolctl import threadpool_limits
from cap4_2d_common import *


def generate(branch, check):
    item = paths(branch); folder = STUDY/(branch+'4'); folder.mkdir()
    direct = np.load(item['direct'], mmap_mode='r')
    mode = np.load(item['mode'], mmap_mode='r')
    radius = np.load(item['radius'], mmap_mode='r')
    assert direct.shape == mode.shape == (2005000, 2) and radius.shape == (2005000,)
    points = np.lib.format.open_memmap(folder/'coordinates.f32.npy', mode='w+', dtype=np.float32, shape=direct.shape)
    fractions = np.empty(len(direct)); maximum_excess = 0.
    for begin in range(0, len(direct), 16384):
        check('generating_cap4', branch=branch, rows=begin)
        end = min(begin+16384, len(direct))
        points[begin:end], fractions[begin:end] = capped_coordinates(direct[begin:end], mode[begin:end], radius[begin:end], 4.)
        old = direct[begin:end].astype(np.float64)
        excess = np.linalg.norm(points[begin:end].astype(np.float64)-old, axis=1)-4*radius[begin:end]
        allowance = 4*np.finfo(np.float32).eps*np.maximum(1., np.linalg.norm(old, axis=1))
        assert np.all(excess <= allowance)
        maximum_excess = max(maximum_excess, float(excess.max()))
    points.flush()
    binding = {'contract_sha256': sha256(STUDY/'contract.json'), 'branch': branch, 'dimension': 2,
        'multiplier': 4., 'coordinate_sha256': sha256(folder/'coordinates.f32.npy'),
        **{key+'_sha256': sha256(item[key]) for key in ['direct', 'mode', 'radius', 'anchors']}}
    geometry = {'status': 'complete', 'binding': binding,
        'fraction_quantiles': np.quantile(fractions, [0, .1, .5, .9, 1]).tolist(),
        'query_fraction_quantiles': np.quantile(fractions[2000000:], [0, .1, .5, .9, 1]).tolist(),
        'fraction_fully_moved': float(np.mean(fractions == 1)),
        'maximum_float32_movement_excess': maximum_excess}
    write_json(folder/'geometry.json', geometry)
    return points, binding


def run():
    if (STUDY/'window.json').exists():
        raise FileExistsError('No reset of the original attempt')
    started = time.monotonic(); timestamp = time.time()
    write_json(STUDY/'window.json', {'status': 'started', 'created_utc': now(),
        'start_timestamp': timestamp, 'deadline_timestamp': min(timestamp+600, 1792283127),
        'pid': os.getpid(), 'contract_sha256': sha256(STUDY/'contract.json')})
    check = Guard()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Cap4 CPU wall-time limit')))
    signal.setitimer(signal.ITIMER_REAL, 600)
    try:
        plan, metadata, truths = qualify(check)
        values, records = {}, {}
        for branch in ['original', 'learned']:
            item = paths(branch)
            for level, coordinate in [(0, item['direct']), (2, item['cap2'])]:
                key = branch+str(level)
                values[key], records[key], _ = verify_metrics(item[f'control{level}'], np.load(coordinate), metadata, truths, check)
            key = branch+'4'; points, binding = generate(branch, check)
            values[key], records[key] = score(points, STUDY/key, binding, metadata, truths, check)
            write_json(STUDY/key/'complete.json', {'status': 'complete', 'binding': binding,
                'geometry_sha256': sha256(STUDY/key/'geometry.json'),
                'score_sha256': {p: sha256(STUDY/key/p/'score.json') for p in BUDGETS},
                'final_test_queries_used': False})
        delta = contrasts(values)
        assert delta.shape == (5000, FAMILY)
        bootstrap = paired_bootstrap(delta, DRAWS, SEED, check)
        intervals = np.quantile(bootstrap, [.025/FAMILY, 1-.025/FAMILY], axis=0).T
        np.save(STUDY/'paired-query-differences.f64.npy', delta)
        np.save(STUDY/'bootstrap-differences.f64.npy', bootstrap)
        comparisons = []
        for i, (candidate, control, kind) in enumerate(DEFINITIONS):
            mean = delta[:, i*9:(i+1)*9].mean(axis=0); ci = intervals[i*9:(i+1)*9]
            row = {'candidate': candidate, 'control': control, 'kind': kind,
                   'difference': mean.tolist(), 'family95_intervals': ci.tolist()}
            if control is not None:
                minimum = macro_minimum(records[candidate], records[control])
                row['minimum_cohort_macro_difference'] = minimum
                if kind != 'descriptive':
                    row['screen'] = screen(mean, ci, minimum, kind)
            comparisons.append(row)
        write_json(STUDY/'summary.json', {'status': 'complete', 'completed_utc': now(),
            'contract_sha256': sha256(STUDY/'contract.json'), 'comparisons': comparisons,
            'candidate_passed': {branch+'4': all(row['screen']['passed'] for row in comparisons
                if row['candidate'] == branch+'4' and row['kind'] != 'descriptive') for branch in ['original', 'learned']},
            'means': {key: value.mean(axis=0).tolist() for key, value in values.items()},
            'bootstrap_sha256': sha256(STUDY/'bootstrap-differences.f64.npy'),
            'paired_query_differences_sha256': sha256(STUDY/'paired-query-differences.f64.npy'),
            'seconds_before_audit': time.monotonic()-started,
            'interpretation': 'Adaptive reused-development movement-dose screen. Prior screens unchanged; no automatic promotion.',
            'gpu_used': False, 'final_test_queries_used': False})
        from audit_cap4_2d import audit
        audit(check, metadata, truths)
        check('finishing')
        stored = sum(p.stat().st_size for p in STUDY.rglob('*') if p.is_file())
        assert stored < .25*2**30
        write_json(STUDY/'terminal.json', {'status': 'complete_and_audited', 'completed_utc': now(),
            'seconds': time.monotonic()-started, 'stored_bytes_before_terminal': stored,
            'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            'summary_sha256': sha256(STUDY/'summary.json'), 'audit_sha256': sha256(STUDY/'result-audit.json')})
        print(read(STUDY/'terminal.json'), flush=True)
    except BaseException as error:
        write_json(STUDY/'error.json', {'status': 'failed', 'error': repr(error), 'utc': now(),
            'seconds': time.monotonic()-started, 'preserve_outputs': True})
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        run()
