"""Post-observation paired analysis of the last two constant100K-update segments."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from datetime import datetime, timezone
import json
from pathlib import Path
import resource
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from threadpoolctl import threadpool_limits

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
ROOT = C.parents[1]
STUDY = C/'dose-marginal-v1'
sys.path.insert(0, str(C/'native-local-cap-code-v1'))
sys.path.insert(0, str(C/'priority-code-v1'))
from common import sha256, write_json, disk_guard
from local_cap_geometry import paired_bootstrap


def read(path):
    return json.loads(path.read_text())


def now():
    return datetime.now(timezone.utc).isoformat()


def checked(path, expected):
    if sha256(path) != expected:
        raise ValueError('Changed marginal-dose input: '+str(path))


def run():
    started = time.monotonic()
    plan = read(STUDY/'contract.json')
    deadline = min(time.time()+plan['maximum_seconds'], 1792283127)
    if (STUDY/'complete.json').exists() or (STUDY/'error.json').exists():
        raise FileExistsError('Existing marginal analysis')
    def check():
        disk_guard(ROOT, .05*2**30)
        available = int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines()
                             if x.startswith('MemAvailable:')))*1024
        if available < 16*2**30 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 > 4*2**30:
            raise MemoryError('Marginal analysis host budget')
        if time.time() >= deadline:
            raise TimeoutError('Marginal analysis deadline')
    checked(Path(__file__), plan['worker_sha256'])
    for directory, digest in plan['dependency_manifests_sha256'].items():
        folder = Path(directory)
        checked(folder/'manifest.json', digest)
        for name, value in read(folder/'manifest.json').items():
            checked(folder/name, value)
    for name, digest in plan['input_sha256'].items():
        check()
        checked(Path(name), digest)
    metadata = read(ROOT/'validation/query-metadata.json')
    np.testing.assert_array_equal([r['store_row'] for r in metadata], np.arange(250000, 255000))
    data, cohort_values, fit_costs = {}, {}, {}
    for dimension in [2, 3]:
        data[dimension], cohort_values[dimension], fit_costs[dimension] = [], [], []
        for updates in [100000, 200000, 300000]:
            check()
            fit_folder = C/f'dose/constant-{dimension}d/u{updates:07d}'
            cohort_folder = C/f'dose-cohorts-v1/{dimension}d/u{updates:07d}'
            score, fit, cohort = [read(p) for p in [fit_folder/'score.json', fit_folder/'complete.json', cohort_folder/'complete.json']]
            assert score['status'] == fit['status'] == cohort['status'] == 'complete'
            assert not any(r['final_test_queries_used'] for r in [score, fit, cohort])
            assert fit['completed_total'] == cohort['total_updates'] == updates
            assert score['queries'] == 5000 and score['references'] == 250000
            checked(fit_folder/'complete.json', cohort['fit_receipt_sha256'])
            checked(fit_folder/'score.json', cohort['score_receipt_sha256'])
            checked(fit_folder/'evaluation.f32.npy', cohort['coordinate_sha256'])
            assert score['binding']['fit_receipt_sha256'] == cohort['fit_receipt_sha256']
            assert score['truth_sha256'] == plan['truth_sha256']
            checked(fit_folder/'recall.f64.npy', score['recall_sha256'])
            checked(cohort_folder/'continuity.f64.npy', cohort['continuity_sha256'])
            values = np.column_stack([np.load(fit_folder/'recall.f64.npy'), np.load(cohort_folder/'continuity.f64.npy')])
            assert values.shape == (5000, 9) and np.isfinite(values).all()
            np.testing.assert_allclose(values.mean(axis=0), cohort['global_means'], atol=1e-14, rtol=0)
            macros = {}
            for field in ['field', 'decade', 'type']:
                labels = np.array([r[field] or 'unknown' for r in metadata])
                groups = [values[labels == key].mean(axis=0) for key in np.unique(labels) if sum(labels == key) >= 20]
                macros[field] = np.mean(groups, axis=0)
                np.testing.assert_allclose(macros[field], cohort['cohort_macro'][field], atol=1e-14, rtol=0)
            data[dimension].append(values)
            cohort_values[dimension].append(macros)
            fit_costs[dimension].append({'updates': updates, 'segment_updates': fit['segment_successful_updates'],
                                         'fit_seconds': fit['fit_seconds']})
    definitions, differences = [], []
    for dimension in [2, 3]:
        a, b, c = data[dimension]
        for name, delta in [('100k_to_200k', b-a), ('200k_to_300k', c-b), ('change_in_gain', (c-b)-(b-a))]:
            definitions.append((dimension, name))
            differences.append(delta)
    delta = np.concatenate(differences, axis=1)
    assert delta.shape == (5000, 54)
    bootstrap = paired_bootstrap(delta, 50000, plan['bootstrap_seed'], check)
    # Independent coefficient contraction and explicit-query bootstrap replay.
    coefficients = np.array([[-1., 1., 0.], [0., -1., 1.], [1., -2., 1.]])
    independent_delta = np.concatenate([np.einsum('cm,mqk->qck', coefficients, np.stack(data[d])).reshape(5000, 27)
                                         for d in [2, 3]], axis=1)
    np.testing.assert_allclose(delta, independent_delta, atol=5e-16, rtol=0)
    generator = np.random.default_rng(plan['bootstrap_seed'])
    independent = np.empty_like(bootstrap)
    for begin in range(0, 50000, 25):
        check()
        rows = generator.integers(0, 5000, size=(25, 5000))
        independent[begin:begin+25] = independent_delta[rows].mean(axis=1)
    np.testing.assert_allclose(bootstrap, independent, atol=2e-14, rtol=0)
    intervals = np.quantile(independent, [.025/54, 1-.025/54], axis=0).T
    results = {}
    for index, (dimension, name) in enumerate(definitions):
        section = slice(index*9, (index+1)*9)
        coefficients_row = coefficients[index % 3]
        cohorts = {field: sum(coef*row[field] for coef, row in zip(coefficients_row, cohort_values[dimension])).tolist()
                   for field in ['field', 'decade', 'type']}
        results.setdefault(str(dimension), {})[name] = {
            'difference': delta[:, section].mean(axis=0).tolist(),
            'family95_intervals': intervals[section].tolist(), 'cohort_macro_difference': cohorts,
            'minimum_recall_cohort_macro_difference': min(min(v[:8]) for v in cohorts.values())}
    latest_seconds = sum(fit_costs[d][-1]['fit_seconds']/fit_costs[d][-1]['segment_updates'] for d in [2, 3])
    forecasts = {str(target): {'new_updates_per_head': target-300000,
                              'fit_hours_at_last_segment_rates': (target-300000)*latest_seconds/3600,
                              'hours_with20percent_and600seconds': ((target-300000)*latest_seconds*1.2+600)/3600}
                 for target in [400000, 500000, 700000, 1000000]}
    np.save(STUDY/'paired-query-differences.f64.npy', delta)
    np.save(STUDY/'bootstrap-differences.f64.npy', bootstrap)
    result = {'status': 'complete', 'completed_utc': now(), 'contract_sha256': sha256(STUDY/'contract.json'),
        'metrics': plan['metrics'], 'family_size': 54, 'bootstrap_draws': 50000,
        'results': results, 'fit_costs': fit_costs, 'runtime_forecasts_both_heads': forecasts,
        'independent_coefficient_max_error': float(np.max(abs(delta-independent_delta))),
        'independent_bootstrap_max_error': float(np.max(abs(bootstrap-independent))),
        'independent_replay': 'All50000 draws, coefficient-derived contrasts and cohort macros',
        'seconds': time.monotonic()-started, 'final_test_queries_used': False,
        'interpretation': plan['interpretation'],
        'files': {p.name: sha256(p) for p in STUDY.glob('*.npy')}}
    write_json(STUDY/'complete.json', result)
    render(result)
    print(json.dumps({'results': results, 'runtime_forecasts_both_heads': forecasts,
                      'seconds': result['seconds']}, indent=2), flush=True)


def render(result):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    fig.subplots_adjust(left=.16, right=.97, top=.82, bottom=.17, wspace=.40, hspace=.42)
    fig.suptitle('Marginal returns from the last two 100K-update segments', x=.04, y=.97, ha='left', fontsize=16)
    fig.text(.04, .91, '2M training rows · original objective and sampler · 5K queries / 250K references', fontsize=11)
    labels = ['100K → 200K', '200K → 300K', 'Change in gain']
    names = ['100k_to_200k', '200k_to_300k', 'change_in_gain']
    for row, dimension in enumerate([2, 3]):
        for col, (metric, title) in enumerate([(0, 'Tight recall (percentage points)'),
                                              (7, 'Recall at 2,000 (percentage points)'),
                                              (8, 'Continuity change')]):
            ax = axes[row, col]
            scale = 100 if metric < 8 else 1
            ax.axvline(0, color='#777', linewidth=.8)
            for y, name in enumerate(names):
                record = result['results'][str(dimension)][name]
                mean = scale*record['difference'][metric]
                lo, hi = np.array(record['family95_intervals'][metric])*scale
                ax.errorbar(mean, y, xerr=[[mean-lo], [hi-mean]], fmt='o',
                            color=['#5484ae', '#258873', '#b16e32'][y], capsize=4)
            ax.set_ylim(2.5, -.5)
            ax.set_yticks(range(3), labels if col == 0 else [])
            ax.set_title(f'{dimension}D · {title}', fontsize=10, loc='left')
            ax.grid(axis='x', alpha=.2)
            if col == 2:
                ax.ticklabel_format(axis='x', style='sci', scilimits=(-3, -3))
    fig.text(.04, .09, 'Paired 95% intervals adjusted across 54 contrasts; 50K bootstrap draws, independently replayed.', fontsize=10)
    fig.text(.04, .055, 'Post-observation development analysis; query resampling does not measure training-seed uncertainty.', fontsize=10)
    fig.text(.04, .02, 'Change in gain = (300K − 200K) − (200K − 100K). No quality extrapolation to one million updates.', fontsize=10)
    for extension in ['png', 'svg']:
        fig.savefig(STUDY/f'marginal-dose.{extension}', dpi=160, facecolor='white')
    plt.close(fig)
    write_json(STUDY/'figure.json', {'status': 'complete', 'result_sha256': sha256(STUDY/'complete.json'),
        'outputs_sha256': {p.name: sha256(p) for p in STUDY.glob('marginal-dose.*')}})


if __name__ == '__main__':
    try:
        with threadpool_limits(limits=4):
            run()
    except BaseException as exc:
        if not (STUDY/'error.json').exists():
            write_json(STUDY/'error.json', {'status': 'failed', 'error': repr(exc), 'utc': now()})
        raise
