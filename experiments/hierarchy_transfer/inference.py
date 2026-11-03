"""Fixed paired-query inference; conditional on the fitted maps and reference panel."""
import argparse
import csv
import math
import os
from pathlib import Path
import time
import numpy as np
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
from common import H, guard, now, read, write, sha

BUDGETS = [15, 250, 2000, 16000]
DRAWS = 20000


def bootstrap(delta, seed, draws=DRAWS):
    """Query IDs are the sampling unit; every contrast uses the same draws."""
    delta = np.asarray(delta, np.float64)
    n, metrics = delta.shape
    assert n > 1 and np.isfinite(delta).all()
    rng = np.random.default_rng(seed)
    result = np.empty((draws, metrics), np.float64)
    maximum_error = 0.
    for begin in range(0, draws, 128):
        guard()
        size = min(128, draws - begin)
        ids = rng.integers(n, size=(size, n))
        count = np.zeros((size, n), np.float64)
        for row in range(size):
            count[row] = np.bincount(ids[row], minlength=n)
        result[begin:begin+size] = count @ delta / n
        if begin == 0:
            # Independent scalar accumulation of actual bootstrap draws.
            for row in [0, size-1]:
                for col in [0, metrics-1]:
                    expected = math.fsum(float(delta[i, col]) for i in ids[row]) / n
                    error = abs(expected - result[begin+row, col])
                    assert error < 2e-13
                    maximum_error = max(maximum_error, error)
    return result, {'draws': draws, 'seed': seed, 'unit': 'unique query family',
                    'independent_scalar_max_error': maximum_error}


def intervals(samples, family):
    alpha = .05 / family
    return np.quantile(samples, [alpha/2, 1-alpha/2], axis=0).T


def definition(kind):
    if kind == 'static':
        intent = read(H/'static-evaluation-intent-v1.json')
        pairs = [(x['candidate'], x['control']) for x in intent['primary_contrasts']]
        job = 'static-evaluation-v2'
        seed = intent['bootstrap_seed']
    elif kind == 'zoom':
        intent = read(H/'zoom-evaluation-intent-v1.json')
        pairs = [(a, b) for a in ['fine15', 'fine15_250'] for b in intent['controls']]
        job = 'zoom-evaluation-v1'
        seed = 202610181530
    elif kind == 'large':
        intent = read(H/'large-evaluation-intent-v1.json')
        pairs = [(a, b) for a in ['three_levels', 'fine_coarse', 'medium_coarse']
                 for b in intent['controls']]
        job = 'large-evaluation-v1'
        seed = intent['bootstrap_seed']
    else:
        raise ValueError(kind)
    return intent, job, pairs, seed


def score_path(job, key, label):
    if job == 'zoom-evaluation-v1' and label in ['parent100', 'whole250']:
        return H/'static-evaluation-v2'/key/f'{label}-recall.f64.npy'
    return H/job/key/f'{label}-recall.f64.npy'


def case(kind, name, dimension, out):
    intent, job, pairs, seed = definition(kind)
    key = f'{name}-{dimension}d'
    root = H/job/key
    receipt = read(root/'complete.json')
    assert receipt['status'] == 'complete'
    role = H/'evaluation-panels-v1'/name
    qr = read(role/'complete.json')
    families = np.load(role/'query-family.npy')
    assert sha(role/'query-family.npy') == qr['files']['query-family.npy']
    assert len(np.unique(families)) == len(families), 'bootstrap requires unique query families'
    folder = out/key
    folder.mkdir()
    labels = list(dict.fromkeys([x for pair in pairs for x in pair]))
    # Also retain descriptive dose curves and baselines without selecting a winner.
    if kind == 'static':
        labels = list(receipt['cases'])
    arrays, bindings = {}, {}
    for label in labels:
        path = score_path(job, key, label)
        digest = sha(path)
        if path.parent == root:
            assert digest == receipt['files'][path.name]
        else:
            assert digest == receipt['control_score_bindings'][str(path)]
        arrays[label] = np.load(path)
        assert arrays[label].shape == (len(families), 4)
        assert np.isfinite(arrays[label]).all()
        bindings[str(path)] = digest
    delta = np.concatenate([arrays[a]-arrays[b] for a, b in pairs], axis=1)
    family = delta.shape[1]
    expected = 36 if kind == 'large' else 16
    assert family == expected
    replicates, qualification = bootstrap(delta, seed)
    np.save(folder/'paired-bootstrap-delta.f64.npy', replicates)
    ci = intervals(replicates, family)
    average = delta.mean(0)
    for col in range(family):
        assert abs(average[col] - math.fsum(delta[:, col])/len(delta)) < 2e-13
    boundary_path = H/'static-evaluation-v2'/key/'query-boundary.bool.npy'
    boundary = np.load(boundary_path)
    assert boundary.shape == (len(families),)
    cohort_root = H/'cohorts-v1'/name
    cr = read(cohort_root/'complete.json')
    assert cr['role_receipt_sha256'] == sha(role/'complete.json')
    assert sha(cohort_root/'labels.json') == cr['files']['labels.json']
    axes = read(cohort_root/'labels.json')
    axes['boundary'] = np.where(boundary, 'boundary', 'interior').tolist()
    cohorts = {}
    for axis, items in axes.items():
        items = np.asarray(items)
        assert len(items) == len(delta)
        groups = {}
        eligible = []
        for label in np.unique(items):
            mask = items == label
            n = int(mask.sum())
            means = delta[mask].mean(0)
            groups[str(label)] = {'queries': n, 'eligible': n >= 40,
                                  'delta_means': means.tolist(),
                                  'map_means': {s: x[mask].mean(0).tolist() for s, x in arrays.items()}}
            if n >= 40:
                eligible.append((str(label), means))
        if eligible:
            group_means = np.stack([x[1] for x in eligible])
            worst = np.argmin(group_means, axis=0)
            summary = {'equal_group_macro_delta': group_means.mean(0).tolist(),
                       'worst_eligible_delta': group_means.min(0).tolist(),
                       'worst_eligible_group': [eligible[i][0] for i in worst]}
        else:
            summary = None
        cohorts[axis] = {'groups': groups, 'eligible_summary': summary,
                        'unassessable_groups': [k for k, g in groups.items() if not g['eligible']],
                        'interpretation': 'Descriptive means; no noninferiority or subgroup significance claim.'}
    # Geometry associations are exploratory and do not select recipes.
    associations = {}
    for feature in ['radius15', 'lid30', 'neighbor-indegree']:
        path = cohort_root/f'query-{feature}.f64.npy'
        assert sha(path) == cr['files'][path.name]
        values = np.load(path)
        valid = np.isfinite(values)
        corr = []
        for col in range(family):
            if np.ptp(delta[valid, col]) == 0 or np.ptp(values[valid]) == 0:
                corr.append(None)
            else:
                corr.append(float(spearmanr(values[valid], delta[valid, col]).statistic))
        associations[feature] = {'queries': int(valid.sum()), 'spearman': corr}
    contrasts = []
    for pi, (a, b) in enumerate(pairs):
        for bi, budget in enumerate(BUDGETS):
            col = 4*pi+bi
            contrasts.append({'candidate': a, 'control': b, 'budget': budget,
                              'candidate_mean': float(arrays[a][:, bi].mean()),
                              'control_mean': float(arrays[b][:, bi].mean()),
                              'delta': float(average[col]),
                              'conditional_family_adjusted95_percentile_interval': ci[col].tolist(),
                              'gain_fraction': float(np.mean(delta[:, col] > 1e-13)),
                              'loss_fraction': float(np.mean(delta[:, col] < -1e-13)),
                              'per_query_delta_quantiles': np.quantile(delta[:, col], [0, .05, .5, .95, 1]).tolist()})
    result = {'status': 'complete', 'utc': now(), 'study': kind, 'name': name, 'dimension': dimension,
              'queries': len(families), 'references': 262144,
              'fixed_primary_policy': intent.get('primary_policy', 'seam-1'),
              'maps': {s: {'mean': x.mean(0).tolist(),
                           'query_score_quantiles': np.quantile(x, [0, .05, .5, .95, 1], axis=0).tolist()}
                       for s, x in arrays.items()},
              'contrasts': contrasts, 'cohorts': cohorts, 'descriptor_associations': associations,
              'inference': {**qualification, 'metrics_in_family': family, 'family_confidence': .95,
                            'tail_probability': .05/(2*family),
                            'expected_bootstrap_draws_per_tail': DRAWS*.05/(2*family),
                            'finite_sample_quantile_method': 'NumPy linear percentile',
                            'limits': 'Conditional on one fitted support, fixed reference panel, eligible query population. '
                                      'No seed/training/reference resampling; no across-campaign simultaneous guarantee. '
                                      'Cohorts are descriptive; no automatic retention or production approval.'},
              'score_bindings': bindings, 'case_receipt_sha256': sha(root/'complete.json'),
              'role_receipt_sha256': sha(role/'complete.json'), 'cohort_receipt_sha256': sha(cohort_root/'complete.json'),
              'boundary_sha256': sha(boundary_path), 'files': {'paired-bootstrap-delta.f64.npy': sha(folder/'paired-bootstrap-delta.f64.npy')}}
    write(folder/'complete.json', result)
    return result


def run(kind):
    out = Path(os.environ['TRANSFER_OUT'])
    intent, job, pairs, seed = definition(kind)
    assert read(H/job/'terminal.json')['status'] == 'complete'
    write(out/'intent.json', {'upstream': intent, 'inference_implementation': read(H/'inference-detail-v1.json')})
    tick = time.monotonic()
    records = []
    with threadpool_limits(limits=int(os.environ['TRANSFER_THREADS'])):
        for name in intent['panels']:
            for d in [2, 3]:
                guard()
                result = case(kind, name, d, out)
                records.append({'name': name, 'dimension': d, 'receipt_sha256': sha(out/f'{name}-{d}d'/'complete.json')})
                write(out/'progress.json', {'status': 'paired_inference', 'utc': now(), 'complete': len(records), 'total': 16})
                print({'complete': name, 'dimension': d}, flush=True)
    with (out/'contrasts.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['representation', 'dimension', 'candidate', 'control', 'budget', 'delta_pp', 'ci_low_pp', 'ci_high_pp'])
        for record in records:
            r = read(out/f"{record['name']}-{record['dimension']}d"/'complete.json')
            for x in r['contrasts']:
                lo, hi = x['conditional_family_adjusted95_percentile_interval']
                writer.writerow([r['name'], r['dimension'], x['candidate'], x['control'], x['budget'],
                                 100*x['delta'], 100*lo, 100*hi])
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'study': kind,
                              'seconds': time.monotonic()-tick, 'cases': records,
                              'source_terminal_sha256': sha(H/job/'terminal.json')})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--kind', required=True, choices=['static', 'zoom', 'large'])
    run(p.parse_args().kind)
