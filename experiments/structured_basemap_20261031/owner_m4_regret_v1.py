"""One registered saved-state decomposition of M4 selector regret; no policy change."""
from pathlib import Path
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind, checked, read, write
from .owner_r4_profiles_v1 import unbundle
from .owner_r4_truth_v1 import bundle


NAMES = ['ranking_regret', 'margin_effect', 'fallback_effect', 'total_regret']


def array(binding):
    return np.load(checked(binding), allow_pickle=False)


def decompose(truth, policy, owners, coverage, boundary):
    truth = np.asarray(truth, np.float64)
    predicted = array(policy['predicted'])
    default = array(policy['default'])
    selected = array(policy['selected'])
    no_fit = array(policy['no_fit_owner'])
    n = len(truth)
    row = np.arange(n)
    if truth.shape != (n, 3) or predicted.shape != truth.shape or predicted.dtype != np.float32:
        raise ValueError('Saved three-view original utility roster required')
    if not np.isfinite(truth).all() or not np.isfinite(predicted).all():
        raise ValueError('Nonfinite saved utilities')
    best = predicted.argmax(axis=1)
    advantage = predicted[row, best]-predicted[row, default]
    if not np.array_equal(best, array(policy['best'])) or not np.array_equal(advantage.view(np.uint32), array(policy['advantage']).view(np.uint32)):
        raise ValueError('Original FP32 selector arithmetic differs')
    margin_pass = advantage > np.float32(.01)
    unforced = np.where(margin_pass, best, default)
    expected = np.where(no_fit, 0, unforced)
    if not np.array_equal(selected, expected):
        raise ValueError('Original fixed .01/no-fit serving rule differs')
    oracle = truth.max(axis=1)
    ranking = oracle-truth[row, best]
    margin = truth[row, best]-truth[row, unforced]
    fallback = truth[row, unforced]-truth[row, selected]
    total = oracle-truth[row, selected]
    matrix = np.c_[ranking, margin, fallback, total]
    residual = total-matrix[:, :3].sum(axis=1)
    if np.any(ranking < 0) or np.max(np.abs(residual)) > 1e-12:
        raise ValueError('Telescoping regret identity failed')
    masks = dict(all=np.ones(n, bool),
        **{'unforced-margin-switch': unforced != default,
           'actual-served-switch': selected != default,
           'margin-abstention': (best != default) & ~margin_pass,
           'predicted-winner-equals-default': best == default,
           'no-fit-owner': no_fit,
           'supported-owner': ~no_fit,
           'zero-coverage': coverage == 0,
           'positive-coverage': coverage > 0,
           'predicted-winner-true-optimal': truth[row, best] == oracle,
           'predicted-winner-not-true-optimal': truth[row, best] != oracle,
           'served-true-optimal': truth[row, selected] == oracle,
           'training-frozen-boundary': boundary})
    masks.update({'owner'+str(i): owners == i for i in range(16)})
    return dict(components=matrix, prediction=predicted, actual=truth, best=best, default=default,
        unforced=unforced, served=selected, coverage=coverage, owner=owners, no_fit_owner=no_fit,
        max_identity_residual=float(np.max(np.abs(residual)))), masks


def summary(record, masks, positions, counts=None):
    values = record['components'][positions]
    n = len(values)
    result = dict(rows=n, component_names=NAMES, component_means=values.mean(axis=0).tolist(), strata={})
    if counts is not None:
        resamples = counts@values/n
        result['descriptive_percentile95'] = np.quantile(resamples, [.025, .975], axis=0, method='higher').tolist()
    for name, original in masks.items():
        mask = original[positions]
        count = int(mask.sum())
        result['strata'][name] = dict(rows=count, fraction=count/n,
            conditional_component_means=None if not count else values[mask].mean(axis=0).tolist(),
            full_panel_component_contributions=(values[mask].sum(axis=0)/n).tolist())
    result['strata_policy'] = 'Strata overlap and are not additive. Empty conditional mean is null/count0, its panel contribution zero. Exact saved utility equality defines optimal ties; no epsilon correctness tolerance. Zero coverage is shown separately.'
    return result


def run(spec, out):
    registration = read(checked(spec['diagnostic_registration']))
    if registration['id'] != 'm4-selector-regret-diagnostic-v2':
        raise ValueError('Reviewed clarified scientific diagnostic required')
    source = read(checked(spec['source_result']))['result']
    projection = read(spec['projection_result'])['result']
    utility = read(spec['utility_result'])['result']
    policy = read(spec['policy_result'])['result']
    uncertainty = read(spec['uncertainty_result'])['result']
    draws = array(uncertainty['draws'])
    if draws.shape != (2000, 4096) or uncertainty['seed'] != 2026103043:
        raise ValueError('Exact original shared family draws required')
    counts = np.stack([np.bincount(row, minlength=4096) for row in draws]).astype(np.float64)
    del draws
    tree = read(checked(source['tree']))
    outputs = {}
    fit = array(utility['fit_positions'])
    cal = array(utility['calibration_positions'])
    if len(fit) != 12288 or len(cal) != 4096 or len(np.unique(np.r_[fit, cal])) != 16384:
        raise ValueError('Exact original fit/calibration split required')
    owners = array(source['roles']['S']['owners'])
    coverage = array(utility['coverage'])
    boundary = array(projection['margins']['S']) < tree['boundary_threshold']
    sf = array(source['roles']['S']['families'])
    for bank in ('I', 'D'):
        truth = array(utility['utility'][bank])
        for kind in ('linear', 'mlp'):
            label = bank+'_'+kind
            record, masks = decompose(truth, policy['policies'][label]['S'], owners, coverage, boundary)
            result = {role: dict(summary(record, masks, rows), distinct_families=len(np.unique(sf[rows]))) for role, rows in [('fit12288', fit), ('heldout_calibration4096', cal)]}
            folder = out/'retained'/('S-'+label)
            folder.mkdir()
            write(folder/'arrays.json', bundle(folder/'arrays.npz', record))
            write(folder/'summary.json', result)
            outputs['S-'+label] = dict(arrays=bind(folder/'arrays.json'), summary=bind(folder/'summary.json'))
    paired = {}
    for panel, path in spec['profile_results'].items():
        profiles = read(path)['result']['profiles']
        records = {}
        for bank in ('I', 'D'):
            named = [unbundle(profiles[bank+'-view'+str(v)]['profile']) for v in range(3)]
            truth = np.stack([p['utility'] for p in named], axis=1)
            for kind in ('linear', 'mlp'):
                label = bank+'_'+kind
                record, masks = decompose(truth, policy['policies'][label]['query'], named[0]['owner'], named[0]['coverage'], named[0]['boundary'])
                served_profile = unbundle(profiles[bank+('-MLP' if kind == 'mlp' else '-linear')]['profile'])
                actual = truth[np.arange(4096), record['served']]
                if not np.array_equal(actual, served_profile['utility']):
                    raise ValueError('Diagnostic served utility differs from original profile')
                records[label] = record
                folder = out/'retained'/(panel+'-'+label)
                folder.mkdir()
                write(folder/'arrays.json', bundle(folder/'arrays.npz', record))
                write(folder/'summary.json', summary(record, masks, np.arange(4096), counts))
                outputs[panel+'-'+label] = dict(arrays=bind(folder/'arrays.json'), summary=bind(folder/'summary.json'))
        paired[panel] = {}
        for kind in ('linear', 'mlp'):
            delta = records['D_'+kind]['components']-records['I_'+kind]['components']
            replicates = counts@delta/4096
            paired[panel][kind] = dict(component_names=NAMES, D_minus_I_means=delta.mean(axis=0).tolist(),
                descriptive_percentile95=np.quantile(replicates, [.025, .975], axis=0, method='higher').tolist())
    write(out/'retained/paired-D-minus-I.json', paired)
    return dict(records=outputs, paired=bind(out/'retained/paired-D-minus-I.json'),
        registration=spec['diagnostic_registration'], review=spec['diagnostic_review'],
        original_draws=uncertainty['draws'], max_tolerance=1e-12,
        scope='One outcome-motivated saved-state diagnostic. No new training, threshold search, policy, test set or gate. Ranking regret is nonnegative; margin/fallback effects are signed ordered counterfactual attributions, not identified causal effects. Saved S labels and dev full profiles preserve their original arithmetic. Uncertainty conditional on one fit, exposed families, frozen bank and shared paired resamples; no seed or population-generalization claim.')


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    (out/'retained').mkdir(parents=True, exist_ok=True)
    (out/'scratch').mkdir(exist_ok=True)
    guard = threadpool_limits(1)
    started = time.monotonic()
    try:
        result = run(spec, out)
        write(out/'result.json', dict(status='complete', result=result, elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(), scientific_rejection=False, elapsed_seconds=time.monotonic()-started))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
