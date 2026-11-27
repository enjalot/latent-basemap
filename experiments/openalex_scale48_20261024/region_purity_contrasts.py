"""Paired region-agreement diagnostics on the existing comparison roster."""
from .common import *
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
from .region_purity_maps import finite
import numpy as np
import sys

REG = ROOT / 'registrations/region-purity-contrasts-v1.json'
QUAL = ROOT / 'reports/region-purity-contrasts-qualification-v1.json'


def estimates(control, candidate, source):
    control, candidate, source = map(lambda x: np.asarray(x, np.float64), (control, candidate, source))
    assert control.shape == candidate.shape == source.shape
    valid = source > 0
    a = np.divide(control, source, out=np.full_like(control, np.nan), where=valid)
    b = np.divide(candidate, source, out=np.full_like(candidate, np.nan), where=valid)
    return np.stack((candidate-control, b-a, np.abs(b-1)-np.abs(a-1)))


def paired(control, candidate, source, groups):
    assert control.shape == candidate.shape == source.shape
    assert len(groups) == len(control)
    unique, inverse = np.unique(groups, return_inverse=True)
    shape = control.shape[1:]
    values = np.stack((control, candidate, source), axis=1)
    sums = np.zeros((len(unique), 3, *shape), np.float64)
    np.add.at(sums, inverse, values)
    counts = np.bincount(inverse)
    rng = np.random.default_rng(728)
    sampled = []
    for _ in range(2000):
        selected = rng.integers(0, len(unique), len(unique))
        means = sums[selected].sum(0)/counts[selected].sum()
        sampled.append(estimates(*means))
    draws = np.asarray(sampled)
    intervals = np.full((2, *draws.shape[1:]), np.nan)
    for index in np.ndindex(draws.shape[1:]):
        column = draws[(slice(None), *index)]
        if np.isfinite(column).all():
            intervals[(slice(None), *index)] = np.quantile(column, [.025, .975])
    return dict(labels=['candidate_minus_control_map_agreement',
                        'candidate_minus_control_map_over_source',
                        'candidate_minus_control_absolute_ratio_distance_from_one'],
        estimates=finite(estimates(control.mean(0), candidate.mean(0), source.mean(0))),
        ci95=finite(intervals), undefined_draws=np.sum(~np.isfinite(draws), axis=0).tolist(),
        query_families=len(unique), supported=len(unique) >= 30, resamples=2000, seed=728)


def qualify():
    groups = np.repeat(np.arange(32), 2)
    source = np.full((64, 2, 4), .5)
    control = np.full_like(source, .4)
    candidate = np.full_like(source, .6)
    result = paired(control, candidate, source, groups)
    np.testing.assert_allclose(result['estimates'][0], .2, atol=1e-15)
    np.testing.assert_allclose(result['estimates'][1], .4, atol=1e-15)
    np.testing.assert_allclose(result['estimates'][2], 0, atol=1e-15)
    np.testing.assert_allclose(result['ci95'][0], result['ci95'][1], atol=1e-15)
    same = paired(control, control, source, groups)
    np.testing.assert_array_equal(same['estimates'], np.zeros((3, 2, 4)))
    np.testing.assert_array_equal(same['ci95'], np.zeros((2, 3, 2, 4)))
    value = estimates(np.array([.4, .4]), np.array([.5, .7]), np.array([.5, 0]))
    np.testing.assert_allclose(value[:, 0], [.1, .2, -.2], atol=1e-15)
    assert np.isnan(value[1:, 1]).all()
    immutable(QUAL, dict(status='passed', known_shared_denominator_delta=True,
        symmetric_under_and_over_separation_equal_distance=True, identical_maps_exact_zero=True,
        undefined_source_denominator_preserved=True, source=bind(Path(__file__)), completed_utc=now()))


def stage():
    qualify()
    roster = ROOT / 'registrations/global-structure-contrasts-v1.json'
    maps = {read(p)['score']['path']: (p, read(p))
            for p in (ROOT / 'registrations/region-purity-maps').glob('*.json')}
    comparisons, skipped = [], []
    for i, c in enumerate(read(roster)['contrasts']):
        if c['view'] != 'whole_reference':
            skipped.append(dict(index=i, label=c['label'], reason='Region source panels differ across reference populations; no matched-first1M region map is available.'))
            continue
        a = read(c['control_registration']['path'])
        b = read(c['candidate_registration']['path'])
        pa, ra = maps[a['score']['path']]
        pb, rb = maps[b['score']['path']]
        for key in ['dataset', 'reference_role', 'reference_count', 'reference_ids_set_sha256',
                    'full_query_ids_sha256', 'source_agreement', 'registration']:
            assert ra[key] == rb[key], (key, c['label'])
        identifier = f'region-purity-contrast-{i:03d}-v1'
        out = ROOT / 'reports/region-purity-contrasts' / (f'{i:03d}.json')
        comparisons.append(dict(index=i, kind=c['kind'], label=c['label'], dataset=c['dataset'],
            control_registration=bind(pa), candidate_registration=bind(pb),
            control_report=ra['output'], candidate_report=rb['output'], output=str(out), job=identifier))
        job(identifier, [PYTHON, '-m', MODULE + '.region_purity_contrasts', 'run', i],
            seconds=120, threads=1, memory=3, disk=.003, outputs=[out],
            dependencies=[REG, QUAL, ra['output'], rb['output']], priority=95)
        validate(read(ROOT / 'specs' / (identifier + '.job.json')), read(ROOT / 'campaign.json'))
    immutable(REG, dict(status='registered', comparisons=comparisons, excluded=skipped,
        comparison_roster=bind(roster), qualification=bind(QUAL),
        purpose='Assess regional under/over-separation alongside local recall, FFR, source excess, density and broad ordering. No new advancement gate or composite.',
        interpretation='Existing scientific comparison roster reused; some individual purity reports already exist, but this stage reads their registrations only. Exploratory public-development diagnostics. Pointwise paired query-family uncertainty omits codebook training, map seed and adaptive-selection uncertainty. Higher purity ratios are not automatically better: deviation from the same source agreement is reported separately.',
        source=bind(Path(__file__)), registered_utc=now()))
    print('REGION CONTRASTS', len(comparisons), 'staged;', len(skipped), 'unmatched-population comparisons excluded.', flush=True)


def run(index):
    reg = read(REG)
    assert reg['source'] == bind(Path(__file__)) and read(QUAL)['status'] == 'passed'
    c = next(c for c in reg['comparisons'] if c['index'] == int(index))
    a, b = read(c['control_report']), read(c['candidate_report'])
    assert a['status'] == b['status'] == 'complete'
    assert a['registration'] == c['control_registration'] and b['registration'] == c['candidate_registration']
    for key in ['source_agreement', 'source_panel', 'query_positions', 'query_ids_sha256',
                'query_count', 'reference_count', 'vocabularies', 'budget_labels', 'requested_budgets']:
        assert a[key] == b[key], (key, c['label'])
    bindings = [a['per_query_map_agreement'], b['per_query_map_agreement'], a['source_panel'], a['query_positions']]
    md = read(ROOT / 'registrations/public-dev-metadata-v1.json')['datasets'][c['dataset']]
    bindings.append(md['groups'])
    for binding in bindings:
        assert bind(binding['path']) == binding
    x, y, source, positions, all_groups = [np.load(v['path']) for v in bindings]
    assert x.shape == y.shape == source.shape == (128, 2, 4)
    groups = all_groups[positions]
    result = paired(x, y, source, groups)
    # Paired map-mean differences must equal independently saved report means.
    np.testing.assert_allclose(result['estimates'][0], np.asarray(b['map_mean_agreement'])-np.asarray(a['map_mean_agreement']), atol=2e-15, rtol=0)
    immutable(c['output'], dict(status='complete', registration=bind(REG), comparison=c,
        control=bind(c['control_report']), candidate=bind(c['candidate_report']),
        shared_source_panel=a['source_panel'], query_positions=a['query_positions'], query_ids_sha256=a['query_ids_sha256'],
        vocabularies=a['vocabularies'], budget_labels=a['budget_labels'],
        control_map_over_source=a['map_over_source'], candidate_map_over_source=b['map_over_source'],
        paired=result, interpretation=reg['interpretation'], source=bind(Path(__file__)), completed_utc=now()))


if __name__ == '__main__':
    {'stage': stage, 'run': run}[sys.argv[1]](*sys.argv[2:])
