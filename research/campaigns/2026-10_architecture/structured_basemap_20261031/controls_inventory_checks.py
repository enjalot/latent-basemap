"""Metadata identity joins for the external controls closeout audit.

No model loading or numerical recomputation. Do not run against partial work.
"""
from pathlib import Path
import re
from .durable_common import ROOT, PREV, bind, read

REG = ROOT / 'registrations/phase-a-execution-v1.json'
MANIFEST = ROOT / 'registrations/phase-a-production-specs-v1.json'
QUEUE_REVIEW = ROOT / 'reviews/controls-production-queue-review-v1.json'
ADMISSION = ROOT / 'admissions/controls-production-queue-review-v1.json'
CELLS = [(n, w) for n in (1000000, 2000000, 4000000) for w in (1024, 2048)]
BUDGETS = ['B15', 'B250', 'B2000', 'fraction_0.01pct', 'fraction_0.1pct', 'fraction_1pct']
FEATURES = (['recall:' + b for b in BUDGETS] + ['zero:' + b for b in BUDGETS]
            + ['inverse:' + str(v) for v in (.1, .25, .5, .75, .9)] + ['mean_top15_source_excess'])


def checkpoint(audit):
    if audit.errors:
        raise RuntimeError('Fail-closed metadata audit: ' + '; '.join(audit.errors[-5:]))


def no_a_work(audit):
    from . import operations_v2 as operations
    pending = [s['id'] for s in operations.outstanding() if s['phase'] == 'A']
    live = []
    for path in (ROOT / 'jobs').glob('*/state.json'):
        state = read(path)
        if state['phase'] == 'A' and (operations.owned_group_alive(state) or operations.alive(state.get('controller', {}))):
            live.append(state['id'])
    audit.require(not pending, 'Outstanding A queue work: ' + ', '.join(pending))
    audit.require(not live, 'Live A workers: ' + ', '.join(live))
    checkpoint(audit)
    return dict(outstanding_A=pending, live_A=live, execution='External one-core metadata audit; no live-job exclusion')


def barrier(audit, reg, manifest):
    # Read only control-plane metadata until every required receipt is complete.
    audit.require(len(manifest['specs']) == len(reg['job_roster']) == 169, 'Exact169 specification roster required')
    audit.require(manifest['registration'] == bind(REG), 'Manifest registration mismatch')
    specs = []
    for binding in manifest['specs']:
        audit.binding(binding)
        checkpoint(audit)
        specs.append(read(binding['path']))
    frozen = {s['id']: s for s in reg['job_roster']}
    audit.require(len({s['id'] for s in specs}) == 169 and {s['id'] for s in specs} == set(frozen), 'Spec roster mismatch/duplicate')
    checkpoint(audit)
    terminal = []
    for binding, spec in zip(manifest['specs'], specs):
        audit.require(all(spec[k] == v for k, v in frozen[spec['id']].items()), 'Spec differs from registered job: ' + spec['id'])
        audit.require(spec['registration'] == bind(REG) and spec['sources'] == reg['sources'], 'Spec source/registration mismatch')
        path = ROOT / 'jobs' / spec['id'] / 'receipt.json'
        if not audit.require(path.is_file(), 'Missing completed receipt: ' + spec['id']):
            continue
        receipt = read(path)
        audit.require(receipt['id'] == spec['id'] and receipt['phase'] == 'A' and receipt['status'] == 'complete', 'Incomplete/wrong receipt: ' + spec['id'])
        audit.binding(receipt['spec']); checkpoint(audit)
        audit.require(receipt['spec']['sha256'] == binding['sha256'] and read(receipt['spec']['path']) == spec, 'Executed copied spec mismatch')
        audit.require(len(receipt['outputs']) == len(spec['outputs']) and {b['path'] for b in receipt['outputs']} == set(spec['outputs']), 'Output roster mismatch')
        terminal.append((path, receipt, spec))
    checkpoint(audit)
    closure = no_a_work(audit)
    audit.binding(manifest['core_review'])
    checkpoint(audit)
    core, queue, admission = read(manifest['core_review']['path']), read(QUEUE_REVIEW), read(ADMISSION)
    for review in (core, queue):
        audit.require(review['status'] == 'passed' and not review['unresolved_material_objections'], 'Unpassed production review')
        audit.require(review['registration'] == bind(REG) and review['measured_forecast'] == reg['measured_forecast'], 'Review registration/forecast mismatch')
    audit.require(queue['core_review'] == manifest['core_review'] and queue['specification_manifest'] == bind(MANIFEST), 'Queue review chain mismatch')
    audit.require(queue['permitted_specs'] == manifest['specs'], 'Queue allowlist mismatch')
    audit.require(admission['review'] == bind(QUEUE_REVIEW) and admission['registration'] == bind(REG)
                  and admission['specs'] == manifest['specs'] and admission['status'] == 'admitted_complete_reviewed_roster', 'Admission mismatch')
    for spec in specs:
        audit.require(spec['admission_review'] == manifest['core_review'] and spec['measured_forecast'] == reg['measured_forecast'], 'Spec approval mismatch')
    checkpoint(audit)
    return terminal, closure


def score_path(ds, n, w, u, policy, refs):
    root = ROOT / 'phase-a' if n == 2000000 else PREV
    return root / 'scores' / f'{ds}-n{n}-w{w}-u{u}-{policy}-r{refs}.json'


def model(audit, ds, n, w, u, coordinates=()):
    root = ROOT / 'phase-a' if n == 2000000 else PREV
    path = root / 'data' / ds / f'projections-n{n}-v1/complete.json'
    projection = read(path)
    audit.require(projection['status'] == 'complete' and projection['dataset'] == ds and projection['training_n'] == n, 'Projection population mismatch')
    audit.require(projection['evaluation'] == bind(PREV / 'data' / ds / 'evaluation-v1/complete.json'), 'Projection evaluation mismatch')
    m = projection['models'][f'w{w}-u{u}']
    audit.require(m['width'] == w and m['update'] == u and m['inference_reverse_parity'], 'Projection model/parity mismatch')
    audit.binding(m['fit']); audit.binding(m['model']); checkpoint(audit)
    fit = read(m['fit']['path'])
    audit.require(fit['actual_n'] == n and fit['cell']['dataset'] == ds and fit['cell']['width'] == w
                  and fit['constructor']['n_components'] == fit['recipe']['kwargs']['n_components'] == 2
                  and (n != 2000000 or fit['cell']['dimension'] == 2) and fit['successful_updates'] == 650874
                  and fit['inference_models'][str(u)] == m['model'], 'Projection fit/model join mismatch')
    for key in coordinates:
        audit.binding(m['coordinates'][key])
    return bind(path), m


def profile(audit, path, reg):
    ds, n, w, u, policy, refs = re.fullmatch(r'(openalex|monet)-n(\d+)-w(\d+)-u(\d+)-(clean|serving)-r(\d+)\.json', Path(path).name).groups()
    n, w, u, refs = map(int, (n, w, u, refs))
    p = read(path)
    audit.require(tuple(p[k] for k in ('dataset', 'training_n', 'width', 'update', 'reference_policy', 'reference_rows')) == (ds, n, w, u, policy, refs), 'Profile tuple mismatch')
    projection, m = model(audit, ds, n, w, u, ('queries',))
    audit.require(p['projection'] == projection and p['model'] == m['model'] and p['fit'] == m['fit'], 'Profile projection join mismatch')
    for key, expected in [('truth', PREV / 'data' / ds / f'truth-{policy}-v1/complete.json'), ('evaluation', PREV / 'data' / ds / 'evaluation-v1/complete.json')]:
        audit.require(p[key] == bind(expected), 'Profile ' + key + ' mismatch')
    expected = {k: v for k, v in reg['cohort_inventory'][ds][policy]['groups'].items() if ':' not in k}
    audit.require({k: v['queries'] for k, v in p['groups'].items()} == expected, 'Profile role/count roster mismatch')
    for group in p['groups'].values():
        audit.require(set(group['budgets']) == set(BUDGETS) and group['inverse_budget']['targets'] == [.1, .25, .5, .75, .9], 'Profile budget/target roster mismatch')


def comparison(audit, spec, reg, science):
    mode, ds, *args = spec['argv'][3:]
    r = read(spec['outputs'][0])
    audit.require(r['registration'] == bind(REG) and r['dataset'] == ds, 'Comparison identity mismatch')
    if mode in ('geometry', 'geometry_work'):
        if mode == 'geometry':
            u, label = int(args[0]), args[1]
            coefficients = science['contrasts'][label]
            left, right = [*CELLS[coefficients.index(-1)], u], [*CELLS[coefficients.index(1)], u]
        else:
            n, w = map(int, args)
            left, right = [n, w, 323102], [n, w, 650874]
        audit.require(r['left'] == left and r['right'] == right and r['contrast'] == Path(spec['outputs'][0]).stem, 'Geometry contrast mismatch')
        pairs = [model(audit, ds, *cell, ('alignment_fit', 'alignment_check')) for cell in (left, right)]
        audit.require(r['projections'] == [p[0] for p in pairs] and r['models'] == [p[1]['model'] for p in pairs], 'Geometry model/projection mismatch')
        audit.nested(read(PREV / 'data' / ds / 'evaluation-v1/complete.json')['alignment'])
        audit.binding(r['per_point'])
        return
    coefs = science['contrasts']
    if mode == 'capacity':
        u, policy, refs = int(args[0]), args[1], int(args[2])
        paths = [score_path(ds, n, w, u, policy, refs) for n, w in CELLS]
    elif mode == 'work':
        n, w, policy, refs = int(args[0]), int(args[1]), args[2], int(args[3])
        paths = [score_path(ds, n, w, u, policy, refs) for u in (323102, 650874)]
        coefs = {'long_minus_short': [-1, 1]}
    elif mode == 'dose':
        policy, refs = args[0], int(args[1])
        paths = [score_path(ds, n, w, round(323102 * n / 2000000), policy, refs) for n, w in CELLS]
    elif mode == 'density':
        u, policy = int(args[0]), args[1]
        paths = [score_path(ds, n, w, u, policy, refs) for refs in (1000000, 4000000) for n, w in CELLS]
        coefs = {k: [-v for v in values] + values for k, values in coefs.items()}
    else:
        raise ValueError('Unknown contrast mode: ' + mode)
    audit.require(r['inputs'] == [bind(p) for p in paths] and r['coefficients'] == coefs, 'Comparison inputs/coefficients mismatch')
    audit.require(r['reference_density'] == (mode == 'density') and r['feature_order'] == FEATURES, 'Comparison estimand/features mismatch')
    audit.require({k: v['queries'] for k, v in r['groups'].items()} == reg['cohort_inventory'][ds][policy]['groups'], 'Comparison cohorts mismatch')
    for group in r['groups'].values():
        audit.require(set(group['contrasts']) == set(coefs), 'Contrast name roster mismatch')
        for contrast in group['contrasts'].values():
            audit.require(set(contrast['features']) == set(FEATURES), 'Contrast feature roster mismatch')
    audit.nested(r['source_regions'])


def inherited_retirements(audit, science):
    audit.binding(science['inherited_audit']); checkpoint(audit)
    inherited = read(science['inherited_audit']['path']); result = []
    for binding in inherited['reference_retirement_receipts']:
        audit.binding(binding); checkpoint(audit)
        receipt = read(binding['path'])
        audit.require(receipt['status'] == 'complete', 'Incomplete inherited retirement')
        for retired in receipt['retired_scratch']:
            audit.require(not Path(retired['path']).exists(), 'Historical reference scratch unexpectedly present')
            result.append(dict(disposition='inherited_reference_scratch_retired', receipt=binding, **retired))
    for item in inherited['resume_archives']:
        audit.binding(item['receipt']); audit.binding(item['archive'])
        audit.require(not Path(item['original']['path']).exists(), 'Archived raw checkpoint unexpectedly present')
        result.append(dict(disposition='lossless_archive_retained_raw_retired', **item))
    return result
