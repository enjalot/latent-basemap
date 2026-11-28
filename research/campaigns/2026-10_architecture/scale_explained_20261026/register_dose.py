"""Freeze and qualify the two missing cells of the support/update factorial."""
from .common import *
from .jobs import enqueue, spec
import copy
import numpy as np


def main():
    from .dose_fit import champion_config, controlled_config
    from experiments.benchmark_20261019.native_fit import audit_spec_contract
    core = REPO / 'basemap/pumap/parametric_umap/core.py'
    parent = REPO / 'experiments/benchmark_20261019/parametric_fit.py'
    cells, checks = [], []
    historical = {}
    for n in (2000000, 4000000):
        original_path = RANK / 'specs' / f'oa-{n}-N2-common-v3.json'
        original = read(original_path)
        prior_fit = Path(original['output_dir']) / 'fit_receipt.json'
        receipt = read(prior_fit)
        admission = read(RANK / 'reports' / f'oa-{n}-N2-common-v3-admission.json')
        assert admission['status'] == 'passed' and receipt['status'] == 'complete'
        assert sha(core) == admission['training_core_sha256']
        assert sha(parent) == admission['training_implementation_sha256']
        edge_count = read(original['edges_receipt_path'])['edge_count']
        old = champion_config(n, edge_count, 2, 768)
        assert old == admission['resolved_recipe'] == receipt['binding']['recipe']
        assert receipt['realized_positive_lr_updates'] == old['horizon_updates']
        diagonal = controlled_config(n, edge_count, 2, 768, target_updates=old['horizon_updates'])
        assert diagonal['kwargs'] == old['kwargs']
        historical[n] = original
        cells.append(dict(support=n, updates=old['horizon_updates'], reuse=True,
                          fit_receipt=bind(prior_fit), original_spec=bind(original_path)))
        checks.append(dict(support=n, historical_constructor_reproduced=True,
                           diagonal_constructor_bitwise_equal=True, core_unchanged=True))
    low, high = 323102, 650874
    small_ids = np.load(historical[2000000]['roles']['train']['ids'], mmap_mode='r')
    large_ids = np.load(historical[4000000]['roles']['train']['ids'], mmap_mode='r')
    assert np.array_equal(small_ids, large_ids[:len(small_ids)]), 'supports are not nested'
    for role in ('dev_queries', 'ref_heldout'):
        assert historical[2000000]['roles'][role] == historical[4000000]['roles'][role]
    for n, horizon in ((4000000, low), (2000000, high)):
        value = copy.deepcopy(historical[n])
        name = f'oa-n{n//1000000}m-u{horizon}-s42-v1'
        value.update(dataset=name, output_dir=str(ROOT / 'fits' / name),
                     target_updates=horizon, expected_horizon_updates=horizon)
        # Fixed heldout-1M panel is shared by all four cells; no extra projection
        # population is needed to answer the registered factorial question.
        value['roles'].pop('projection')
        value['checkpoint_every_epochs'] = 1
        out = Path(value['output_dir'])
        assert not out.exists(), 'fresh output required'
        role_audit = audit_spec_contract(value)
        edge_count = read(value['edges_receipt_path'])['edge_count']
        recipe = controlled_config(n, edge_count, 2, 768, target_updates=horizon)
        old = champion_config(n, edge_count, 2, 768)
        changes = [k for k in recipe['kwargs'] if recipe['kwargs'][k] != old['kwargs'][k]]
        assert set(changes) == {'n_epochs', 'total_steps_estimate'}
        path = ROOT / 'specs' / (name + '.fit.json')
        immutable(path, value)
        preflight = ROOT / 'reports' / (name + '-preflight.json')
        immutable(preflight, dict(status='passed', spec=bind(path), role_audit=role_audit,
                    resolved_recipe=recipe, changed_constructor_keys=changes,
                    core=bind(core), runner=bind(Path(__file__).with_name('dose_fit.py'))))
        cells.append(dict(support=n, updates=horizon, reuse=False, fit_spec=bind(path),
                          preflight=bind(preflight), fit_receipt_path=str(out / 'fit_receipt.json')))
    reg = ROOT / 'registrations' / 'support-update-factorial-v1.json'
    registration = dict(schema='support-update-factorial-v1', status='registered',
        question='How much of the original 2M-to-4M neural gain survives fixed successful update count?',
        factors={'support_rows': [2000000, 4000000], 'successful_updates': [low, high]},
        cells=cells, checks=checks, nested_supports=True,
        primary_panel='unchanged development 4096 queries against heldout 1000000 references',
        primary_metric='B15 exact-neighbor recall',
        secondary_metrics=['all existing six recall budgets', 'FFR at 0.01%, 0.1%, 1%',
                           'median/p95 budget-to-half', 'density rank correlation', 'resource cost'],
        contrasts=['4M-2M at low updates', '4M-2M at high updates',
                   'high-low updates at 2M', 'high-low updates at 4M', 'difference of differences'],
        inference='Paired query intervals; report 95% intervals and Bonferroni 99% intervals for the five primary contrasts. Conditional on these supports and this seed; development findings need fresh confirmation.',
        decision='Choose an equal-budget support contrast before interpreting the previous diagonal scale gain. Do not infer a universal scaling law from two supports.',
        held_fixed=['architecture', 'optimizer', 'batch size', 'positive ratio', 'seed',
                    'source normalization', '15-neighbor fuzzy-graph construction',
                    'rank-window fraction 25%', 'evaluation identities', 'cosine schedule within each update budget'],
        remaining_confounds=['Absolute rank window differs with support',
            'Rank ordering refreshes each graph epoch; equal updates do not equal refresh count',
            'Long budget stretches the cosine schedule; a common-horizon checkpoint is needed for a pure continuation contrast',
            'One neural seed; query intervals exclude run-to-run variation'],
        stopping='Finish both missing cells once; no tuning based on interim scores. Any changed sampler or extra seed gets a new registration.',
        core=bind(core), runner=bind(Path(__file__).with_name('dose_fit.py')),
        campaign=bind(ROOT / 'campaign.json'))
    immutable(reg, registration)
    for cell in cells:
        if cell['reuse']:
            continue
        value = read(cell['fit_spec']['path'])
        name = value['dataset']
        runtime = 10000 if cell['updates'] == low else 17000
        enqueue(spec(name, MODULE + '.dose_fit', [cell['fit_spec']['path']],
                threads=4, memory=48, seconds=runtime, gpu=True, disk=5, fit=True,
                outputs=[Path(value['output_dir']) / 'complete.json']),
                dependencies=[{**cell['preflight'], 'status':'passed'}, {**bind(reg), 'status':'registered'}])
    print(json.dumps({'status':'registered', 'registration':str(reg), 'new_cells':2}))


if __name__ == '__main__':
    main()
