"""Freeze a quality-blind timing sample and enqueue fixed-worker solver replays."""
from .common import *
from .stage_benchmarks import job
import numpy as np


def run():
    names = ['reference1m-projection-N2-fixed512-cold1000-s42',
             'reference2m-projection-N2-fixed512-cold1000-s42',
             'reference4m-N2-fixed512-cold1000-s42',
             'reference8m-N2-fixed512-cold1000-s42']
    fits = [read(ROOT/'fits'/name/'fit.json') for name in names]
    p = read(fits[0]['partition']['path'])
    original = read(p['original_teacher']['path'])
    op = read(original['partition']['path'])
    counts = np.bincount(np.load(op['owner']['path']))
    ordered = np.lexsort((np.arange(len(counts)), counts))
    quantiles = [.1, .3, .5, .7, .9]
    owners = [int(ordered[int(round(q*(len(ordered)-1)))]) for q in quantiles]
    assert len(set(owners)) == 5
    core = bind(Path(__file__).with_name('reference_core.py'))
    cases, bindings = [], []
    for name, fit in zip(names, fits):
        reg = read(fit['registration']['path']); p = read(fit['partition']['path'])
        assert fit['status'] == 'complete' and fit['core'] == core
        assert fit['query_rows_in_affinities'] == fit['query_rows_in_repulsion'] == 0
        for b in [fit['partition'], fit['registration'], fit['local'], p['initial'], reg['graph']]:
            assert bind(b['path']) == b
        graphs = read(reg['graph']['path'])['files']
        counts_n = np.bincount(np.load(p['owner']['path'], mmap_mode='r')[:fit['reference_count']])
        bindings.append(dict(fit=bind(ROOT/'fits'/name/'fit.json'), registration=fit['registration'],
                             partition=fit['partition'], graph=reg['graph']))
        for i, graph in enumerate(graphs):
            owner = int(Path(graph['path']).stem.removeprefix('leaf'))
            if owner not in owners:
                continue
            for repeat in range(2):
                cases.append(dict(case=f'n{fit["reference_count"]}-owner{owner:04d}-r{repeat}',
                    reference_count=fit['reference_count'], owner=owner, leaf_population=int(counts_n[owner]),
                    repeat=repeat, seed=reg['seed']+i, graph=graph, initial=p['initial'],
                    expected_local=fit['local'], core=core))
    seed = 20261024
    rng = np.random.default_rng(seed)
    cases = [cases[i] for i in rng.permutation(len(cases))]
    assert len(cases) == 40
    rp = ROOT/'registrations/reference-cold-timing-v1.json'
    immutable(rp, dict(status='registered', workers=2, seed=seed, solver_updates=1000,
        source=bind(Path(__file__).with_name('reference_timing.py')), stage_source=bind(Path(__file__)),
        qualification=bind(ROOT/'reports/reference-core-qualification-v1.json'),
        selection=dict(rule='Original frozen2Mtraining-owner populations, sorted ascending withowner-IDties;nearest integer population ranks at specified quantiles. No quality outcomes used.',
            quantiles=quantiles, owners=owners, original_populations=[int(counts[o]) for o in owners],
            original_partition=original['partition']),
        environment='/data/latent-basemap/sandbox/hier-relayout-20261017/env/bin/python',
        clocks='Per-process CPU and monotonic wall for solver call after input materialization and worker warmup; each result must reproduce saved original local coordinates bitwise.',
        input_bindings=bindings, cases=cases, protected_roles_opened=False,
        limitation='Fixed worker count reduces one timing confound; concurrent machine activity remains, and CPUtime is not an isolated single-job throughput benchmark.',
        registered_utc=now()))
    job('reference-cold-fixed-worker-timing-v1',
        ['/data/latent-basemap/sandbox/hier-relayout-20261017/env/bin/python', '-m', MODULE+'.reference_timing'],
        fit=True, seconds=5400, threads=2, memory=6, disk=.01, priority=86,
        outputs=[ROOT/'reports/reference-cold-timing-v1.json'], dependencies=[rp])
    print('Registered40fixed-worker cold timing replays', owners, flush=True)


if __name__ == '__main__':
    run()
