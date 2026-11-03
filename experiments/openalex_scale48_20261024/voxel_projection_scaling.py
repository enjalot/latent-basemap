"""Selected matched 2M voxel transfer; retain the smaller-scale forecast barrier."""
from .common import *
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
from .support_readout import diagnostics
from .support_projection_scaling import series, score, METHOD, COUNTS
from .density_shape import output as shape_output
from .map_tissue import output as tissue_output
from .map_tissue_mass_v2 import output as mass_output
from .reference_scaling import models, draws
from experiments.openalex_windows_20261024.scale_readout import load, array
from experiments.tile_zoom_round2_20261022.sources import catalog
from experiments.benchmark_20261019.review_development_reports import bootstrap
import numpy as np
import sys


REG = ROOT/'registrations/voxel2m-projection-scaling-v1.json'
FORECAST = ROOT/'reports/voxel2m-projection-forecast-v1.json'
CHECK = ROOT/'reports/voxel2m-projection-forecast-check-v1.json'
REPORT = ROOT/'reports/voxel2m-projection-scaling-v1.json'
NAMES = ['support2m-N3-metis512extruded-s42-'+suffix for suffix in
         ['cold1000-s42', 'cold1000-fermi-u65536-s42']]


def compare(tag, control, candidates):
    rp = ROOT/'registrations/voxel2m-projection-comparisons'/(tag+'.json')
    out = ROOT/'reports/voxel2m-projection-comparisons'/(tag+'.json')
    immutable(rp, dict(control=str(control), candidates={k: str(v) for k, v in candidates.items()},
                       output=str(out), parent_registration=bind(REG)))
    job('voxel2m-projection-compare-'+tag, [PYTHON, '-m', MODULE+'.support_comparison_v2', rp],
        seconds=300, threads=2, memory=6, disk=.02, outputs=[out],
        dependencies=[control, *candidates.values()], priority=78)
    return out


def stage():
    assert not REG.exists()
    records = []
    for name in NAMES:
        for method in ['mean1', 'micro_source10', METHOD]:
            sp = ROOT/'scale-scores'/name/method/'heldout-1000000/summary.json'
            ep = ROOT/'reports/scale-source-excess'/name/method/'heldout-1000000.json'
            s, e = read(sp), read(ep)
            assert s['status'] == e['status'] == 'complete' and e['score'] == bind(sp)
            records.append(dict(name=name, method=method, score=bind(sp), excess=bind(ep),
                                quality=[*s['global_recall'][:3], -e['summary']['mean']]))
    quality = np.array([r['quality'] for r in records])
    for i, r in enumerate(records):
        r['nondominated'] = not bool((np.all(quality >= quality[i]-1e-14, axis=1) &
                                     np.any(quality > quality[i]+1e-14, axis=1)).any())
    frontier = [r for r in records if r['nondominated']]
    assert {r['method'] for r in frontier} == {METHOD}
    assert {r['name'] for r in frontier} == set(NAMES)
    for name in NAMES:
        assert not any(score(name, n).exists() for n in COUNTS)
        assert not (ROOT/'placements'/name/METHOD/'proj_8m.00000000-8000000.json').exists()
        assert read(ROOT/'fits'/name/'fit.json')['training_rows'] == 2000000
    immutable(REG, dict(status='registered', names=NAMES, method=METHOD, screen=records,
        selection='Both 2M512 voxel BCE conditions are nondominated in B15, B250, B2000 and negative source-distance excess. Advance both, preserving their matched 2D controls.',
        parent_registration=bind(ROOT/'registrations/support-voxels-v1.json'),
        reference_counts=COUNTS, reference_role='proj_8m',
        fixed='Freeze teachers, source-owner assignments and existing independent 4096-query placement. Insert 8M references once; evaluate ordered prefixes without refitting.',
        forecast='Freeze linear-recall versus log2N and log-recall power fits at 1M/2M/4M before either new 8M score. Use 2000 common identity-family bootstrap draws across scales.',
        comparisons='Each voxel map versus its matched 2D512 map at every reference count; occupancy versus cold in 3D. No 2D/3D improvement claim based only on B15.',
        diagnostics=['all six recall budgets', 'query tails and zero recall', 'source-distance excess',
            'source-only density and epsilon sensitivity', 'tile coverage/loading',
            'density anchor policy', 'geometry', 'mass-conserving fog and collapse', 'placement cost'],
        interpretation='Eligible transfer of the existing voxel experiment, not a new scientific round. The heldout screen is exposed development data; 8M is a held-out reference scale, not protected query data. 4M voxel support remains a separate pending matched experiment.',
        resources='Two GPU placements, at most 2400 seconds and 14GiB each, priority76 after canonical neural fits. Eight exact scores at most600 seconds each. Existing campaign caps and fit cutoff apply.',
        cores={x: bind(Path(__file__).with_name(x+'.py')) for x in ['support_voxel_insert',
            'support_score', 'support_projection_scaling', 'reference_scaling', 'support_comparison_v2']},
        source=bind(Path(__file__)), registered_utc=now()))
    small, large, deps = [], [], []
    for name in NAMES:
        fit = ROOT/'fits'/name/'fit.json'
        placement = ROOT/'placements'/name/METHOD/'proj_8m.00000000-8000000.json'
        query = ROOT/'placements'/name/METHOD/'dev_queries.00000000-4096.json'
        job('voxel2m-projection-insert-'+name, [PYTHON, '-m', MODULE+'.support_voxel_insert', name, METHOD, 'proj_8m', 0, 8000000],
            gpu=True, seconds=2400, threads=4, memory=14, disk=.10, outputs=[placement],
            dependencies=[REG, fit, query], priority=76)
        for n in COUNTS:
            panel = f'projection-{n}'; sp = score(name, n); tag = f'voxel2m-projection-{name}-{n}'
            job(tag+'-score', [PYTHON, '-m', MODULE+'.support_score', name, METHOD, panel],
                gpu=True, seconds=600, threads=4, memory=12, disk=.04, outputs=[sp],
                dependencies=[placement, query]+([FORECAST] if n == 8000000 else []), priority=77)
            (large if n == 8000000 else small).append(sp)
            outputs = diagnostics(name, METHOD, panel, tag); deps.extend(outputs)
            density = outputs[-1]
            pool = ROOT/'reports/density-anchor-policy/voxel2m-projection'/name/(panel+'.json')
            job(tag+'-density-pool', [PYTHON, '-m', MODULE+'.density_pool_check', density, pool],
                seconds=120, threads=1, memory=2, disk=.01, outputs=[pool], dependencies=[density], priority=95)
            deps.append(pool)
            for label, output, memory in [('shape', shape_output(density), 8), ('tissue', tissue_output(density), 6)]:
                module = 'density_shape' if label == 'shape' else 'map_tissue'
                job(tag+'-'+label, [PYTHON, '-m', MODULE+'.'+module, 'run', density],
                    seconds=600, threads=4, memory=memory, disk=.01, outputs=[output],
                    dependencies=[density], priority=96 if label == 'shape' else 97)
                deps.append(output)
            tissue = tissue_output(density); fixed = mass_output(tissue)
            job('map-tissue-mass-'+hashlib.sha256(str(tissue).encode()).hexdigest()[:20],
                [PYTHON, '-m', MODULE+'.map_tissue_mass_v2', 'run', tissue], seconds=300,
                threads=2, memory=4, disk=.01, outputs=[fixed],
                dependencies=[tissue, ROOT/'reports/map-tissue-mass-qualification-v2.json'], priority=98)
            deps.append(fixed)
            parent = name.replace('-N3-', '-N2-').replace('512extruded', '512')
            deps.append(compare(f'{n}-{name}-dimension', score(parent, n), {'3d': sp}))
    for n in COUNTS:
        deps.append(compare(f'{n}-occupancy', score(NAMES[0], n), {'occupancy': score(NAMES[1], n)}))
    job('voxel2m-projection-forecast', [PYTHON, '-m', MODULE+'.voxel_projection_scaling', 'forecast'],
        seconds=300, threads=2, memory=6, disk=.02, outputs=[FORECAST], dependencies=small, priority=27)
    job('voxel2m-projection-forecast-check', [PYTHON, '-m', MODULE+'.voxel_projection_scaling', 'check'],
        seconds=300, threads=2, memory=6, disk=.02, outputs=[CHECK], dependencies=[FORECAST, *large], priority=79)
    job('voxel2m-projection-readout', [PYTHON, '-m', MODULE+'.voxel_projection_scaling', 'readout'],
        seconds=300, threads=2, memory=6, disk=.02, outputs=[REPORT], dependencies=[CHECK, *deps], priority=99)
    specs = [read(read(p)['job']['path']) for p in (ROOT/'queue').glob('voxel2m-projection-*.json')]
    for spec in specs:
        validate(spec, read(ROOT/'campaign.json'))
    print('VOXEL2M PROJECTION TRANSFER STAGED', len(specs), 'jobs; 8 scores', flush=True)


def forecast():
    assert not any(score(name, 8000000).exists() for name in NAMES)
    groups = array(catalog()['openalex-denseon']['query_roles']['dev_queries']['groups']); records = []
    for name in NAMES:
        values, sources, common = series(name, COUNTS[:3]); means = values.mean(axis=1)
        sample = models(draws(values, groups))
        records.append(dict(name=name, sources=sources, common=common, means=means.tolist(),
            models={k: v.tolist() for k, v in models(means).items()},
            bootstrap_ci95={k: np.quantile(v, [.025, .975], axis=0).tolist() for k, v in sample.items()}))
    immutable(FORECAST, dict(status='complete', records=records, counts=COUNTS[:3],
        forecast_reference_count=8000000, eight_million_scores_existed_before_forecast=False,
        registration=bind(REG), source=bind(Path(__file__)), completed_utc=now()))


def check():
    f = read(FORECAST); records = []
    groups = array(catalog()['openalex-denseon']['query_roles']['dev_queries']['groups'])
    for p in f['records']:
        name = p['name']; values, sources, common = series(name, COUNTS)
        assert common == p['common'] and read(score(name, 8000000))['completed_utc'] > f['completed_utc']
        means = values.mean(axis=1); samples = draws(values, groups); predictions = models(samples[:, :3]); errors = {}
        for kind in ['linear', 'power']:
            expected = np.asarray(p['models'][kind+'_prediction_bounded'])
            errors[kind] = dict(prediction=expected.tolist(), observed_minus_predicted=(means[3]-expected).tolist(),
                paired_bootstrap_ci95=np.quantile(samples[:, 3]-predictions[kind+'_prediction_bounded'], [.025, .975], axis=0).tolist())
        delta = values[3]-values[2]
        records.append(dict(name=name, sources=sources, means=means.tolist(), forecast_errors=errors,
            four_to_eight_million_change=delta.mean(axis=0).tolist(),
            four_to_eight_ci95=[bootstrap(delta[:, j], groups).tolist() for j in range(6)]))
    write(CHECK, dict(status='complete', forecast=bind(FORECAST), records=records,
        interpretation=read(REG)['interpretation'], source=bind(Path(__file__)), completed_utc=now()))


def readout():
    records = []
    for name in NAMES:
        fit = read(ROOT/'fits'/name/'fit.json'); partition = read(fit['partition']['path'])
        placement = ROOT/'placements'/name/METHOD/'proj_8m.00000000-8000000.json'
        for n in COUNTS:
            panel = f'projection-{n}'; sp = score(name, n); s, a = load(sp)
            density = ROOT/'reports/scale-density'/name/METHOD/(panel+'.json'); d = read(density)
            tile = ROOT/'tile-scores'/name/METHOD/panel/'summary.json'; t = read(tile)
            excess = ROOT/'reports/scale-source-excess'/name/METHOD/(panel+'.json'); e = read(excess)
            assert e['score'] == t['global_score'] == bind(sp) and d['dimension'] == 3
            assert partition['realized_leaves'] == 512 and d['reference_count'] == n
            records.append(dict(name=name, dimension=3, training_rows=2000000, owners=512,
                reference_count=n, score=bind(sp), global_recall=s['global_recall'],
                zero_fraction=(a['recall'] == 0).mean(axis=0).tolist(),
                quantiles=np.quantile(a['recall'], [.05, .5, .95], axis=0).tolist(),
                source_distance_excess=e['summary'], density=dict(report=bind(density), primary=d['density']['0.001']),
                tile=dict(report=bind(tile), recall=t['means'], coverage=t['source_neighbor_coverage'], loading=t['loaded_references']),
                shape=bind(shape_output(density)), tissue=bind(mass_output(tissue_output(density))),
                placement=dict(receipt=bind(placement), full8m_elapsed_seconds=read(placement)['elapsed_seconds'],
                    prefix_count_is_not_separately_timed=True), local_fit_component_seconds=fit['elapsed_seconds'],
                coarse_training_cost_excluded_from_local_fit=True))
    write(REPORT, dict(status='complete', registration=bind(REG), records=records, forecast_check=bind(CHECK),
        comparisons=[bind(p) for p in sorted((ROOT/'reports/voxel2m-projection-comparisons').glob('*.json'))],
        source=bind(Path(__file__)), completed_utc=now()))


if __name__ == '__main__':
    {'stage': stage, 'forecast': forecast, 'check': check, 'readout': readout}[sys.argv[1]]()
