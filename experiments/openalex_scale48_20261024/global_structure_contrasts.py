"""Paired broad-geometry comparisons for the existing scientific contrasts.

These exploratory development diagnostics do not introduce a selection gate.
The query bootstrap is conditional on the fixed sampled reference pairs.
"""
from .common import *
from .global_structure_core import family_summary
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
import numpy as np
import csv
import sys

REG = ROOT / 'registrations/global-structure-contrasts-v1.json'
OUT = ROOT / 'reports/global-structure-contrasts-v1.json'


def stage():
    records = [(p, read(p)) for p in sorted((ROOT/'registrations/global-structure-maps').glob('*.json'))]
    contrasts = []

    def select(**fields):
        hits = [(p, r) for p, r in records if all(r.get(k) == v for k, v in fields.items())]
        assert len(hits) == 1, (fields, len(hits))
        return hits[0]

    def add(kind, label, control, candidate, view='whole_reference'):
        pa, a = control; pb, b = candidate
        assert a['dataset'] == b['dataset']
        assert a['full_query_ids_sha256'] == b['full_query_ids_sha256']
        assert a['source_views'][view] == b['source_views'][view]
        contrasts.append(dict(kind=kind, label=label, dataset=a['dataset'], view=view,
            control_registration=bind(pa), candidate_registration=bind(pb),
            control_report=a['output'], candidate_report=b['output']))

    datasets = sorted({r['dataset'] for _, r in records})
    for ds in datasets:
        def canonical(method, n):
            return select(dataset=ds, family='canonical_benchmark', model=method,
                          training_support_rows=n, reference_panel='ref-heldout')
        for method in ['N2', 'U2-d', 'U2-n60']:
            add('canonical_training_size', method+' 2M minus 512K', canonical(method, 524288), canonical(method, 2000000))
        for n in [524288, 2000000]:
            for method in ['U2-d', 'U2-n60']:
                add('canonical_method', f'{method} minus N2 at{n}', canonical('N2', n), canonical(method, n))
        if ds == 'openalex-denseon':
            add('canonical_training_size', 'N2 4M minus 2M', canonical('N2', 2000000), canonical('N2', 4000000))
            add('canonical_dimension', 'N3 minus N2 at2M', canonical('N2', 2000000), canonical('N3', 2000000))
            add('canonical_dimension', 'U3-d minus U2-d at2M', canonical('U2-d', 2000000), canonical('U3-d', 2000000))

    def local(name, placement, n=1000000):
        return select(dataset='openalex-denseon', model=name, placement=placement, reference_count=n)

    for suffix in ['cold1000-s42', 'cold1000-fermi-u65536-s42']:
        a = 'support2m-N2-metis512-s42-'+suffix
        b = 'support4m-N2-metis512-s42-'+suffix
        c = 'support4m-N2-metis1024-s42-'+suffix
        d = 'support2m-N3-metis512extruded-s42-'+suffix
        add('actual_training_support', suffix+' 4M minus 2M', local(a, 'world_bce256_f32'), local(b, 'world_bce256_f32'))
        add('owner_capacity', suffix+' 1024 minus 512 owners at4M', local(b, 'world_bce256_f32'), local(c, 'world_bce256_f32'))
        for method in ['mean1', 'micro_source10', 'world_bce256_f32']:
            add('matched_voxel_dimension', suffix+' 3D minus 2D '+method, local(a, method), local(d, method))

    def reference_name(n, suffix, held=False):
        middle = '1m' if held else {1000000:'1m-projection', 2000000:'2m-projection', 4000000:'4m', 8000000:'8m'}[n]
        return 'reference'+middle+'-N2-fixed512-'+suffix

    for n, held in [(1000000, True), (1000000, False), (2000000, False), (4000000, False), (8000000, False)]:
        cold = reference_name(n, 'cold1000-s42', held)
        occ = reference_name(n, 'cold1000-fermi-u65536-s42', held)
        add('reference_occupancy', f'{n} '+('heldout' if held else 'projection'),
            local(cold, 'querygeometry_source15_r1', n), local(occ, 'querygeometry_source15_r1', n))
        if held or n in [4000000, 8000000]:
            add('query_refinement', f'{n} '+('heldout' if held else 'projection'),
                local(occ, 'querygeometry_source15_r1', n), local(occ, 'querylines8_s2', n))
    for suffix in ['cold1000-s42', 'cold1000-fermi-u65536-s42']:
        for a, b in [(1000000, 2000000), (2000000, 4000000), (4000000, 8000000)]:
            add('fixed_first1m_geometry', f'{suffix} {b} minus {a}',
                local(reference_name(a, suffix), 'querygeometry_source15_r1', a),
                local(reference_name(b, suffix), 'querygeometry_source15_r1', b), 'fixed_first1m')
    for n, held in [(1000000, True), (4000000, False)]:
        base = reference_name(n, 'cold1000-fermi-u65536-s42', held)
        for policy in ['bestbasis', 'pagerank'] if held else ['bestbasis']:
            for budget in ['b0005', 'b0010']:
                add('adaptive_hierarchy', f'{policy} {budget} at{n}',
                    local(base, 'querygeometry_source15_r1', n),
                    local(base+'-'+policy+'-'+budget+'-d2', 'querygeometry_source15_r1', n))
    outputs = sorted({r['output'] for _, r in records})
    immutable(REG, dict(status='registered', contrasts=contrasts, map_registrations=[bind(p) for p, _ in records],
        interpretation='Exploratory public-development diagnostic of existing contrasts, selected after some individual map means were available. No new advancement gate or composite score. Matched source samples are mandatory. Conditional pointwise query-family intervals omit reference-sampling, fit-seed and adaptive-selection uncertainty.',
        source=bind(Path(__file__)), registered_utc=now()))
    identifier = 'global-structure-contrasts-v1'
    job(identifier, [PYTHON, '-m', MODULE+'.global_structure_contrasts', 'run'],
        seconds=300, threads=2, memory=3, disk=.02, outputs=[OUT], dependencies=[REG, *outputs], priority=93)
    validate(read(ROOT/'specs'/(identifier+'.job.json')), read(ROOT/'campaign.json'))
    print('GLOBAL CONTRASTS', len(contrasts), 'registered across', len(outputs), 'maps', flush=True)


def run():
    reg = read(REG); assert reg['source'] == bind(Path(__file__))
    rows, comparisons = [], []
    for c in reg['contrasts']:
        a, b = read(c['control_report']), read(c['candidate_report'])
        assert a['status'] == b['status'] == 'complete'
        assert a['registration'] == c['control_registration'] and b['registration'] == c['candidate_registration']
        assert a['columns'] == b['columns']
        av = next(v for v in a['views'] if v['view'] == c['view'])
        bv = next(v for v in b['views'] if v['view'] == c['view'])
        assert av['source'] == bv['source'] and av['selected_query_ids_sha256'] == bv['selected_query_ids_sha256']
        source = read(av['source']['path']); assert bind(av['source']['path']) == av['source']
        for binding in [av['per_query'], bv['per_query'], source['arrays']['query_positions'], source['metadata']['groups']]:
            assert bind(binding['path']) == binding
        x, y = np.load(av['per_query']['path']), np.load(bv['per_query']['path'])
        assert x.shape == y.shape == (256, len(a['columns']))
        groups = np.load(source['metadata']['groups']['path'])[np.load(source['arrays']['query_positions']['path'])]
        paired = family_summary(y-x, groups)
        comparisons.append(dict(**c, control=bind(c['control_report']), candidate=bind(c['candidate_report']),
            source=av['source'], columns=a['columns'], control_mean=av['family_summary']['mean'],
            candidate_mean=bv['family_summary']['mean'], paired_difference=paired))
        for j, metric in enumerate(a['columns']):
            rows.append(dict(dataset=c['dataset'], kind=c['kind'], contrast=c['label'], view=c['view'],
                metric=metric, control_mean=av['family_summary']['mean'][j], candidate_mean=bv['family_summary']['mean'][j],
                difference=paired['mean'][j], ci_low=paired['ci95'][0][j], ci_high=paired['ci95'][1][j],
                eligible_queries=paired['eligible_queries'][j], query_families=paired['query_family_count'],
                control_report=c['control_report'], candidate_report=c['candidate_report']))
    path = ROOT/'delivery/global-structure-contrasts-v1.csv'
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    write(OUT, dict(status='complete', registration=bind(REG), comparisons=comparisons, csv=bind(path),
        interpretation=reg['interpretation'], source=bind(Path(__file__)), completed_utc=now()))
    print('GLOBAL CONTRASTS COMPLETE', len(comparisons), flush=True)


if __name__ == '__main__':
    {'stage': stage, 'run': run}[sys.argv[1]]()
