"""Matched 4M transfer for the two eligible PageRank hierarchy policies."""
from .common import *
from .stage_benchmarks import job
from .enqueue_reference import run as queries
from .scheduler_phase_v3 import validate
from .density_shape import output as shape_output
from .map_tissue import output as tissue_output
from .map_tissue_mass_v2 import output as mass_output


REG = ROOT/'registrations/round06-pagerank-best-basis-4m-v1.json'


def run():
    oldp = ROOT/'registrations/round06-pagerank-best-basis-v1.json'
    old = read(oldp)
    evidence = ROOT/'reports/round06-pagerank-gate-v1.json'
    report = read(evidence)
    assert report['status'] == 'complete'
    selected = [r['arm'] for r in report['records'] if r['advance_gate']]
    assert selected == ['b0005', 'b0010']
    metis_path = ROOT/'registrations/round03-reference-best-basis-4m-v1.json'
    metis = read(metis_path)
    fp = Path(metis['parent']['path'])
    parent = read(fp)
    assert parent['reference_count'] == 4000000 and not parent['query_interactions']
    graph = read(metis['graph']['path'])
    assert graph['status'] == 'complete' and graph['all4m_parent_source15_replayed_bitwise']
    assert graph['neighbors_excluding_self'] == 90 and graph['partition'] == parent['partition']
    names = {arm: parent['name']+'-pagerank-'+arm+'-d2' for arm in selected}
    immutable(REG, dict(old, parent=bind(fp), graph=metis['graph'], reference_count=4000000,
        names=names, arms={arm: old['arms'][arm] for arm in selected}, matched_metis_names=metis['names'],
        predecessor=bind(oldp), advancement_evidence=bind(evidence), matched_metis_registration=bind(metis_path),
        selection_reason='Both nonzero PageRank budgets pass the original parent-relative gate and trade higher loading for higher B2000 than matched METIS at1M. Transfer both to4M to compare this nondominated tradeoff;do not select a single-budget winner.',
        scaling_condition='4M fitted references, fixed corrected2M coarse support and512 original owners;same90-neighbor proposal capacity as matched4M METIS. No new optimization or query tuning.',
        source=bind(Path(__file__)), registered_utc=now()))
    stats = ROOT/'data/adaptive-pagerank'/parent['name']/'policies-complete.json'
    prefix = 'r06-pagerank-4m'
    job(prefix+'-proposals', [PYTHON, '-m', MODULE+'.adaptive_pagerank', REG], fit=True,
        seconds=1200, threads=4, memory=12, disk=.8, outputs=[stats], dependencies=[REG], priority=38)
    method = 'querygeometry_source15_r1'
    panel = 'projection-4000000'
    def score(name):
        return ROOT/'scores'/name/method/panel/'summary.json'
    def tile(name):
        return ROOT/'tile-scores'/name/method/panel/'summary.json'
    def compare(tag, control, candidates):
        rp = ROOT/'registrations'/('round06-pagerank-4m-'+tag+'-v1.json')
        out = ROOT/'reports'/rp.name
        immutable(rp, dict(control=str(control), candidates={k: str(p) for k, p in candidates.items()},
            output=str(out), parent_registration=bind(REG)))
        job(prefix+'-'+tag, [PYTHON, '-m', MODULE+'.reference_comparison', rp], seconds=300,
            threads=2, memory=6, disk=.02, outputs=[out], dependencies=[control, *candidates.values()], priority=33)
        return out
    deps = [tile(parent['name'])]
    for arm, name in names.items():
        fit = ROOT/'fits'/name/'fit.json'
        job(prefix+'-finish-'+arm, [PYTHON, '-m', MODULE+'.adaptive_reference_finish', REG, arm], gpu=True,
            seconds=600, threads=4, memory=32, disk=.3, outputs=[fit], dependencies=[stats], priority=55)
        queries(name, prefix+'-'+arm, 'reference_score_v2')
        sp = score(name)
        tp = tile(name)
        job(prefix+'-tile-'+arm, [PYTHON, '-m', MODULE+'.tile_retrieval', sp], seconds=600,
            threads=4, memory=12, disk=.04, outputs=[tp], dependencies=[sp], priority=34)
        ex = ROOT/'reports/source-excess'/name/(method+'.json')
        job(prefix+'-excess-'+arm, [PYTHON, '-m', MODULE+'.source_excess', sp, ex], seconds=300,
            threads=2, memory=8, disk=.01, outputs=[ex], dependencies=[sp], priority=34)
        source = ROOT/'data/density/openalex-denseon/proj_8m-prefix4000000/complete.json'
        dr = ROOT/'registrations/density'/(name+'.json')
        density = ROOT/'reports/density'/(name+'.json')
        job(prefix+'-density-admit-'+arm, [PYTHON, '-m', MODULE+'.density_stage', fit, source, dr, density],
            seconds=120, threads=1, memory=2, disk=.01, outputs=[dr], dependencies=[fit, source], priority=35)
        job(prefix+'-density-'+arm, [PYTHON, '-m', MODULE+'.density_map', dr], seconds=600,
            threads=4, memory=6, disk=.01, outputs=[density], dependencies=[dr], priority=36)
        pool = ROOT/'reports/density-anchor-policy'/(name+'.json')
        job(prefix+'-pool-'+arm, [PYTHON, '-m', MODULE+'.density_pool_check', density, pool], seconds=120,
            threads=1, memory=2, disk=.01, outputs=[pool], dependencies=[density], priority=37)
        for label, module, output, memory in [('shape', 'density_shape', shape_output(density), 8),
                                             ('tissue', 'map_tissue', tissue_output(density), 6)]:
            job(prefix+'-'+label+'-'+arm, [PYTHON, '-m', MODULE+'.'+module, 'run', density], seconds=600,
                threads=4, memory=memory, disk=.01, outputs=[output], dependencies=[density], priority=96 if label == 'shape' else 97)
        tissue = tissue_output(density)
        jid = 'map-tissue-mass-'+hashlib.sha256(str(tissue).encode()).hexdigest()[:20]
        job(jid, [PYTHON, '-m', MODULE+'.map_tissue_mass_v2', 'run', tissue], seconds=300,
            threads=2, memory=4, disk=.01, outputs=[mass_output(tissue)],
            dependencies=[tissue, ROOT/'reports/map-tissue-mass-qualification-v2.json'], priority=98)
        deps.extend([tp, tile(metis['names'][arm]), compare('vs-metis-'+arm, score(metis['names'][arm]), {arm: sp})])
    deps.append(compare('parent-comparison', score(parent['name']), {arm: score(name) for arm, name in names.items()}))
    job(prefix+'-gate', [PYTHON, '-m', MODULE+'.adaptive_pagerank_scale_readout'], seconds=300,
        threads=2, memory=6, disk=.02, outputs=[ROOT/'reports/round06-pagerank-4m-gate-v1.json'], dependencies=deps, priority=33)
    for p in (ROOT/'queue').glob(prefix+'*.json'):
        validate(read(read(p)['job']['path']), read(ROOT/'campaign.json'))
    print('Matched4M PageRank transfer staged', selected, flush=True)


if __name__ == '__main__':
    run()
