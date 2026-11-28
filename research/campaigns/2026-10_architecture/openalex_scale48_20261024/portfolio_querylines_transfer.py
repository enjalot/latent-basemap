"""Matched transfer of the qualified rank-region inserter to adaptive maps.

No placement, reference fitting, scoring or bootstrap numerical core changes.
The two-by-two contrast distinguishes combining methods from a new fit.
"""
from .common import *
from .stage_benchmarks import job
from experiments.openalex_windows_20261024.scale_readout import load, array
from experiments.benchmark_20261019.review_development_reports import bootstrap
import numpy as np
import sys


QUAL = ROOT / 'reports/portfolio-querylines-transfer-qualification-v1.json'
PRIMARY = 'querylines8_s2'
METHODS = ['querylines8_s1', PRIMARY]
GEOMETRY = 'querygeometry_source15_r1'
ARMS = ['b0005', 'b0010']
CORES = ['query_lines', 'query_lines_core', 'reference_query_extension_score_v2',
         'reference_comparison', 'tile_retrieval', 'source_excess']


def paths(n):
    tag = str(n // 1000000) + 'm'
    prefix = 'portfolio-querylines-transfer-' + tag
    return (tag, prefix, ROOT / 'registrations' / (prefix + '-v1.json'),
            ROOT / 'reports' / (prefix + '-gate-v1.json'))


def gates(own_ci, parent_ci, loading_ratio, coverage_difference):
    insertion = own_ci[0][0] > 0 and own_ci[2][0] >= -.005
    hierarchy = (loading_ratio <= .95 and coverage_difference >= -.02 and
                 parent_ci[0][0] >= -.002 and parent_ci[2][0] >= -.005)
    return bool(insertion), bool(hierarchy), bool(insertion and hierarchy)


def qualify():
    q = ROOT / 'reports/query-lines-qualification-v1.json'
    prior = read(q)
    assert prior['status'] == 'passed'
    assert prior['core'] == bind(Path(__file__).with_name('query_lines_core.py'))
    ci = [[.0001, .001]] * 6
    assert gates(ci, ci, .95, -.02) == (True, True, True)
    a = [list(v) for v in ci]; a[0][0] = 0
    assert gates(a, ci, .9, 0) == (False, True, False)
    for axis, boundary in [(0, -.002), (2, -.005)]:
        a = [list(v) for v in ci]; a[axis][0] = boundary
        assert gates(ci, a, .9, 0)[2]
        a[axis][0] = np.nextafter(boundary, -np.inf)
        assert not gates(ci, a, .9, 0)[2]
    assert not gates(ci, ci, np.nextafter(.95, np.inf), 0)[2]
    assert not gates(ci, ci, .9, np.nextafter(-.02, -np.inf))[2]
    from .reference_queries import context
    witnesses = []
    for n in [1000000, 4000000]:
        tag, _, _, _ = paths(n)
        source = ROOT / 'registrations' / ('round07-source-portfolio' +
                                          ('' if n == 1000000 else '-4m') + '-v1.json')
        for arm in ARMS:
            name = read(source)['names'][arm]
            _, _, fp, fit, partition, world, anchors = context(name)
            assert fit['reference_count'] == len(world) == n and world.shape[1] == 2
            prep = ROOT / 'data/reference-only-queries' / name / 'complete.json'
            assert read(prep)['fit'] == bind(fp)
            owner = np.load(partition['owner']['path'])
            assert (owner[anchors] == owner[n:, None]).all()
            for method in [GEOMETRY, 'micro_source10']:
                p = ROOT / 'placements' / name / method / 'dev_queries.00000000-4096.json'
                d = read(p)
                assert d['fit'] == bind(fp) and d['bitwise_independent_requests']
            assert not any((ROOT / 'placements' / name / m).exists() for m in METHODS)
            witnesses.append(dict(scale=tag, arm=arm, fit=bind(fp), preparation=bind(prep)))
    immutable(QUAL, dict(status='passed', original_inserter_qualification=bind(q),
        matched_existing_adaptive_contexts=witnesses,
        every_source_positive_in_query_owner=True,
        all_original_numerical_cores_reused_without_changes=True,
        gate_boundaries_and_primary_checkpoint_frozen=True,
        cores=[bind(Path(__file__).with_name(x + '.py')) for x in CORES],
        source=bind(Path(__file__)), completed_utc=now()))


def stage(count):
    n = int(count); assert n in [1000000, 4000000]
    tag, prefix, rp, output = paths(n)
    qualification = read(QUAL)
    assert qualification['status'] == 'passed' and qualification['source'] == bind(Path(__file__))
    for binding in qualification['cores']:
        assert bind(binding['path']) == binding
    arms = ARMS
    admission = None
    if n == 4000000:
        prior_gate = paths(1000000)[3]; prior = read(prior_gate)
        assert prior['status'] == 'complete'
        arms = [r['arm'] for r in prior['records'] if r['advance_to_4m']]
        admission = bind(prior_gate)
    source = ROOT / 'registrations' / ('round07-source-portfolio' +
                                      ('' if n == 1000000 else '-4m') + '-v1.json')
    names = read(source)['names']
    parent = f'reference{tag}-N2-fixed512-cold1000-fermi-u65536-s42'
    panel = 'heldout-1000000' if n == 1000000 else 'projection-4000000'
    immutable(rp, dict(status='registered' if arms else 'closed_no_eligible_arms',
        question='Does the previously qualified rank-region query placement compose with the adaptive METIS/PageRank portfolio?',
        primary_method=PRIMARY, secondary_method=METHODS[0], arms=arms, names=names,
        parent_name=parent, panel=panel, reference_count=n, qualification=bind(QUAL),
        adaptive_source_registration=bind(source), admission=admission,
        selection='Primary two-sweep placement only: paired B15 lower>0 and B2000 lower>=-.005 versus the same adaptive geometry; plus loading ratio<=.95,coverage loss<=.02,B15 lower>=-.002 and B2000 lower>=-.005 versus the fixed-parent map with the same two-sweep placement. Report both checkpoints and every six-budget result; no best-checkpoint selection.',
        scaling='1M selection uses heldout references; 4M transfer uses projection references. Same2M source support and original512owners. Not a nested population law or actual4M support fit.',
        interpretation='Composition/transfer of two already qualified methods, not a new numerical algorithm. Two-by-two interaction estimates use the same queries and references at each scale. Independent public-dev queries; pointwise intervals do not adjust for earlier method selection.',
        related_literature='Reuses the order-k Voronoi rank-region adaptation in round04 and best-basis adaptive hierarchy in round07; fixed references, independent queries, unchanged owner containment.',
        method_registrations=[bind(ROOT/'registrations/round04-query-lines-v1.json'), bind(source)],
        density='Reference density,shape andtissue are identical to each adaptive geometry control. Query geometry,region purity,retrieval,FFR,excess andtile diagnostics are recomputed.',
        no_automatic_8m_transfer=True, protected_roles_opened=False,
        cores=qualification['cores'], source=bind(Path(__file__)), registered_utc=now()))
    if not arms:
        immutable(output, dict(status='complete', records=[], registration=bind(rp),
            reason='Neither primary1M composition passes all predeclared gates.', completed_utc=now()))
        print('No eligible4M portfolio/queryline transfers.'); return
    dependencies = []
    for arm in arms:
        name = names[arm]; fp = ROOT / 'fits' / name / 'fit.json'
        base = ROOT / 'scores' / name / GEOMETRY / panel / 'summary.json'
        parent_score = ROOT / 'scores' / parent / PRIMARY / panel / 'summary.json'
        armreg = ROOT / 'registrations' / (prefix + '-' + arm + '-placement-v1.json')
        immutable(armreg, dict(parent_name=name, parent_fit=bind(fp), query_methods=METHODS,
            qualification=qualification['original_inserter_qualification'],
            transfer_registration=bind(rp), workers=4, reference_count=n,
            source=bind(Path(__file__)), registered_utc=now()))
        placements = [ROOT/'placements'/name/m/'dev_queries.00000000-4096.json' for m in METHODS]
        job(prefix+'-'+arm+'-place', [PYTHON,'-m',MODULE+'.query_lines',armreg],
            seconds=300, threads=4, memory=8, disk=.02, outputs=placements,
            dependencies=[rp, QUAL, base], priority=38)
        scores = {}
        for method, placement in zip(METHODS, placements):
            score = ROOT/'scores'/name/method/panel/'summary.json'; scores[method] = str(score)
            job(prefix+'-'+arm+'-'+method+'-score',
                [PYTHON,'-m',MODULE+'.reference_query_extension_score_v2',armreg,name,method],
                gpu=True,seconds=300,threads=4,memory=16 if n==4000000 else 8,disk=.03,
                outputs=[score],dependencies=[placement],priority=23)
            ex=ROOT/'reports/source-excess'/name/(method+'.json')
            job(prefix+'-'+arm+'-'+method+'-excess',[PYTHON,'-m',MODULE+'.source_excess',score,ex],
                seconds=300,threads=2,memory=8,disk=.01,outputs=[ex],dependencies=[score],priority=31)
            tile=ROOT/'tile-scores'/name/method/panel/'summary.json'
            job(prefix+'-'+arm+'-'+method+'-tile',[PYTHON,'-m',MODULE+'.tile_retrieval',score],
                seconds=600,threads=4,memory=12 if n==4000000 else 6,disk=.03,
                outputs=[tile],dependencies=[score],priority=32)
            dependencies.extend([score, ex, tile])
        for label, control in [('own',base),('parent',parent_score)]:
            cr=ROOT/'registrations'/(prefix+'-'+arm+'-vs-'+label+'-v1.json')
            cp=ROOT/'reports'/cr.name
            immutable(cr,dict(control=str(control),candidates=scores,output=str(cp),parent_registration=bind(rp)))
            job(prefix+'-'+arm+'-vs-'+label,[PYTHON,'-m',MODULE+'.reference_comparison',cr],
                seconds=300,threads=2,memory=6,disk=.02,outputs=[cp],
                dependencies=[control,*scores.values()],priority=30)
            dependencies.append(cp)
    job(prefix+'-readout',[PYTHON,'-m',MODULE+'.portfolio_querylines_transfer','readout',str(n)],
        seconds=300,threads=2,memory=6,disk=.02,outputs=[output],dependencies=dependencies,priority=33)
    if n == 1000000:
        future = paths(4000000)
        job(future[1]+'-admission',[PYTHON,'-m',MODULE+'.portfolio_querylines_transfer','stage','4000000'],
            seconds=180,threads=1,memory=2,disk=.02,outputs=[future[2]],
            dependencies=[output],priority=33)
    print('Staged',tag,arms,flush=True)


def readout(count):
    n=int(count);tag,prefix,rp,output=paths(n);reg=read(rp);panel=reg['panel']
    gb=read(ROOT/'registrations/public-dev-metadata-v1.json')['datasets']['openalex-denseon']['groups']
    assert bind(gb['path'])==gb; groups=np.load(gb['path'])
    def tile(name,method):
        p=ROOT/'tile-scores'/name/method/panel/'summary.json';d=read(p)
        assert d['status']=='complete'
        return p,d,{k:array(d['arrays'][k]) for k in ['eligible_reference_count','coverage']}
    parent=reg['parent_name']; pt,p,pa=tile(parent,PRIMARY)
    ps,psa=load(ROOT/'scores'/parent/PRIMARY/panel/'summary.json')
    pg,pga=load(ROOT/'scores'/parent/GEOMETRY/panel/'summary.json')
    records=[]
    for arm in reg['arms']:
        name=reg['names'][arm];tp,t,ta=tile(name,PRIMARY);_,own_tile,own_arrays=tile(name,GEOMETRY)
        for key in ta:np.testing.assert_array_equal(ta[key],own_arrays[key])
        own_path=ROOT/'reports'/(prefix+'-'+arm+'-vs-own-v1.json')
        parent_path=ROOT/'reports'/(prefix+'-'+arm+'-vs-parent-v1.json')
        own=next(r for r in read(own_path)['records'] if r['name']==PRIMARY)
        matched=next(r for r in read(parent_path)['records'] if r['name']==PRIMARY)
        s,a=load(own['score']['path']);g,ga=load(ROOT/'scores'/name/GEOMETRY/panel/'summary.json')
        assert s['reference_coordinates']==g['reference_coordinates']
        for other in [g,ps,pg]:
            for key in ['truth','query_ids_sha256','reference_ids_set_sha256']:
                assert s['identity'][key]==other['identity'][key]
        for other in [ga,psa,pga]:np.testing.assert_array_equal(a['budget_labels'],other['budget_labels'])
        ratio=float(ta['eligible_reference_count'].mean()/pa['eligible_reference_count'].mean())
        dc=ta['coverage']-pa['coverage'];dl=ta['eligible_reference_count']-pa['eligible_reference_count']
        insertion,hierarchy,advance=gates(own['ci95'],matched['ci95'],ratio,float(dc.mean()))
        interaction=(a['recall']-ga['recall'])-(psa['recall']-pga['recall'])
        records.append(dict(arm=arm,primary_method=PRIMARY,own_comparison=bind(own_path),
            parent_comparison=bind(parent_path),primary_own=own,primary_parent=matched,
            tile_report=bind(tp),loading_ratio_to_matched_parent=ratio,
            loading_difference=float(dl.mean()),loading_difference_ci95=bootstrap(dl,groups).tolist(),
            coverage_difference=float(dc.mean()),coverage_difference_ci95=bootstrap(dc,groups).tolist(),
            density_and_tissue_unchanged_from_own_geometry=True,reference_coordinates_exact=g['reference_coordinates'],
            owner_loading_and_coverage_bitwise_unchanged=True,
            placement_by_hierarchy_interaction=interaction.mean(axis=0).tolist(),
            interaction_ci95=[bootstrap(interaction[:,j],groups).tolist() for j in range(6)],
            insertion_gate=insertion,hierarchy_gate=hierarchy,
            **({'advance_to_4m':advance} if n==1000000 else {'four_million_replication_gate':advance})))
    immutable(output,dict(status='complete',registration=bind(rp),records=records,parent_tile=bind(pt),
        budget_labels=a['budget_labels'].tolist(),source=bind(Path(__file__)),
        uncertainty='2000 pairedidentity-family draws; pointwise public-dev contrasts,conditional on selected methods and fixed references; no optimizer-seed or selection adjustment.',
        completed_utc=now()))
    print(tag,[(r['arm'],r['insertion_gate'],r['hierarchy_gate']) for r in records])


if __name__=='__main__':
    {'qualify':qualify,'stage':stage,'readout':readout}[sys.argv[1]](*sys.argv[2:])
