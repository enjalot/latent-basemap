"""Reuse the fixed broad-geometry, region-purity and budget-profile diagnostics."""
from .common import *
from . import negative_window_refinement as experiment
from . import negative_window_evaluation as evaluation
from . import global_structure_maps as geometry
from . import region_purity_maps as purity
from . import metric_profiles
from .stage_benchmarks import job
import sys


REG=ROOT/'registrations/round16-negative-window-diagnostics-v1.json'


def paths(rows,arm):
    base=evaluation.OUT/str(rows)/arm
    return dict(score=base/'summary.json',geometry=base/'global-structure.json',purity=base/'region-purity.json',
        geometry_registration=base/'global-structure-registration.json',purity_registration=base/'region-purity-registration.json',
        profile=ROOT/'reports/metric-profiles'/base.relative_to(ROOT)/'profile.json')


def admit(rows,arm):
    rows=int(rows);r=read(REG);assert r['source']==bind(Path(__file__))
    for b in r['numerical_producers']:assert bind(b['path'])==b
    ps=paths(rows,arm);s=read(ps['score']);assert s['status']=='complete' and s['registration']==bind(evaluation.REG)
    assert s['scalar_ranks_and_top15_passed'] and not s['sealed_test_opened'] and s['reference_count']==1000000
    i=s['identity'];assert i['training_rows']==rows and i['model']==f'r16-{rows}-{arm}' and i['dataset']=='jina-fineweb-en'
    for b in s['query_coordinates']+s['reference_coordinates']:assert bind(b['path'])==b
    shared=dict(status='registered',score=bind(ps['score']),dataset='jina-fineweb-en',family='restarted_umap_window_diagnostic',
        model=i['model'],placement=i['placement'],training_support_rows=rows,reference_fitted_rows=0,
        reference_panel='ref-heldout',reference_count=1000000,reference_role='ref_heldout',
        full_query_ids_sha256=i['query_ids_sha256'],reference_ids_set_sha256=i['reference_ids_set_sha256'],
        query_coordinates=s['query_coordinates'],reference_coordinates=s['reference_coordinates'],fit=i['fit'],
        score_validation=None,experiment_diagnostic_admission=bind(REG),registered_utc=now())
    immutable(ps['geometry_registration'],dict(shared,source_views=dict(whole_reference=str(geometry.source_output('jina-fineweb-en','ref_heldout',1000000))),
        output=str(ps['geometry']),registration=bind(geometry.REG),source=bind(geometry.__file__)))
    immutable(ps['purity_registration'],dict(shared,source_agreement=str(purity.BASE/'jina-fineweb-en/ref_heldout/complete.json'),
        output=str(ps['purity']),registration=bind(purity.REG),source=bind(purity.__file__)))
    metric_profiles.profile(ps['score'])


def stage():
    assert read(evaluation.REG)['source']==bind(evaluation.__file__)
    conditions=read(experiment.REG)['conditions'];producers=[bind(m.__file__) for m in [geometry,purity,metric_profiles]]
    for c in conditions:
        n,a=c['rows'],c['arm'];key=f'{n}-{a}';p=paths(n,a)
        job('r16-diagnostics-admit-'+key,[PYTHON,'-m',MODULE+'.negative_window_diagnostics','admit',n,a],seconds=120,threads=1,memory=2,disk=.01,
            outputs=[p['geometry_registration'],p['purity_registration'],p['profile']],dependencies=[REG,p['score']],priority=90)
        job('r16-broad-geometry-'+key,[PYTHON,'-m',MODULE+'.global_structure_maps','run',p['geometry_registration']],seconds=120,threads=2,memory=3,disk=.01,
            outputs=[p['geometry']],dependencies=[p['geometry_registration'],geometry.source_output('jina-fineweb-en','ref_heldout',1000000)],priority=92)
        job('r16-region-purity-'+key,[PYTHON,'-m',MODULE+'.region_purity_maps','run',p['purity_registration']],seconds=600,threads=2,memory=6,disk=.01,
            outputs=[p['purity']],dependencies=[p['purity_registration'],purity.BASE/'jina-fineweb-en/ref_heldout/complete.json'],priority=94)
    immutable(REG,dict(status='registered',source=bind(Path(__file__)),experiment=bind(experiment.REG),evaluation=bind(evaluation.REG),
        conditions=conditions,numerical_producers=producers,original_metric_registrations=[bind(geometry.REG),bind(purity.REG)],
        diagnostic_scope='Unchanged fixed source pairs,128query/codebook source-regions andexact saved-rank budget profiles. Numerical metric functions andsource selections are reused. No composite or density-only selection.',
        adapter='Construct the same coordinate/ID-bound per-map registrations as the existing sweep. Each completed exactscore is validated before admission; all original metric-runner checks remain active.',
        protected_roles_opened=False,registered_utc=now()))
    print('R16 broadgeometry,regionpurity andbudgetprofiles admitted',len(conditions))


if __name__=='__main__':{'stage':stage,'admit':admit}[sys.argv[1]](*sys.argv[2:])
