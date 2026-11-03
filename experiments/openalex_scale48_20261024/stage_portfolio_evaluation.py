"""Evaluate only the portfolio arms that passed their frozen source-only gate."""
from .common import *
from .stage_benchmarks import job
from .enqueue_reference import run as queries
from .scheduler_phase_v3 import validate
from .density_shape import output as shape_output
from .map_tissue import output as tissue_output
from .map_tissue_mass_v2 import output as mass_output
import sys


def stage():
    rp=ROOT/'registrations/round07-source-portfolio-v1.json';reg=read(rp)
    probe=Path(reg['output']);result=read(probe);assert result['status']=='complete'
    eligible=[a['arm'] for a in result['arms'] if a['proxy_admission_passed']]
    assert eligible
    metis=read(ROOT/'registrations/round03-reference-best-basis-v1.json')
    pagerank=read(ROOT/'registrations/round06-pagerank-best-basis-v1.json')
    ep=ROOT/'registrations/round07-portfolio-evaluation-v1.json'
    immutable(ep,dict(status='registered',parent_registration=bind(rp),probe=bind(probe),eligible_arms=eligible,
        metis_names=metis['names'],pagerank_names=pagerank['names'],
        inherited_parent_gate=reg['downstream_gate'],
        additional_transfer_gate='Also require at least1% lower mean query loading than the better single-family loading at the matched loss budget,pairedB15 lower>=-.002 andB2000 lower>=-.005 versus that family,andmean source-coverage loss<=.02. Frozen before any portfolio query outcome.',
        evaluation='All three inherited independent query predictors are scored;geometric placement is the registered primary comparison. Both passing source arms are retained,withdensity,source excess,tile tails,correctedfog andcollapse.',
        materializer=bind(Path(__file__).with_name('portfolio_materialize.py')),
        query_finish_core=bind(Path(__file__).with_name('adaptive_reference_finish.py')),
        source=bind(Path(__file__)),registered_utc=now()))
    qual=ROOT/'reports/portfolio-materialize-qualification-v1.json'
    job('r07-portfolio-materialize-qualification',[PYTHON,'-m',MODULE+'.portfolio_materialize','qualify'],
        seconds=120,threads=1,memory=2,disk=.01,outputs=[qual],dependencies=[ep],priority=85)
    parent=read(reg['parent']['path'])['name'];method='querygeometry_source15_r1';panel='heldout-1000000'
    def score(name):return ROOT/'scores'/name/method/panel/'summary.json'
    def tile(name):return ROOT/'tile-scores'/name/method/panel/'summary.json'
    deps=[tile(parent)];candidates={}
    def compare(tag,control,candidates):
        cr=ROOT/'registrations'/('round07-portfolio-'+tag+'-v1.json');out=ROOT/'reports'/cr.name
        immutable(cr,dict(control=str(control),candidates={k:str(v) for k,v in candidates.items()},
                          output=str(out),parent_registration=bind(ep)))
        job('r07-portfolio-'+tag,[PYTHON,'-m',MODULE+'.reference_comparison',cr],seconds=300,threads=2,memory=6,
            disk=.02,outputs=[out],dependencies=[control,*candidates.values()],priority=88)
        return out
    for arm in eligible:
        name=reg['names'][arm];draft=ROOT/'data/adaptive-reference-drafts'/name/'draft.json';fit=ROOT/'fits'/name/'fit.json'
        job('r07-portfolio-materialize-'+arm,[PYTHON,'-m',MODULE+'.portfolio_materialize','run',arm],fit=True,
            seconds=300,threads=1,memory=4,disk=.08,outputs=[draft],dependencies=[qual,ep],priority=86)
        job('r07-portfolio-finish-'+arm,[PYTHON,'-m',MODULE+'.adaptive_reference_finish',rp,arm],gpu=True,
            seconds=300,threads=4,memory=12,disk=.15,outputs=[fit],dependencies=[draft],priority=76)
        queries(name,'r07-portfolio-'+arm,'reference_score_v2')
        sp=score(name);candidates[arm]=sp;tp=tile(name);deps.append(tp)
        job('r07-portfolio-tile-'+arm,[PYTHON,'-m',MODULE+'.tile_retrieval',sp],seconds=300,threads=4,memory=6,
            disk=.04,outputs=[tp],dependencies=[sp],priority=88)
        excess=ROOT/'reports/source-excess'/name/(method+'.json')
        job('r07-portfolio-excess-'+arm,[PYTHON,'-m',MODULE+'.source_excess',sp,excess],seconds=300,threads=2,memory=8,
            disk=.01,outputs=[excess],dependencies=[sp],priority=88)
        source=ROOT/'data/density/openalex-denseon/ref_heldout-prefix1000000/complete.json'
        dr=ROOT/'registrations/density'/(name+'.json');density=ROOT/'reports/density'/(name+'.json')
        job('r07-portfolio-density-admit-'+arm,[PYTHON,'-m',MODULE+'.density_stage',fit,source,dr,density],
            seconds=120,threads=1,memory=2,disk=.01,outputs=[dr],dependencies=[fit,source],priority=89)
        job('r07-portfolio-density-'+arm,[PYTHON,'-m',MODULE+'.density_map',dr],seconds=300,threads=4,memory=6,
            disk=.01,outputs=[density],dependencies=[dr],priority=90)
        pool=ROOT/'reports/density-anchor-policy'/(name+'.json')
        job('r07-portfolio-density-pool-'+arm,[PYTHON,'-m',MODULE+'.density_pool_check',density,pool],seconds=120,
            threads=1,memory=2,disk=.01,outputs=[pool],dependencies=[density],priority=91)
        for label,module,out,mem in [('shape','density_shape',shape_output(density),8),('tissue','map_tissue',tissue_output(density),6)]:
            job('r07-portfolio-'+label+'-'+arm,[PYTHON,'-m',MODULE+'.'+module,'run',density],seconds=600,threads=4,memory=mem,
                disk=.01,outputs=[out],dependencies=[density],priority=96 if label=='shape' else 97)
        tissue=tissue_output(density);jid='map-tissue-mass-'+hashlib.sha256(str(tissue).encode()).hexdigest()[:20]
        job(jid,[PYTHON,'-m',MODULE+'.map_tissue_mass_v2','run',tissue],seconds=300,threads=2,memory=4,disk=.01,
            outputs=[mass_output(tissue)],dependencies=[tissue,ROOT/'reports/map-tissue-mass-qualification-v2.json'],priority=98)
        for family,prior in [('metis',metis),('pagerank',pagerank)]:
            deps.append(compare('vs-'+family+'-'+arm,score(prior['names'][arm]),{arm:sp}));deps.append(tile(prior['names'][arm]))
    deps.append(compare('parent-comparison',score(parent),candidates))
    job('r07-portfolio-readout',[PYTHON,'-m',MODULE+'.portfolio_readout'],seconds=300,threads=2,memory=6,disk=.02,
        outputs=[ROOT/'reports/round07-portfolio-gate-v1.json'],dependencies=deps,priority=88)
    for p in (ROOT/'queue').glob('r07-*.json'):
        item=read(p);validate(read(item['job']['path']),read(ROOT/'campaign.json'))
    print('Portfolio query evaluations staged behindcanonicalfits',eligible,flush=True)


if __name__=='__main__':
    stage()
