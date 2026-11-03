"""Transfer the two 1M-admitted source portfolios to the matched 4M proposals."""
from .common import *
from .stage_benchmarks import job
from .enqueue_reference import run as queries
from .scheduler_phase_v3 import validate
from . import portfolio_materialize, portfolio_readout
import ast
import inspect
import sys

REG = ROOT/'registrations/round07-source-portfolio-4m-v1.json'
EVAL = ROOT/'registrations/round07-portfolio-evaluation-4m-v1.json'
PROBE = ROOT/'reports/round07-source-portfolio-probe-4m-v1.json'
OUT = ROOT/'reports/round07-portfolio-4m-gate-v1.json'
QUAL = ROOT/'reports/portfolio-scale4m-adapter-qualification-v1.json'


def adapted(module):
    tree = ast.parse(inspect.getsource(module.run))
    replacements = {
        'registrations/round07-source-portfolio-v1.json': str(REG.relative_to(ROOT)),
        'registrations/round07-portfolio-evaluation-v1.json': str(EVAL.relative_to(ROOT)),
        'reports/round07-portfolio-parent-comparison-v1.json': 'reports/round07-portfolio-4m-parent-comparison-v1.json',
        'round07-portfolio-vs-': 'round07-portfolio-4m-vs-',
        'reports/round07-portfolio-gate-v1.json': str(OUT.relative_to(ROOT)),
        'heldout-1000000': 'projection-4000000',
    }
    changed, assertions = [], 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in replacements:
            changed.append(node.value); node.value = replacements[node.value]
        if isinstance(node, ast.Assert) and ast.unparse(node.test) == "decision['proxy_admission_passed']":
            node.test = ast.parse("decision['budget'] == reg['arms'][arm]", mode='eval').body
            assertions += 1
    assert len(changed) == (2 if module is portfolio_materialize else 6)
    assert assertions == (1 if module is portfolio_materialize else 0)
    namespace = dict(module.__dict__)
    exec(compile(ast.fix_missing_locations(tree), module.__file__, 'exec'), namespace)
    return namespace['run'], dict(changed_paths=changed, transferred_arm_admission_assertions=assertions)


def stage():
    oldp = ROOT/'registrations/round07-source-portfolio-v1.json'; old = read(oldp)
    gatep = ROOT/'reports/round07-portfolio-gate-v1.json'; gate = read(gatep)
    assert gate['status'] == 'complete'
    selected = [r['arm'] for r in gate['records'] if r['additional_4m_transfer_gate']]
    assert selected == ['b0005','b0010']
    mp = ROOT/'registrations/round03-reference-best-basis-4m-v1.json'; metis = read(mp)
    pp = ROOT/'registrations/round06-pagerank-best-basis-4m-v1.json'; pagerank = read(pp)
    assert metis['parent'] == pagerank['parent'] and metis['graph'] == pagerank['graph']
    parent = read(metis['parent']['path']); assert parent['reference_count'] == 4000000
    proofs = {name: adapted(module)[1] for name, module in [('materialize',portfolio_materialize),('readout',portfolio_readout)]}
    immutable(QUAL, dict(status='passed', adapter_replacements=proofs,
        numerical_materializer_unchanged=True, paired_readout_arithmetic_unchanged=True,
        materializer_core=bind(portfolio_materialize.__file__), readout_core=bind(portfolio_readout.__file__),
        original_materializer_qualification=bind(ROOT/'reports/portfolio-materialize-qualification-v1.json'),
        arm_selection='Both1M-passingarms are evaluated at4M regardless of their observed4M proxy gain;the proxy remains reported,with unchanged budget and allocator.',
        source=bind(Path(__file__)), completed_utc=now()))
    immutable(REG, dict(old, parent=metis['parent'], reference_count=4000000,
        arms={a:old['arms'][a] for a in selected}, names={a:parent['name']+'-portfolio-'+a+'-d2' for a in selected},
        query_methods=metis['query_methods'],
        statistics={family:bind(ROOT/'data'/folder/parent['name']/'complete.json') for family,folder in
                    [('metis','adaptive-reference'),('pagerank','adaptive-pagerank')]},
        source_registration=bind(mp), predecessor=bind(oldp), advancement_evidence=bind(gatep),
        matched_metis_registration=bind(mp), matched_pagerank_registration=bind(pp),
        adapter_qualification=bind(QUAL), output=str(PROBE),
        transfer_policy='Both1M-passing budgets are frozen before observing4M portfolio outcomes. Reuse4M METIS andPageRank proposals,unchanged loss quantization and deterministic allocator. Evaluate both even if4M source-only additional loading gain is below1%;do not reselect budget from4M results.',
        evaluation_policy='All three inherited independent query predictors;geometric placement primary. Report six recall/FFR budgets,source excess,loading/coverage,tails,density,corrected fog,collapse,broad geometry andregion agreement. Reapply the original parent andmatched-family guards descriptively;no automatic8M advance.',
        resource_policy='CPU-only selection andmaterialization;bounded4M finish andindependent query scoring underthe same scheduler. No new candidate fitting.',
        source=bind(Path(__file__)), registered_utc=now()))
    job('r07-portfolio-4m-probe',[PYTHON,'-m',MODULE+'.portfolio_probe','run',REG],fit=True,
        seconds=300,threads=1,memory=4,disk=.03,outputs=[PROBE],dependencies=[REG,QUAL],priority=33)
    job('r07-portfolio-4m-stage-evaluation',[PYTHON,'-m',MODULE+'.portfolio_scale4m','stage_evaluation'],
        seconds=120,threads=1,memory=2,disk=.02,outputs=[EVAL],dependencies=[PROBE],priority=33)
    for identifier in ['r07-portfolio-4m-probe','r07-portfolio-4m-stage-evaluation']:
        validate(read(ROOT/'specs'/(identifier+'.job.json')),read(ROOT/'campaign.json'))
    print('Two frozen portfolio policies admitted for4M transfer.',flush=True)


def stage_evaluation():
    from .density_shape import output as shape_output
    from .map_tissue import output as tissue_output
    from .map_tissue_mass_v2 import output as mass_output
    reg=read(REG);assert read(PROBE)['status']=='complete'
    metis=read(reg['matched_metis_registration']['path']);pagerank=read(reg['matched_pagerank_registration']['path'])
    immutable(EVAL,dict(status='registered',parent_registration=bind(REG),probe=bind(PROBE),
        eligible_arms=list(reg['arms']),metis_names=metis['names'],pagerank_names=pagerank['names'],
        inherited_evaluation_policy=reg['evaluation_policy'],advancement_evidence=reg['advancement_evidence'],
        selected_from_1m_only=True,source=bind(Path(__file__)),registered_utc=now()))
    parent=read(reg['parent']['path'])['name'];method='querygeometry_source15_r1';panel='projection-4000000'
    def score(name):return ROOT/'scores'/name/method/panel/'summary.json'
    def tile(name):return ROOT/'tile-scores'/name/method/panel/'summary.json'
    def compare(tag,control,candidates):
        cr=ROOT/'registrations'/('round07-portfolio-4m-'+tag+'-v1.json');out=ROOT/'reports'/cr.name
        immutable(cr,dict(control=str(control),candidates={k:str(v) for k,v in candidates.items()},output=str(out),parent_registration=bind(EVAL)))
        job('r07-portfolio-4m-'+tag,[PYTHON,'-m',MODULE+'.reference_comparison',cr],seconds=300,threads=2,memory=6,
            disk=.02,outputs=[out],dependencies=[control,*candidates.values()],priority=35)
        return out
    deps=[tile(parent)];candidates={}
    for arm,name in reg['names'].items():
        prefix='r07-portfolio-4m-'+arm;draft=ROOT/'data/adaptive-reference-drafts'/name/'draft.json';fit=ROOT/'fits'/name/'fit.json'
        job(prefix+'-materialize',[PYTHON,'-m',MODULE+'.portfolio_scale4m','materialize',arm],fit=True,
            seconds=300,threads=1,memory=6,disk=.3,outputs=[draft],dependencies=[EVAL,QUAL],priority=34)
        job(prefix+'-finish',[PYTHON,'-m',MODULE+'.adaptive_reference_finish',REG,arm],gpu=True,
            seconds=600,threads=4,memory=32,disk=.3,outputs=[fit],dependencies=[draft],priority=56)
        queries(name,prefix,'reference_score_v2')
        sp=score(name);tp=tile(name);candidates[arm]=sp;deps.append(tp)
        job(prefix+'-tile',[PYTHON,'-m',MODULE+'.tile_retrieval',sp],seconds=600,threads=4,memory=12,
            disk=.04,outputs=[tp],dependencies=[sp],priority=35)
        excess=ROOT/'reports/source-excess'/name/(method+'.json')
        job(prefix+'-excess',[PYTHON,'-m',MODULE+'.source_excess',sp,excess],seconds=300,threads=2,memory=8,
            disk=.01,outputs=[excess],dependencies=[sp],priority=35)
        source=ROOT/'data/density/openalex-denseon/proj_8m-prefix4000000/complete.json'
        dr=ROOT/'registrations/density'/(name+'.json');density=ROOT/'reports/density'/(name+'.json')
        job(prefix+'-density-admit',[PYTHON,'-m',MODULE+'.density_stage',fit,source,dr,density],
            seconds=120,threads=1,memory=2,disk=.01,outputs=[dr],dependencies=[fit,source],priority=36)
        job(prefix+'-density',[PYTHON,'-m',MODULE+'.density_map',dr],seconds=600,threads=4,memory=6,
            disk=.01,outputs=[density],dependencies=[dr],priority=37)
        pool=ROOT/'reports/density-anchor-policy'/(name+'.json')
        job(prefix+'-pool',[PYTHON,'-m',MODULE+'.density_pool_check',density,pool],seconds=120,threads=1,memory=2,
            disk=.01,outputs=[pool],dependencies=[density],priority=38)
        for label,module,out,mem in [('shape','density_shape',shape_output(density),8),('tissue','map_tissue',tissue_output(density),6)]:
            job(prefix+'-'+label,[PYTHON,'-m',MODULE+'.'+module,'run',density],seconds=600,threads=4,memory=mem,
                disk=.01,outputs=[out],dependencies=[density],priority=96 if label=='shape' else 97)
        tissue=tissue_output(density);jid='map-tissue-mass-'+hashlib.sha256(str(tissue).encode()).hexdigest()[:20]
        job(jid,[PYTHON,'-m',MODULE+'.map_tissue_mass_v2','run',tissue],seconds=300,threads=2,memory=4,disk=.01,
            outputs=[mass_output(tissue)],dependencies=[tissue,ROOT/'reports/map-tissue-mass-qualification-v2.json'],priority=98)
        for family,prior in [('metis',metis),('pagerank',pagerank)]:
            deps.extend([tile(prior['names'][arm]),compare('vs-'+family+'-'+arm,score(prior['names'][arm]),{arm:sp})])
    deps.append(compare('parent-comparison',score(parent),candidates))
    job('r07-portfolio-4m-readout',[PYTHON,'-m',MODULE+'.portfolio_scale4m','readout'],seconds=300,
        threads=2,memory=6,disk=.02,outputs=[OUT],dependencies=deps,priority=35)
    for p in (ROOT/'queue').glob('r07-portfolio-4m-*.json'):
        validate(read(read(p)['job']['path']),read(ROOT/'campaign.json'))
    print('Both4M portfolio evaluations staged with parent,METIS,PageRank anddiagnostics.',flush=True)


def materialize(arm):
    q=read(QUAL)
    assert q['source']==bind(Path(__file__)) and q['materializer_core']==bind(portfolio_materialize.__file__)
    adapted(portfolio_materialize)[0](arm)


def readout():
    q=read(QUAL)
    assert q['source']==bind(Path(__file__)) and q['readout_core']==bind(portfolio_readout.__file__)
    adapted(portfolio_readout)[0]()


if __name__=='__main__':
    {'stage':stage,'stage_evaluation':stage_evaluation,'materialize':materialize,'readout':readout}[sys.argv[1]](*sys.argv[2:])
