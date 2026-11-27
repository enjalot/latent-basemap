"""Frozen followups and metric coverage for matched actual-support refitting."""
from .common import *
from .stage_benchmarks import job
from .support_reference_transfer import paths, CASES, METHODS, REG as PARENT
import ast
import copy
import inspect
import sys

REG=ROOT/'registrations/matched-support-reference-evaluation-v1.json'
QUAL=ROOT/'reports/matched-support-reference-evaluation-qualification-v1.json'
ARMS={'b0005':.0005,'b0010':.001}
GEOMETRY='querygeometry_source15_r1'
PRIMARY='querylines8_s2'
CORES=['reference_occupancy','reference_queries','reference_geometry','query_lines','query_lines_core',
       'reference_score_v2','reference_query_extension_score_v2','adaptive_reference','adaptive_pagerank',
       'portfolio_probe','portfolio_materialize','adaptive_reference_finish','reference_comparison',
       'tile_retrieval','density_stage','density_map','density_pool_check','density_shape','map_tissue','map_tissue_mass_v2']


def family_paths(c):
    return c['folder']/'portfolio-registration.json',c['folder']/'portfolio-evaluation.json',c['folder']/'portfolio-probe.json'


def materializer(c):
    from . import portfolio_materialize
    rp,ep,_=family_paths(c)
    tree=ast.parse(inspect.getsource(portfolio_materialize.run));changed=[];assertions=0
    replacements={'registrations/round07-source-portfolio-v1.json':str(rp.relative_to(ROOT)),
                  'registrations/round07-portfolio-evaluation-v1.json':str(ep.relative_to(ROOT))}
    for node in ast.walk(tree):
        if isinstance(node,ast.Constant) and isinstance(node.value,str) and node.value in replacements:
            changed.append(node.value);node.value=replacements[node.value]
        if isinstance(node,ast.Assert) and ast.unparse(node.test)=="decision['proxy_admission_passed']":
            node.test=ast.parse("decision['budget'] == reg['arms'][arm]",mode='eval').body;assertions+=1
    assert len(changed)==2 and assertions==1
    namespace=dict(portfolio_materialize.__dict__)
    exec(compile(ast.fix_missing_locations(tree),portfolio_materialize.__file__,'exec'),namespace)
    return namespace['run'],dict(path_replacements=changed,selection_assertions=assertions,
        policy='Both previously admitted budgets are transferred regardless of their new source-only proxy; budget identity remains asserted.')


def qualify():
    sources={name:bind(Path(__file__).with_name(name+'.py')) for name in CORES}
    proofs=[]
    for s,n in CASES:proofs.append(dict(case=paths(s,n)['tag'],proof=materializer(paths(s,n))[1]))
    from . import reference_score_v2
    assert callable(reference_score_v2.run)
    inherited=[]
    for name in ['reference-core-qualification-v1.json','adaptive-reference-qualification-v1.json',
                 'adaptive-pagerank-qualification-v1.json','portfolio-probe-qualification-v1.json',
                 'portfolio-materialize-qualification-v1.json','query-lines-qualification-v1.json']:
        p=ROOT/'reports'/name;assert read(p)['status']=='passed';inherited.append(bind(p))
    for name in ['round07-source-portfolio-v1.json','round07-source-portfolio-4m-v1.json']:
        old=read(ROOT/'registrations'/name)
        assert {a:old['arms'][a] for a in ARMS}==ARMS
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),cores=sources,inherited_qualifications=inherited,
        materializer_path_and_predeclared_transfer_adapters=proofs,
        numerical_materializer_unchanged=True,source_support_and_reference_counts_have_distinct_identity_fields=True,
        completed_utc=now()))


def validate():
    q=read(QUAL);assert q['status']=='passed' and q['source']==bind(Path(__file__))
    for b in q['cores'].values():assert bind(b['path'])==b


def names(c):
    return [c['cold'],c['occupancy'],*[c['occupancy']+'-portfolio-'+a+'-d2' for a in ARMS]]


def stage_queries(name):
    validate();fp=ROOT/'fits'/name/'fit.json';f=read(fp);p=read(f['partition']['path'])
    assert p['source_support_rows'] in [2000000,4000000] and f['reference_count'] in [1000000,4000000]
    assert not f['query_interactions'];panel=f['panel'];prefix='matched-'+name
    pp=ROOT/'data/reference-only-queries'/name/'complete.json'
    placements={m:ROOT/'placements'/name/m/'dev_queries.00000000-4096.json' for m in METHODS}
    job(prefix+'-query-prepare',[PYTHON,'-m',MODULE+'.reference_queries','prepare',name],seconds=300,
        threads=4,memory=4,disk=.03,outputs=[pp],dependencies=[fp,REG,QUAL],priority=34)
    for method in METHODS[:2]:
        job(prefix+'-'+method,[PYTHON,'-m',MODULE+'.reference_queries',method,name],gpu=method.startswith('queryfermi'),
            seconds=180,threads=4,memory=4,disk=.01,outputs=[placements[method]],dependencies=[pp],priority=57 if method.startswith('queryfermi') else 34)
    job(prefix+'-query-geometry',[PYTHON,'-m',MODULE+'.reference_geometry',name],seconds=300,
        threads=4,memory=4,disk=.01,outputs=[placements[GEOMETRY]],dependencies=[pp,*[placements[m] for m in METHODS[:2]]],priority=34)
    lp=ROOT/'registrations/support-reference-querylines'/(name+'.json')
    immutable(lp,dict(parent_name=name,parent_fit=bind(fp),query_methods=METHODS[3:],
        qualification=bind(ROOT/'reports/query-lines-qualification-v1.json'),reference_count=f['reference_count'],
        source_support_rows=p['source_support_rows'],transfer_registration=bind(REG),source=bind(Path(__file__)),registered_utc=now()))
    job(prefix+'-query-lines',[PYTHON,'-m',MODULE+'.query_lines',lp],seconds=600,threads=4,memory=6,disk=.02,
        outputs=[placements[m] for m in METHODS[3:]],dependencies=[placements[GEOMETRY]],priority=34)
    for method in METHODS:
        score=ROOT/'scores'/name/method/panel/'summary.json'
        job(prefix+'-'+method+'-score',[PYTHON,'-m',MODULE+'.support_reference_evaluation','score',name,method],
            gpu=True,seconds=300,threads=4,memory=8,disk=.03,outputs=[score],dependencies=[placements[method]],priority=27)
        tile=ROOT/'tile-scores'/name/method/panel/'summary.json'
        job(prefix+'-'+method+'-tile',[PYTHON,'-m',MODULE+'.tile_retrieval',score],seconds=600,
            threads=4,memory=6 if f['reference_count']==1000000 else 12,disk=.03,outputs=[tile],dependencies=[score],priority=35)
        excess=ROOT/'reports/source-excess'/name/(method+'.json')
        job(prefix+'-'+method+'-excess',[PYTHON,'-m',MODULE+'.source_excess',score,excess],seconds=300,
            threads=2,memory=4,disk=.01,outputs=[excess],dependencies=[score],priority=35)
    from .density_shape import output as shape
    from .map_tissue import output as tissue
    from .map_tissue_mass_v2 import output as mass
    population='ref_heldout' if f['reference_count']==1000000 else 'proj_8m-prefix4000000'
    source=ROOT/'data/density/openalex-denseon'/population/'complete.json';assert source.exists()
    dr=ROOT/'registrations/density'/(name+'.json');density=ROOT/'reports/density'/(name+'.json')
    job(prefix+'-density-admit',[PYTHON,'-m',MODULE+'.density_stage',fp,source,dr,density],seconds=120,
        threads=1,memory=2,disk=.01,outputs=[dr],dependencies=[fp,source],priority=36)
    job(prefix+'-density',[PYTHON,'-m',MODULE+'.density_map',dr],seconds=600,threads=4,memory=6,disk=.01,
        outputs=[density],dependencies=[dr],priority=37)
    pool=ROOT/'reports/density-anchor-policy'/(name+'.json')
    job(prefix+'-density-pool',[PYTHON,'-m',MODULE+'.density_pool_check',density,pool],seconds=120,
        threads=1,memory=2,disk=.01,outputs=[pool],dependencies=[density],priority=38)
    for label,module,out,mem in [('shape','density_shape',shape(density),8),('tissue','map_tissue',tissue(density),6)]:
        job(prefix+'-'+label,[PYTHON,'-m',MODULE+'.'+module,'run',density],seconds=600,threads=4,memory=mem,
            disk=.01,outputs=[out],dependencies=[density],priority=96 if label=='shape' else 97)
    tp=tissue(density); jid='map-tissue-mass-'+hashlib.sha256(str(tp).encode()).hexdigest()[:20]
    job(jid,[PYTHON,'-m',MODULE+'.map_tissue_mass_v2','run',tp],seconds=300,threads=2,memory=4,disk=.01,
        outputs=[mass(tp)],dependencies=[tp,ROOT/'reports/map-tissue-mass-qualification-v2.json'],priority=98)
    out=ROOT/'reports/support-reference-query-admissions'/(name+'.json')
    immutable(out,dict(status='complete',fit=bind(fp),registration=bind(REG),source=bind(Path(__file__)),completed_utc=now()))


def score(name,method):
    from . import reference_score_v2
    validate();fp=ROOT/'fits'/name/'fit.json';fit=read(fp);p=read(fit['partition']['path'])
    assert method in METHODS and p['source_support_rows'] in [2000000,4000000]
    if method in METHODS[3:]:
        lp=ROOT/'registrations/support-reference-querylines'/(name+'.json')
        placement=read(ROOT/'placements'/name/method/'dev_queries.00000000-4096.json')
        assert placement['registration']==bind(lp) and read(lp)['parent_fit']==bind(fp)
    # Keep the exact scorer function and numerical globals. This writer adds
    # axis labels so fitted references cannot be confused with source support.
    def annotated_write(path,value):
        value=dict(value);identity=dict(value['identity'])
        identity.update(source_support_rows=p['source_support_rows'],fitted_reference_count=fit['reference_count'],
            root_hierarchy_recipe='direct512METIS',training_rows_field_semantics='fitted reference rows; source support is source_support_rows')
        value.update(identity=identity,source_support_rows=p['source_support_rows'],
            transfer_registration=bind(REG),score_adapter=bind(Path(__file__)),numerical_scorer_unchanged=True)
        write(path,value)
    namespace=dict(reference_score_v2.run.__globals__);namespace['write']=annotated_write
    from types import FunctionType
    f=FunctionType(reference_score_v2.run.__code__,namespace)
    assert f.__code__ is reference_score_v2.run.__code__
    f(name,method)


def stage_portfolio(support,count):
    validate();c=paths(support,count);parent=ROOT/'fits'/c['occupancy']/'fit.json';fit=read(parent)
    assert fit['reference_count']==c['n'] and fit['source_graph']==bind(c['graph'])
    dependencies=[];statistics={};registrations={}
    for family,oldname,module,folder in [
        ('metis','round03-reference-best-basis-v1.json','adaptive_reference','adaptive-reference'),
        ('pagerank','round06-pagerank-best-basis-v1.json','adaptive_pagerank','adaptive-pagerank')]:
        oldp=ROOT/'registrations'/oldname;old=read(oldp);rp=c['folder']/(family+'-registration.json')
        immutable(rp,dict(old,parent=bind(parent),graph=fit['source_graph'],arms={},names={},workers=4,
            query_methods=METHODS,source_support_rows=c['support']*1000000,reference_count=c['n'],
            only_source_proposals=True,predecessor=bind(oldp),transfer_registration=bind(REG),registered_utc=now()))
        output=ROOT/'data'/folder/c['occupancy']/'complete.json';statistics[family]=str(output);registrations[family]=str(rp)
        job(c['tag']+'-'+family+'-proposals',[PYTHON,'-m',MODULE+'.'+module,rp],fit=True,seconds=600,
            threads=4,memory=4,disk=.35 if c['n']==4000000 else .1,outputs=[output],dependencies=[parent,QUAL],priority=54)
        dependencies.append(output)
    rp,ep,probe=family_paths(c);admission=c['folder']/'portfolio-admission.json'
    job(c['tag']+'-portfolio-admit',[PYTHON,'-m',MODULE+'.support_reference_evaluation','admit_portfolio',support,count],
        seconds=180,threads=1,memory=2,disk=.01,outputs=[rp,admission],dependencies=dependencies,priority=34)
    job(c['tag']+'-portfolio-probe',[PYTHON,'-m',MODULE+'.portfolio_probe','run',rp],fit=True,seconds=300,
        threads=1,memory=4,disk=.02,outputs=[probe],dependencies=[rp,admission],priority=54)
    job(c['tag']+'-portfolio-admit-evaluation',[PYTHON,'-m',MODULE+'.support_reference_evaluation','admit_portfolio_evaluation',support,count],
        seconds=180,threads=1,memory=2,disk=.01,outputs=[ep],dependencies=[probe],priority=34)
    for arm in ARMS:
        name=c['occupancy']+'-portfolio-'+arm+'-d2';draft=ROOT/'data/adaptive-reference-drafts'/name/'draft.json'
        job(c['tag']+'-portfolio-'+arm+'-materialize',[PYTHON,'-m',MODULE+'.support_reference_evaluation','materialize',support,count,arm],
            fit=True,seconds=300,threads=1,memory=4,disk=.15,outputs=[draft],dependencies=[ep],priority=54)
        out=ROOT/'fits'/name/'fit.json'
        job(c['tag']+'-portfolio-'+arm+'-finish',[PYTHON,'-m',MODULE+'.adaptive_reference_finish',rp,arm],
            gpu=True,seconds=600,threads=4,memory=12 if c['n']==1000000 else 32,disk=.15,
            outputs=[out],dependencies=[draft],priority=59)
    done=c['folder']/'portfolio-staged.json'
    immutable(done,dict(status='complete',parent=bind(parent),statistics=statistics,source_registrations=registrations,
        registration=bind(REG),source=bind(Path(__file__)),completed_utc=now()))


def admit_portfolio(support,count):
    validate();c=paths(support,count);rp,ep,probe=family_paths(c)
    parent=ROOT/'fits'/c['occupancy']/'fit.json';oldp=ROOT/'registrations/round07-source-portfolio-v1.json';old=read(oldp)
    statistics={family:bind(ROOT/'data'/folder/c['occupancy']/'complete.json') for family,folder in [('metis','adaptive-reference'),('pagerank','adaptive-pagerank')]}
    for b in statistics.values():assert read(b['path'])['parent_fit']==bind(parent)
    immutable(rp,dict(old,parent=bind(parent),reference_count=c['n'],source_support_rows=c['support']*1000000,
        arms=ARMS,names={a:c['occupancy']+'-portfolio-'+a+'-d2' for a in ARMS},query_methods=METHODS,
        statistics=statistics,source_registration=bind(REG),predecessor=bind(oldp),output=str(probe),
        transfer_policy='Both frozen nonzero budgets are evaluated even if the new source-only proxy is below the historical1% screen.',
        adapter_qualification=bind(QUAL),source=bind(Path(__file__)),registered_utc=now()))
    immutable(c['folder']/'portfolio-admission.json',dict(status='complete',registration=bind(rp),completed_utc=now()))


def admit_portfolio_evaluation(support,count):
    c=paths(support,count);rp,ep,probe=family_paths(c);r=read(probe)
    assert r['status']=='complete' and {a['arm']:a['budget'] for a in r['arms']}==ARMS
    immutable(ep,dict(status='registered',parent_registration=bind(rp),probe=bind(probe),eligible_arms=list(ARMS),
        eligibility='Both methods selected before this matched transfer; no source-proxy or query-outcome reselection.',
        transfer_registration=bind(REG),source=bind(Path(__file__)),registered_utc=now()))


def materialize(support,count,arm):
    validate();assert arm in ARMS;materializer(paths(support,count))[0](arm)


def stage():
    qualify();validate();assert read(PARENT)['status']=='registered'
    immutable(REG,dict(status='registered',source=bind(Path(__file__)),qualification=bind(QUAL),parent_registration=bind(PARENT),
        cases=[paths(s,n)['tag'] for s,n in CASES],arms=ARMS,query_methods=METHODS,primary_method=PRIMARY,
        metrics='Same six-budget exact global source15 retrieval andFFR,source-excess,tile coverage/loading,density/pool/shape/corrected-tissue,broad geometry,purity andcost atallfour cells.',
        scoring_identity='Keep legacy training_rows=fitted reference count explicitly labeled; add separate source_support_rows andfitted_reference_count fields.',
        policy='Allcold,occupancy,andtwoadaptiveportfolios atbothsource-supportsizes andbothreferencepopulations. Bothquerylinecheckpoints retained,no new gate.',
        inherited_numerical_cores=read(QUAL)['cores'],registered_utc=now(),protected_roles_opened=False))
    for support,count in CASES:
        c=paths(support,count);cold=ROOT/'fits'/c['cold']/'fit.json';occ=ROOT/'fits'/c['occupancy']/'fit.json'
        op=c['folder']/'occupancy-registration.json';old=read(ROOT/'registrations/round01-reference-occupancy-1m-v1.json')
        immutable(op,dict(old,parent=str(cold),name=c['occupancy'],batch=64 if count==1000000 else 256,
            panel=c['panel'],source_support_rows=support*1000000,reference_count=count,query_methods=METHODS,
            transfer_registration=bind(REG),registered_utc=now()))
        job(c['tag']+'-occupancy',[PYTHON,'-m',MODULE+'.reference_occupancy',op],gpu=True,fit=True,
            seconds=1800,threads=4,memory=12 if count==1000000 else 32,disk=.15,outputs=[occ],dependencies=[cold,REG,QUAL],priority=57)
        job(c['tag']+'-stage-portfolio',[PYTHON,'-m',MODULE+'.support_reference_evaluation','stage_portfolio',support,count],
            seconds=120,threads=1,memory=2,disk=.01,outputs=[c['folder']/'portfolio-staged.json'],dependencies=[occ],priority=34)
        for name in names(c):
            fp=ROOT/'fits'/name/'fit.json';out=ROOT/'reports/support-reference-query-admissions'/(name+'.json')
            job('matched-'+name+'-stage-queries',[PYTHON,'-m',MODULE+'.support_reference_evaluation','stage_queries',name],
                seconds=180,threads=1,memory=2,disk=.01,outputs=[out],dependencies=[fp,REG,QUAL],priority=34)
    print('All16 matched maps registered with five query predictors and full metric followups.',flush=True)


if __name__=='__main__':
    {'stage':stage,'stage_queries':stage_queries,'score':score,'stage_portfolio':stage_portfolio,
     'admit_portfolio':admit_portfolio,'admit_portfolio_evaluation':admit_portfolio_evaluation,
     'materialize':materialize}[sys.argv[1]](*sys.argv[2:])
