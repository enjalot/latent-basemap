"""Actual4M Wikipedia fits on valid original roles; no fabricated8M projection role."""
from .common import *
from .stage_benchmarks import rebase,job
import copy
import csv


def run():
    from experiments.benchmark_20261019.methods import recipe
    from experiments.benchmark_20261019.native_fit import audit_spec_contract
    c=next(v for v in read(ROOT/'reports/benchmark-matrix-initial-v1.json')['conditions'] if v['dataset']=='minilm-wikipedia-en')
    mp=Path(c['role_manifest']['path']);m=read(mp);assert 'proj_8m' not in m['role_sizes']
    assert m['role_sizes']['train_4m']==m['role_sizes']['proj_4m']==4000000
    old=Path(c['baseline2m_spec']['path']).parent.parent;ds=c['dataset'];root=ROOT/'benchmarks'/ds/'4m';sd=root/'specs';sd.mkdir(parents=True)
    replacements={'train_2m':'train_4m'}
    for key,hashkey in [('role_arrays','role_array_sha256'),('role_id_arrays','role_id_sha256')]:
        paths=[]
        for role in ['train_2m','train_4m']:
            p=Path(m[key][role]);p=p if p.is_absolute() else (mp.parent/p).resolve()
            assert sha(p)==m[hashkey][role];paths.append(str(p))
        replacements[paths[0]]=paths[1];replacements[m[hashkey]['train_2m']]=m[hashkey]['train_4m']
    def rewrite(v):
        if isinstance(v,str):return replacements.get(v,v)
        if isinstance(v,list):return [rewrite(x) for x in v]
        if isinstance(v,dict):return {k:rewrite(x) for k,x in v.items()}
        return v
    specs={}
    for kind in ['gather','graph','fuzzy','N2','U2-d','U2-n60','source_search']:
        s=rewrite(rebase(read(old/'specs'/(kind+'.json')),old,root))
        s['dataset']=s['dataset'].replace('-2m-','-4m-partial-')
        if 'roles' in s:s['roles']['train']['rows']=4000000
        specs[kind]=s
    for method in ['N2','U2-d','U2-n60']:audit_spec_contract(specs[method])
    for kind,s in specs.items():immutable(sd/(kind+('.template.json' if kind in ['N2','source_search'] else '.json')),s)
    gp=root/'materialized/gather_receipt.json';gr=root/'graph/graph_receipt.json';fr=root/'fuzzy/fuzzy_receipt.json'
    job('bench4m-'+ds+'-gather',[PYTHON,REPO/'experiments/benchmark_20261019/gather_role.py',sd/'gather.json'],seconds=1800,threads=2,memory=16,disk=3,outputs=[gp],priority=60)
    job('bench4m-'+ds+'-graph',['/data/latent-basemap/cuml-env/bin/python',REPO/'experiments/benchmark_20261019/graph.py',sd/'graph.json'],gpu=True,seconds=2400,threads=4,memory=32,disk=.6,outputs=[gr],dependencies=[gp],priority=40)
    job('bench4m-'+ds+'-fuzzy',['/data/latent-basemap/umap06dev-env/bin/python',REPO/'experiments/benchmark_20261019/fuzzy_edges.py',sd/'fuzzy.json'],seconds=1200,threads=4,memory=28,disk=1.5,outputs=[fr],dependencies=[gr],priority=40)
    ready=sd/'N2.ready.json'
    job('bench4m-'+ds+'-neural-admission',[PYTHON,'-m',MODULE+'.stage_neural',sd/'N2.template.json',ready],seconds=300,threads=2,memory=8,disk=.01,outputs=[ready],dependencies=[fr],priority=20)
    job('bench4m-'+ds+'-N2',[PYTHON,REPO/'experiments/benchmark_20261019/parametric_fit.py',ready],gpu=True,fit=True,seconds=16000,threads=4,memory=28,disk=1.5,outputs=[root/'N2/complete.json'],dependencies=[ready],priority=70)
    oldjob=read(BENCH/'jobs/openalex-rowwise-u3-d-2m-fit-v3/spec.json');base=read(oldjob['argv'][3]);wrapper=REPO/'experiments/benchmark_20261019/run_umap_scipy_ilp64_v3.py'
    costs=list(csv.DictReader((BENCH/'reports/resource-cost-table-v9/2m-2d-final-v1/candidate-v9.csv').open()))
    oldreview=read(next(r['fit_review_path'] for r in costs if r['dataset']==ds and r['method']=='U2-d' and r['training_rows']=='2000000'))
    role,freeze=oldreview['role_audit'],oldreview['frozen_recipe']
    for method in ['U2-d','U2-n60']:
        sp=sd/(method+'.json');s=specs[method];contract=copy.deepcopy(base)
        contract.update(schema='umap-scipy-ilp64-runtime-contract-v3',fit_spec_path=str(sp),fit_spec_sha256=sha(sp),
            effective_recipe=recipe(method,dimension=2,seed=42,n_epochs=s.get('n_epochs')),
            runtime_receipt_path=str(root/'runtime'/(method+'-receipt.json')),wrapper_path=str(wrapper),wrapper_sha256=sha(wrapper))
        for f in ['expected_eigsh_call','spectral_call_note','spectral_intercept_receipt_path','spectral_intercept_receipt_sha256','recipe_binding']:contract.pop(f,None)
        cp=sd/(method+'.runtime.json');immutable(cp,contract)
        job('bench4m-'+ds+'-'+method,[oldjob['argv'][0],wrapper,'--contract',cp,sp],fit=True,seconds=7200 if method=='U2-d' else 15000,
            threads=4,memory=48,disk=1.2,outputs=[root/method/'receipt.json',contract['runtime_receipt_path']],dependencies=[gr,gp],priority=60 if method=='U2-d' else 80,env=oldjob['env'])
    for method in ['N2','U2-d','U2-n60']:
        fit=root/method/('fit_receipt.json' if method=='N2' else 'receipt.json');jr=ROOT/'jobs'/('bench4m-'+ds+'-'+method)/'receipt.json';output=root/method/'review.json'
        args=[PYTHON,'-m',MODULE+'.review_wiki_partial' if method=='N2' else 'experiments.benchmark_20261019.review_umap_fit',
            '--fit',fit,'--role-audit',role['path'],'--job',jr,'--output',output]
        args+=['--graph',gr] if method=='N2' else ['--freeze',freeze['path']]
        job('bench4m-'+ds+'-'+method+'-review',args,seconds=600,threads=2,memory=12,disk=.02,outputs=[output],dependencies=[fit,jr],priority=20)
        if method.startswith('U'):
            ps=sd/(method+'.projection.json')
            job('bench4m-'+ds+'-'+method+'-projection-admission',[PYTHON,'-m',MODULE+'.benchmark_followups','projection',ds,method],seconds=180,threads=2,memory=4,disk=.01,outputs=[ps],dependencies=[output,root/'source-search/search_receipt.json'],priority=25)
            job('bench4m-'+ds+'-'+method+'-projection',['/data/latent-basemap/umap06dev-env/bin/python',REPO/'experiments/benchmark_20261019/projection_only.py',ps],seconds=9000 if method=='U2-d' else 24000,threads=4,memory=12,disk=.12,outputs=[root/method/'projection/receipt.json'],dependencies=[ps],priority=65)
    sr=sd/'source_search.ready.json'
    job('bench4m-'+ds+'-search-admission',[PYTHON,'-m',MODULE+'.benchmark_followups','search',ds],seconds=300,threads=2,memory=8,disk=.01,outputs=[sr],dependencies=[gr,gp],priority=35)
    job('bench4m-'+ds+'-source-search',['/data/latent-basemap/cuml-env/bin/python',REPO/'experiments/benchmark_20261019/projection_search.py',sr],gpu=True,seconds=5400,threads=4,memory=32,disk=.7,outputs=[root/'source-search/search_receipt.json'],dependencies=[sr],priority=50)
    immutable(ROOT/'registrations/wikipedia4m-partial-v1.json',dict(status='registered',dataset=ds,training_rows=4000000,
        methods=['N2','U2-d','U2-n60'],role_manifest=c['role_manifest'],role_audit=role,frozen_recipe=freeze,
        original_12m_union_panel='Structurally unavailable: projection8M family-disjoint allocation short364962 rows. No original role replacement.',
        valid_panels=['train4M','heldout1M','unseen_projection4M','train4M_plus_projection4M_8M_union'],
        interpretation='Actual4M canonical fits, partial evaluation scope. Heldout1M matches original2M baseline;8Munion is explicitly separate from original12M benchmark.',
        source=bind(Path(__file__)),registered_utc=now()))


if __name__=='__main__':run()
